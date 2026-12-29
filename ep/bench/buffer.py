import os
from contextlib import nullcontext
import torch
import torch.distributed as dist
from typing import Callable, Tuple, Optional, Union, List

try:
    from uccl import ep
except ImportError as exc:
    import sys

    sys.stderr.write("Failed to import uccl.ep\n")
    raise

from uccl.ep import EventHandle, Config

# Support both execution modes:
# 1) As part of the packaged deep_ep_wrapper (symlinked buffer inside a package): uses relative import `.utils`.
# 2) As a standalone benchmark script from the `ep/bench` directory (no package): falls back to plain `utils`.
try:
    from .config_check import check_consistency, effective_env
except ImportError:
    from config_check import check_consistency, effective_env

try:
    from .utils import (
        EventOverlap,
        check_nvlink_connections,
        initialize_uccl,
        destroy_uccl,
        detect_group_topology,
        _fp8_e4m3_dtype,
    )
except ImportError:
    from utils import (
        EventOverlap,
        check_nvlink_connections,
        initialize_uccl,
        destroy_uccl,
        detect_group_topology,
        _fp8_e4m3_dtype,
    )


def _record_stream_safe(tensors, stream):
    """``record_stream`` each CUDA tensor; skip ``None`` and recurse one level
    so a ``handle`` tuple can be passed in alongside flat tensors."""
    if stream is None:
        return
    for t in tensors:
        if t is None:
            continue
        if isinstance(t, torch.Tensor):
            if t.is_cuda:
                t.record_stream(stream)
            continue
        if isinstance(t, (tuple, list)):
            for inner in t:
                if isinstance(inner, torch.Tensor) and inner.is_cuda:
                    inner.record_stream(stream)


def _require_handle_channels(what: str, config, **matrices) -> None:
    """A handle's prefix matrices have one column per channel of the dispatch
    that made it. The runtime only gets their raw pointers and reads
    `config.num_sms // 2` columns, so a handle reused with a different SM count
    reads past them on the device (an illegal address, or on ROCm an HSA
    memory aperture violation). `matrices` maps a name to (tensor, rows)."""
    num_sms = int(getattr(config, "num_sms", Buffer.num_sms))
    for name, (tensor, rows) in matrices.items():
        if tuple(tensor.size()) != (rows, num_sms // 2):
            raise ValueError(
                f"{what}: handle {name} has shape {tuple(tensor.size())}, but "
                f"config.num_sms={num_sms} needs ({rows}, {num_sms // 2}); "
                f"use the num_sms of the dispatch that returned the handle"
            )


def _require_dtype(name: str, tensor: Optional[torch.Tensor], *dtypes) -> None:
    """Reject a wrong dtype here: the runtime only gets raw pointers, so the
    kernels would silently reinterpret, or run past, the memory."""
    if tensor is not None and tensor.dtype not in dtypes:
        expected = " or ".join(str(dtype) for dtype in dtypes)
        raise ValueError(f"{name} must be {expected}, got {tensor.dtype}")


def _require_packed(name: str, tensor: Optional[torch.Tensor], dtype) -> None:
    """Low-latency kernels receive sizes and pointers without strides."""
    _require_dtype(name, tensor, dtype)
    if tensor is not None and not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous, got strides {tensor.stride()}")


def _require_ll_routing(topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> None:
    _require_packed("topk_idx", topk_idx, torch.int64)
    _require_packed("topk_weights", topk_weights, torch.float32)
    # Both kernels index the weights using the row width of topk_idx.
    if topk_idx.dim() != 2 or topk_weights.shape != topk_idx.shape:
        raise ValueError(
            "topk_idx and topk_weights must have the same 2D shape, "
            f"got {tuple(topk_idx.shape)} and {tuple(topk_weights.shape)}"
        )


def _ll_combine_output(x, topk_idx, hidden, out):
    if x.dim() != 3 or x.size(2) != hidden:
        raise ValueError(
            f"x must be 3D with hidden width {hidden}, got {tuple(x.shape)}"
        )
    # The runtime writes one row per routed token, even if the dispatch
    # handle was allocated for a larger batch.
    shape = (topk_idx.size(0), hidden)
    if out is None:
        return torch.empty(shape, device=x.device, dtype=x.dtype)
    if out.shape != shape or out.device != x.device:
        raise ValueError(
            f"out must have shape {shape} on {x.device}, "
            f"got {tuple(out.shape)} on {out.device}"
        )
    return out


class Buffer:
    """
    The core expert-parallel (EP) communication buffers for Mixture of Experts (MoE) model, which supports:
        - high-throughput intranode all-to-all (dispatch and combine, using NVLink)
        - high-throughput internode all-to-all (dispatch and combine, using RDMA and NVLink)
        - low-latency all-to-all (dispatch and combine, using RDMA)

    Low-latency dispatch and combine require contiguous tensors, including routing, output and statistics buffers.

    Attributes:
        num_sms: the SMs used in high-throughput kernels.
        rank: the local rank number.
        group_size: the number of ranks in the group.
        group: the communication group.
        num_nvl_bytes: the buffer size for intranode NVLink communication.
        num_rdma_bytes: the buffer size for internode (also for intranode with low-latency mode) RDMA communication.
        runtime: the C++ runtime.
    """

    # TODO(MaoZiming): Reduce SMs. UCCL Proxy should reduce the usage of SMs.
    num_sms: int = 20
    # True once `set_num_sms()` was called, even with 20: a per-GPU default such
    # as `_sm120_default_config` must not replace an explicit choice.
    _num_sms_explicit: bool = False

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_nvl_bytes: int = 0,
        num_rdma_bytes: int = 0,
        low_latency_mode: bool = False,
        num_qps_per_rank: int = 24,
        allow_nvlink_for_low_latency_mode: bool = True,
        allow_mnnvl: bool = False,
        explicitly_destroy: bool = False,
        enable_shrink: bool = False,
        is_intranode: Optional[bool] = None,
    ) -> None:
        """
        Initialize the communication buffer.

        Arguments:
            group: the communication group.
            num_nvl_bytes: the buffer size for intranode NVLink communication.
            num_rdma_bytes: the buffer size for internode (also for intranode with low-latency mode) RDMA communication.
            low_latency_mode: whether to enable low-latency mode.
            num_qps_per_rank: the number of QPs for RDMA, the low-latency mode requires that this number equals
                to the number of local experts.
            allow_nvlink_for_low_latency_mode: whether allow NVLink traffic for low-latency mode, you should notice
                this is somehow incompatible with the hook-based overlapping.
                Warning: PCIe connections may lead to errors due to memory ordering issues,
                please make sure all connections are via NVLink.
            allow_mnnvl: whether to allow MNNVL
            explicitly_destroy: If this flag is set to True, you need to explicitly call `destroy()` to release resources;
                otherwise, the resources will be released by the destructor.
                Note: Releasing resources in the destructor may cause Python's exception handling process to hang.
            enable_shrink: whether to enable shrink mode. UCCL EP does not currently support shrink mode.
            is_intranode: whether to force intranode-only proxy mode. If set to `None`, infer it from the
                process-group topology automatically. Explicit `True` is rejected when the group spans multiple nodes.
        """
        if enable_shrink:
            raise NotImplementedError(
                "UCCL EP does not currently support enable_shrink=True"
            )
        # Every rank must agree on the settings that decide where peers write.
        # Check once, before any buffer is allocated or any proxy is started.
        Buffer._check_cross_rank_config(
            group, num_nvl_bytes, num_rdma_bytes, low_latency_mode
        )
        # The high-throughput internode kernels split ranks by
        # NUM_MAX_NVL_PEERS and assume full nodes; with fewer GPUs per node the
        # RDMA buffer hint is 0 bytes and setup crashes later. Fail here.
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", -1))
        max_nvl_peers = (
            ep.num_max_nvl_peers() if hasattr(ep, "num_max_nvl_peers") else 8
        )
        if (
            not low_latency_mode
            and 0 < local_world < group.size()
            and local_world != max_nvl_peers
        ):
            raise RuntimeError(
                f"this build's high-throughput kernels assume {max_nvl_peers} GPUs per node "
                f"(LOCAL_WORLD_SIZE={local_world}); rebuild with NUM_MAX_NVL_PEERS={local_world} "
                "or use the low-latency (dedup) path"
            )

        if "LOCAL_RANK" in os.environ:
            device_index = int(os.environ["LOCAL_RANK"])
        else:
            device_index = torch.cuda.current_device()

        if hasattr(ep, "get_rdma_buffer"):
            # Intranode low-latency mode starts no proxy, so peers can reach this
            # buffer only through CUDA IPC. A host (cudaMallocHost) fallback has
            # no IPC handle and the first LL call would hang; keep it on the
            # device. Internode keeps the host fallback (e.g. host-staged GB10).
            force_device_alloc = False
            if low_latency_mode and num_rdma_bytes > 0 and group.size() > 1:
                if is_intranode is None:
                    is_intranode = detect_group_topology(group)[-1]
                force_device_alloc = bool(is_intranode)
            # Allocate outside PyTorch's CUDA allocator so RDMA/IPC sees a raw
            # cudaMalloc/cudaMallocHost-style allocation instead of a possibly
            # segmented caching-allocator mapping.
            scratch_dlpack, rdma_buffer_is_host_allocated = ep.get_rdma_buffer(
                num_rdma_bytes, device_index, force_device_alloc=force_device_alloc
            )
            self.scratch = torch.utils.dlpack.from_dlpack(scratch_dlpack)
        else:
            rdma_buffer_is_host_allocated = False
            if num_rdma_bytes > 0:
                if hasattr(ep, "can_register_rdma_gpu_buffer"):
                    rdma_buffer_is_host_allocated = not bool(
                        ep.can_register_rdma_gpu_buffer(device_index, num_rdma_bytes)
                    )
                elif hasattr(ep, "rdma_buffer_should_use_host_alloc"):
                    rdma_buffer_is_host_allocated = bool(
                        ep.rdma_buffer_should_use_host_alloc(
                            device_index, num_rdma_bytes
                        )
                    )

            if num_rdma_bytes > 0 and rdma_buffer_is_host_allocated:
                # Host-pinned fallback for platforms/NICs that cannot register GPU memory.
                self.scratch = torch.zeros(
                    (num_rdma_bytes,),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                )
            else:
                # Device buffer for normal RDMA path. Keep a valid pointer even when RDMA is disabled.
                self.scratch = torch.zeros(
                    max(num_rdma_bytes, 1),
                    dtype=torch.uint8,
                    device=f"cuda:{device_index}",
                )

        rdma_buffer_ptr = self.scratch.data_ptr()
        _local_world = int(os.environ.get("LOCAL_WORLD_SIZE", -1))
        self.proxies, self.workers = initialize_uccl(
            rdma_buffer_ptr,
            num_rdma_bytes,
            group.rank(),
            dist.get_world_size(group),
            group,
            use_normal_mode=not low_latency_mode,
            is_intranode=is_intranode,
        )
        check_nvlink_connections(group)

        # Initialize the CPP runtime
        self.rank = group.rank()
        self.group_size = group.size()
        self.group = group
        self.num_nvl_bytes = num_nvl_bytes
        self.num_rdma_bytes = num_rdma_bytes
        self.low_latency_mode = low_latency_mode
        self.explicitly_destroy = explicitly_destroy
        self._next_low_latency_combine_buffer = None
        self.runtime = ep.Buffer(
            self.rank,
            self.group_size,
            num_nvl_bytes,
            num_rdma_bytes,
            low_latency_mode,
            explicitly_destroy,
            _local_world,
        )
        if num_rdma_bytes:
            self.runtime.set_rdma_buffer(rdma_buffer_ptr, rdma_buffer_is_host_allocated)

        # Synchronize device IDs
        device_ids = [
            None,
        ] * self.group_size
        local_device_id = self.runtime.get_local_device_id()
        # print("Before all_gather_object device_ids", local_device_id, flush=True)
        dist.all_gather_object(device_ids, local_device_id, group)
        # Synchronize IPC handles
        ipc_handles = [
            None,
        ] * self.group_size
        local_ipc_handle = self.runtime.get_local_ipc_handle()
        # print("Before all_gather_object ipc_handles", local_ipc_handle, flush=True)
        dist.all_gather_object(ipc_handles, local_ipc_handle, group)

        rdma_ipc_handles = [None] * self.group_size
        # CUDA IPC only works with device memory; skip when using cudaHostAlloc.
        local_rdma_ipc_handle = (
            self.runtime.get_local_rdma_ipc_handle()
            if self.num_rdma_bytes > 0 and not rdma_buffer_is_host_allocated
            else None
        )
        dist.all_gather_object(rdma_ipc_handles, local_rdma_ipc_handle, group)
        root_unique_id = None
        # Make CPP runtime available
        self.runtime.sync(
            device_ids,
            ipc_handles,
            root_unique_id,
            rdma_ipc_handles,
        )
        assert self.runtime.is_available()
        self.connect_atomic_buffer(self.proxies[0])

        for proxy in self.proxies:
            proxy.set_atomic_buffer_ptr(self.proxies[0].get_atomic_buffer_ptr())

    @staticmethod
    def _config_signature(
        group_size: int, num_nvl_bytes: int, num_rdma_bytes: int, low_latency_mode: bool
    ) -> dict:
        build = {
            "num_max_nvl_peers": (
                ep.num_max_nvl_peers() if hasattr(ep, "num_max_nvl_peers") else None
            ),
            "num_proxy_threads": ep.get_num_proxy_threads(),
            "sm90_features": bool(ep.is_sm90_compiled()),
        }
        if hasattr(ep, "build_config"):
            build.update(ep.build_config())

        def as_tuple(cfg):
            return (
                cfg.num_sms,
                cfg.num_max_nvl_chunked_send_tokens,
                cfg.num_max_nvl_chunked_recv_tokens,
                cfg.num_max_rdma_chunked_send_tokens,
                cfg.num_max_rdma_chunked_recv_tokens,
            )

        config = {}
        for name, get in (
            ("dispatch", Buffer.get_dispatch_config),
            ("combine", Buffer.get_combine_config),
        ):
            try:
                config[name] = as_tuple(get(group_size))
            except (AssertionError, ValueError) as exc:
                config[name] = f"unavailable: {exc}"
        return {
            "build": build,
            "args": {
                "low_latency_mode": bool(low_latency_mode),
                "num_nvl_bytes": int(num_nvl_bytes),
                "num_rdma_bytes": int(num_rdma_bytes),
            },
            "config": config,
            "env": effective_env(),
        }

    @staticmethod
    def _check_cross_rank_config(
        group, num_nvl_bytes: int, num_rdma_bytes: int, low_latency_mode: bool
    ) -> str:
        signature, error = {}, ""
        try:
            signature = Buffer._config_signature(
                group.size(), num_nvl_bytes, num_rdma_bytes, low_latency_mode
            )
        except Exception as exc:  # still gather, so no rank is left waiting
            error = f"{type(exc).__name__}: {exc}"
        return check_consistency(group, signature, error)

    def _ll_compute_stream_ptr(self, device: torch.device):
        """
        Return the current CUDA stream pointer for low-latency runtime calls.
        """
        current = torch.cuda.current_stream(device=device)
        return int(current.cuda_stream)

    def reset_rdma_buffer(self):
        """
        Reset the RDMA buffer, this is useful when you want to reuse the RDMA buffer for another run.

        """
        self.runtime.reset_rdma_buffer()

    def connect_atomic_buffer(self, proxy: "ep.UcclProxy"):
        ep.connect_atomic_buffer(proxy, self.runtime)

    def destroy(self):
        """
        Destroy the cpp runtime and release resources.

        """

        assert self.explicitly_destroy, "`explicitly_destroy` flag must be set"

        self.runtime.destroy()
        self.runtime = None
        destroy_uccl(self.proxies, self.workers)

    @staticmethod
    def is_sm90_compiled():
        return ep.is_sm90_compiled()

    @staticmethod
    def _default_rdma_recv_tokens(num_ranks: int) -> int:
        if num_ranks in (16, 32) and os.path.exists(
            os.getenv("EFA_HOME", "/opt/amazon/efa")
        ):
            return 512
        return 128

    @staticmethod
    def set_num_sms(new_num_sms: int) -> None:
        """
        Set the number of SMs to use in high-throughput kernels.

        Arguments:
            new_num_sms: the new number to be set.
        """

        assert new_num_sms % 2 == 0, "The SM count must be even"
        Buffer.num_sms = new_num_sms
        Buffer._num_sms_explicit = True

    @staticmethod
    def capture() -> EventOverlap:
        """
        Capture a CUDA event on the current stream, i.e. `torch.cuda.current_stream()`.

        Returns:
            event: the captured event.
        """
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)
        return EventOverlap(EventHandle(stream_ptr))

    def _ll_recv_hook(self, hook, recv_tensors):
        if hook is None:
            return lambda: None

        def receive():
            return hook()

        # The native hook borrows the buffer and raw tensor pointers until
        # the receive phase is submitted on the original compute stream.
        receive._keepalive = (self, recv_tensors)
        return receive

    # noinspection PyTypeChecker
    def low_latency_dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
        dispatch_wait_recv_cost_stats: Optional[torch.Tensor] = None,
        use_fp8: bool = True,
        round_scale: bool = False,
        use_ue8m0: bool = False,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        use_fp4: Optional[str] = None,
        use_mxfp8: bool = False,
    ) -> Tuple[
        Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Tuple, EventOverlap, Callable
    ]:
        """
        A low-latency implementation for dispatching with IBGDA.
        This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
            (specifically, IBGDA must be enabled).
        Warning: as there are only two buffers, and the returned tensors reuse the buffer, you cannot hold more than 2
            low-latency kernels' result tensors at a single moment.

        Arguments:
            x: `torch.Tensor` with `torch.bfloat16`, shaped as `[num_tokens, hidden]`, only several hidden shapes are
                supported. The number of tokens to be dispatched must be less than `num_max_dispatch_tokens_per_rank`.
            topk_idx: `torch.Tensor` with `torch.int64`, shaped as `[num_tokens, num_topk]`, only several top-k shapes
                are supported. `-1` indices (not selecting any expert) are supported.
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            num_experts: the number of all experts.
            cumulative_local_expert_recv_stats: a cumulative expert count tensor for statistics, which should have shape
                `[num_local_experts]` and be typed as `torch.int`. This is useful for online service EP load balance
                monitoring.
            dispatch_wait_recv_cost_stats: a cumulative time spent waiting to receive each token tensor for statistics,
                which should have shape `[num_ranks, num_ranks]` and be typed as `torch.int64`.
                This is useful for detecting and pre-cisely localizing slow anomalies.
            use_fp8: whether to enable FP8 casting, with this, the received data will be a tuple of FP8 tensor and scaling factors.
            round_scale: whether round the scaling factors into power of 2.
            use_ue8m0: whether use UE8M0 as scaling factor format (available only with `round_scale=True`).
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
                If you do not set this flag, the kernel will ensure the data's arrival.
            use_fp4: `None`, `"nvfp4"` or `"mxfp4"`: quantize tokens to block-scaled E2M1 inside the dispatch kernel
                (requires `use_fp8=False` and `hidden % 512 == 0`). See `recv_x` below for the returned layout.
            use_mxfp8: use E4M3 with one row-major UE8M0 byte per 32 elements.
                Requires CUDA, `use_fp8=True` and `hidden % 512 == 0`. The legacy
                `round_scale`, `use_ue8m0` and `use_fp4` options must stay disabled.

        Returns:
            recv_x: a tensor or tuple with received tokens for each expert.
                With `use_fp4="nvfp4"`: a tuple `(data, block_scales, token_scales)`; `data` is `torch.uint8`
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 2]` (two E2M1 values per
                byte, the even element in the low nibble), `block_scales` is `torch.uint8` E4M3 bits shaped
                `[..., hidden // 16]` (row-major), `token_scales` is `torch.float` `[num_local_experts, num_recv_tokens]`,
                and `x ~= e2m1 * e4m3(block_scale) * token_scale`.
                With `use_fp4="mxfp4"`: a tuple `(data, block_scales)` with `block_scales` UE8M0 bytes
                `[..., hidden // 32]` (row-major), and `x ~= e2m1 * 2 ** (block_scale - 127)`.
                With `use_mxfp8=True`: the first element is the E4M3 tensor. The
                second is row-major `torch.uint8` with shape
                `[num_local_experts, num_recv_tokens, hidden // 32]`.
                With legacy `use_fp8=True`: the first element is a `torch.Tensor` shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.float8_e4m3fn`.
                The second tensor is the corresponding scales for the first element with shape
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 128]` with `torch.float`,
                if `use_ue8m0=False`. With `use_ue8m0=True`, the second one is packed and shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 512]` with type `torch.int`.
                Notice that, the last-two-dimension of the scaling tensors are in column-major for TMA compatibility.
                With `use_fp8=False`, the result would be a tensor shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`.
                Moreover, not all tokens are valid, only some of the `num_max_dispatch_tokens_per_rank * num_ranks` are,
                as we do not synchronize CPU received count with GPU (also not incompatible with CUDA graph if synced).
            recv_count: a tensor shaped `[num_local_experts]` with type `torch.int`, indicating how many tokens each
                expert receives. As mentioned before, not all tokens are valid in `recv_x`.
            handle: the communication handle to be used in the `low_latency_combine` function.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        _require_packed("x", x, torch.bfloat16)
        _require_packed("topk_idx", topk_idx, torch.int64)
        _require_packed(
            "cumulative_local_expert_recv_stats",
            cumulative_local_expert_recv_stats,
            torch.int32,
        )
        _require_packed(
            "dispatch_wait_recv_cost_stats", dispatch_wait_recv_cost_stats, torch.int64
        )
        if use_mxfp8 and (
            not use_fp8
            or use_ue8m0
            or round_scale
            or use_fp4 is not None
            or x.size(1) % 512 != 0
            or torch.version.hip is not None
        ):
            raise ValueError(
                "MXFP8 requires CUDA, hidden divisible by 512 and only use_fp8 enabled"
            )
        for proxy in self.proxies:
            proxy.notify_proxy_thread_adaptive_sleeper()
            proxy.calculate_and_set_dispatch_recv_data_offset(
                num_tokens=x.shape[0],
                hidden=x.shape[1],
                num_experts=num_experts,
            )
        num_ranks = self.group.size()
        num_local_experts = num_experts // num_ranks
        num_recv_tokens = num_ranks * num_max_dispatch_tokens_per_rank
        fp4_mode = {None: 0, "nvfp4": 1, "mxfp4": 2}[use_fp4]
        assert not (fp4_mode and use_fp8), "use_fp4 requires use_fp8=False"
        packed_recv_x = torch.empty(
            (
                num_local_experts,
                num_recv_tokens,
                x.size(1) // 2 if fp4_mode else x.size(1),
            ),
            device=x.device,
            dtype=(
                torch.uint8
                if fp4_mode
                else (_fp8_e4m3_dtype() if use_fp8 else torch.bfloat16)
            ),
        )
        packed_recv_count = torch.empty(
            (num_local_experts,), device=x.device, dtype=torch.int32
        )
        packed_recv_src_info = torch.empty(
            (num_local_experts, num_recv_tokens), device=x.device, dtype=torch.int32
        )
        packed_recv_layout_range = torch.empty(
            (num_local_experts, num_ranks), device=x.device, dtype=torch.int64
        )
        packed_recv_x_scales_storage = None
        packed_recv_x_scales = None
        packed_recv_x_scales_ptr = 0
        if use_mxfp8:
            packed_recv_x_scales = torch.empty(
                (num_local_experts, num_recv_tokens, x.size(1) // 32),
                device=x.device,
                dtype=torch.uint8,
            )
            packed_recv_x_scales_ptr = packed_recv_x_scales.data_ptr()
        elif use_fp8:
            if use_ue8m0:
                packed_recv_x_scales_storage = torch.empty(
                    (num_local_experts, x.size(1) // 512, num_recv_tokens),
                    device=x.device,
                    dtype=torch.int32,
                )
            else:
                packed_recv_x_scales_storage = torch.empty(
                    (num_local_experts, x.size(1) // 128, num_recv_tokens),
                    device=x.device,
                    dtype=torch.float32,
                )
            packed_recv_x_scales = packed_recv_x_scales_storage.transpose(1, 2)
            packed_recv_x_scales_ptr = packed_recv_x_scales.data_ptr()
        packed_recv_x_gs = None
        if fp4_mode:
            packed_recv_x_scales = torch.empty(
                (
                    num_local_experts,
                    num_recv_tokens,
                    x.size(1) // (16 if fp4_mode == 1 else 32),
                ),
                device=x.device,
                dtype=torch.uint8,
            )
            packed_recv_x_scales_ptr = packed_recv_x_scales.data_ptr()
            if fp4_mode == 1:
                packed_recv_x_gs = torch.empty(
                    (num_local_experts, num_recv_tokens),
                    device=x.device,
                    dtype=torch.float32,
                )

        compute_stream_ptr = self._ll_compute_stream_ptr(x.device)
        event, hook = self.runtime.low_latency_dispatch(
            x.data_ptr(),
            x.size(0),
            x.size(1),
            topk_idx.data_ptr(),
            topk_idx.size(0),
            topk_idx.size(1),
            packed_recv_x.data_ptr(),
            packed_recv_x_scales_ptr,
            packed_recv_count.data_ptr(),
            packed_recv_src_info.data_ptr(),
            packed_recv_layout_range.data_ptr(),
            (
                0
                if cumulative_local_expert_recv_stats is None
                else cumulative_local_expert_recv_stats.data_ptr()
            ),
            (
                0
                if dispatch_wait_recv_cost_stats is None
                else dispatch_wait_recv_cost_stats.data_ptr()
            ),
            compute_stream_ptr,
            int(num_max_dispatch_tokens_per_rank),
            int(num_experts),
            bool(use_fp8),
            bool(round_scale),
            bool(use_ue8m0),
            bool(async_finish),
            bool(return_recv_hook),
            int(fp4_mode),
            0 if packed_recv_x_gs is None else packed_recv_x_gs.data_ptr(),
            **({"use_mxfp8": True} if use_mxfp8 else {}),
        )
        handle = (
            packed_recv_src_info,
            packed_recv_layout_range,
            num_max_dispatch_tokens_per_rank,
            x.size(1),
            num_experts,
        )
        recv_tensors = (
            packed_recv_x,
            packed_recv_x_scales,
            packed_recv_count,
            packed_recv_src_info,
            packed_recv_layout_range,
            packed_recv_x_scales_storage,
            cumulative_local_expert_recv_stats,
            dispatch_wait_recv_cost_stats,
            packed_recv_x_gs,
        )
        if return_recv_hook:
            hook = self._ll_recv_hook(hook, recv_tensors)
        if fp4_mode == 1:
            recv_x = (packed_recv_x, packed_recv_x_scales, packed_recv_x_gs)
        elif fp4_mode == 2 or use_fp8:
            recv_x = (packed_recv_x, packed_recv_x_scales)
        else:
            recv_x = packed_recv_x
        return (
            recv_x,
            packed_recv_count,
            handle,
            EventOverlap(event, (x, topk_idx, *recv_tensors) if async_finish else None),
            hook,
        )

    # noinspection PyTypeChecker
    def low_latency_combine(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: tuple,
        use_logfmt: bool = False,
        zero_copy: bool = False,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        out: Optional[torch.Tensor] = None,
        combine_wait_recv_cost_stats: Optional[torch.Tensor] = None,
        # DeepEP-compatible overlap kwargs (accepted but not yet implemented).
        # Present so SGLang SBO callers (deepep.py:680-693 on both Hopper and
        # Blackwell paths) can pass them without TypeError. Enabling overlap
        # requires the kernel changes landing in a follow-up PR; until then
        # overlap=True raises NotImplementedError.
        overlap: bool = False,
        # Hopper-path overlap kwargs (comp_signal protocol).
        packed_recv_count: Optional[torch.Tensor] = None,
        comp_signal: Optional[torch.Tensor] = None,
        block_m: int = 64,
        threshold: int = 0,
        num_sms: int = 0,
        # Blackwell-path overlap kwargs (src_signals protocol).
        src_signals: Optional[torch.Tensor] = None,
        src_signal_expect_value: int = 0,
        use_fp4: Optional[str] = None,
    ) -> Tuple[torch.Tensor, EventOverlap, Callable]:
        """
        A low-latency implementation for combining tokens (reduce **with weights**) with IBGDA.
        This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
            (specifically, IBGDA must be enabled).
        Warning: as there are only two buffers, and the returned tensors reuse the buffer, you cannot hold more than 2
            low-latency kernels' result tensors at a single moment.

        Arguments:
            x: `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`,
                the local calculated tokens to be sent to this original rank and reduced.
            topk_idx: `[num_combined_tokens, num_topk]` with `torch.int64`, the expert indices selected by the dispatched
                tokens. `-1` indices (not selecting any expert) are supported. Note that, `num_combined_tokens` equals
                to the number of dispatched tokens.
            topk_weights: `[num_combined_tokens, num_topk]` with `torch.float`, the expert weights selected by the dispatched
                tokens. The received tokens will be reduced with the weights in this tensor.
            handle: the communication handle given by the `dispatch` function.
            use_logfmt: whether to use an internal "LogFMT with dynamic per-64-channel cast" format (10 bits).
            zero_copy: whether the tensor is already copied into the RDMA buffer, should be cooperative
                with `get_next_low_latency_combine_buffer`.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
                If you do not set this flag, the kernel will ensure the data's arrival.
            out: optional in-place output of shape [num_combined_tokens, hidden] on the same device as x.
            combine_wait_recv_cost_stats: a cumulative time spent waiting to receive each token tensor for statistics,
                which should have shape `[num_ranks, num_ranks]` and be typed as `torch.int64`.
                This is useful for detecting and pre-cisely localizing slow anomalies.
            overlap: if True, fuse combine with the downstream GEMM via a release/acquire signal handshake.
                Accepted for API compatibility with DeepEP upstream and SGLang SBO callers, but not yet
                implemented; setting True raises NotImplementedError. The associated kwargs below
                (`packed_recv_count`, `comp_signal`, `block_m`, `threshold`, `num_sms` for Hopper;
                `src_signals`, `src_signal_expect_value` for Blackwell) are parsed but only validated
                once overlap kernel support lands in a follow-up PR.
            use_fp4: `None`, `"nvfp4"` or `"mxfp4"`. If set, each expert output row is quantized inline to
                FP4 (E2M1) before it is sent and dequantized in the weighted reduce, so the wire carries
                `hidden / 2` bytes of data plus block scales (NVFP4: E4M3 per 16 elements and one FP32
                per-token scale; MXFP4: UE8M0 per 32 elements). Input and output stay `torch.bfloat16`.
                Lossy; excludes `use_logfmt` and `zero_copy`; needs `hidden % 512 == 0`.

        Returns:
            combined_x: the reduced token tensor, with shape `[num_combined_tokens, hidden]` and type `torch.bfloat16`.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        if overlap:
            raise NotImplementedError(
                "low_latency_combine(overlap=True) is not implemented yet. "
                "The overlap/comp_signal/src_signals kwargs are accepted for API compatibility "
                "with DeepEP and SGLang SBO callers; enabling the overlap kernel path requires "
                "changes to internode_ll::combine() that will land in a follow-up PR."
            )
        _require_ll_routing(topk_idx, topk_weights)
        _require_packed("out", out, torch.bfloat16)
        _require_packed(
            "combine_wait_recv_cost_stats", combine_wait_recv_cost_stats, torch.int64
        )
        fp4_mode = {None: 0, "nvfp4": 1, "mxfp4": 2}[use_fp4]
        assert fp4_mode == 0 or not (
            use_logfmt or zero_copy
        ), "use_fp4 excludes use_logfmt and zero_copy"

        (
            src_info,
            layout_range,
            num_max_dispatch_tokens_per_rank,
            hidden,
            num_experts,
        ) = handle
        x_for_combine = x
        if zero_copy and self._next_low_latency_combine_buffer is not None:
            _require_dtype("x", x, torch.bfloat16)
            staged = self._next_low_latency_combine_buffer
            # The caller filled `staged`, so combining `x` instead would send
            # different data without any error. Refuse a mismatch.
            if staged.shape != x.shape or staged.device != x.device:
                raise ValueError(
                    "low_latency_combine(zero_copy=True): the buffer from "
                    "get_next_low_latency_combine_buffer() has shape "
                    f"{tuple(staged.shape)}, device {staged.device}, but x has "
                    f"shape {tuple(x.shape)}, device {x.device}"
                )
            x_for_combine = staged
        _require_packed("x", x_for_combine, torch.bfloat16)
        combined_x = _ll_combine_output(x_for_combine, topk_idx, hidden, out)
        for proxy in self.proxies:
            proxy.notify_proxy_thread_adaptive_sleeper()
        compute_stream_ptr = self._ll_compute_stream_ptr(x.device)
        event, hook = self.runtime.low_latency_combine(
            x_for_combine.data_ptr(),
            x_for_combine.size(0),
            x_for_combine.size(1),
            x_for_combine.size(2),
            topk_idx.data_ptr(),
            topk_idx.size(0),
            topk_idx.size(1),
            topk_weights.data_ptr(),
            src_info.data_ptr(),
            src_info.size(0),
            src_info.size(1),
            layout_range.data_ptr(),
            layout_range.size(0),
            layout_range.size(1),
            (
                0
                if combine_wait_recv_cost_stats is None
                else combine_wait_recv_cost_stats.data_ptr()
            ),
            compute_stream_ptr,
            int(num_max_dispatch_tokens_per_rank),
            int(num_experts),
            bool(use_logfmt),
            False,
            bool(async_finish),
            bool(return_recv_hook),
            combined_x.data_ptr(),
            fp4_mode=int(fp4_mode),
        )
        recv_tensors = (
            topk_idx,
            topk_weights,
            combine_wait_recv_cost_stats,
            combined_x,
        )
        if return_recv_hook:
            hook = self._ll_recv_hook(hook, recv_tensors)
        return (
            combined_x,
            EventOverlap(
                event,
                (
                    (x_for_combine, src_info, layout_range, *recv_tensors)
                    if async_finish
                    else None
                ),
            ),
            hook,
        )

    def low_latency_dispatch_dedup(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        use_fp8: bool = True,
        round_scale: bool = False,
        use_ue8m0: bool = False,
        async_finish: bool = False,
        return_recv_hook: bool = False,
    ):
        """
        Like `low_latency_dispatch`, but each token is sent once per destination rank instead of once per
        expert, carrying its top-k ids and weights; the receiver expands it into the same per-expert packed
        layout. The weights are applied on the expert side by `low_latency_combine_dedup`, which sends one
        reduced row per (token, rank). Requires top-k <= 8.

        Returns the same tuple as `low_latency_dispatch`; the handle must be passed to
        `low_latency_combine_dedup`.
        """
        _require_packed("x", x, torch.bfloat16)
        _require_ll_routing(topk_idx, topk_weights)
        for proxy in self.proxies:
            proxy.notify_proxy_thread_adaptive_sleeper()
        num_ranks = self.group.size()
        num_local_experts = num_experts // num_ranks
        num_recv_tokens = num_ranks * num_max_dispatch_tokens_per_rank
        packed_recv_x = torch.empty(
            (num_local_experts, num_recv_tokens, x.size(1)),
            device=x.device,
            dtype=_fp8_e4m3_dtype() if use_fp8 else torch.bfloat16,
        )
        packed_recv_count = torch.empty(
            (num_local_experts,), device=x.device, dtype=torch.int32
        )
        packed_recv_src_info = torch.empty(
            (num_local_experts, num_recv_tokens), device=x.device, dtype=torch.int32
        )
        packed_recv_layout_range = torch.empty(
            (num_local_experts, num_ranks), device=x.device, dtype=torch.int64
        )
        # Per (source rank, slot): message header (src token, top-k ids, weights)
        # [n, 16], packed position for each local top-k entry [n, 8], and
        # per-source counts [num_ranks], in one int32 allocation. The kernels
        # get byte offsets into it, so the host path adds no slicing ops (each
        # torch op costs 15-30 us on a slow-clocked host).
        dedup_aux = torch.empty(
            (num_recv_tokens * 24 + num_ranks,), device=x.device, dtype=torch.int32
        )
        dedup_hdr_ptr = dedup_aux.data_ptr()
        dedup_pos_ptr = dedup_hdr_ptr + num_recv_tokens * 16 * 4
        dedup_count_ptr = dedup_hdr_ptr + num_recv_tokens * 24 * 4
        packed_recv_x_scales_storage = None
        packed_recv_x_scales = None
        packed_recv_x_scales_ptr = 0
        if use_fp8:
            packed_recv_x_scales_storage = torch.empty(
                (
                    num_local_experts,
                    x.size(1) // (512 if use_ue8m0 else 128),
                    num_recv_tokens,
                ),
                device=x.device,
                dtype=torch.int32 if use_ue8m0 else torch.float32,
            )
            packed_recv_x_scales = packed_recv_x_scales_storage.transpose(1, 2)
            packed_recv_x_scales_ptr = packed_recv_x_scales.data_ptr()

        compute_stream_ptr = self._ll_compute_stream_ptr(x.device)
        event, hook = self.runtime.low_latency_dispatch_dedup(
            x.data_ptr(),
            x.size(0),
            x.size(1),
            topk_idx.data_ptr(),
            topk_idx.size(0),
            topk_idx.size(1),
            topk_weights.data_ptr(),
            packed_recv_x.data_ptr(),
            packed_recv_x_scales_ptr,
            packed_recv_count.data_ptr(),
            packed_recv_src_info.data_ptr(),
            packed_recv_layout_range.data_ptr(),
            dedup_hdr_ptr,
            dedup_pos_ptr,
            dedup_count_ptr,
            compute_stream_ptr,
            int(num_max_dispatch_tokens_per_rank),
            int(num_experts),
            bool(use_fp8),
            bool(round_scale),
            bool(use_ue8m0),
            bool(async_finish),
            bool(return_recv_hook),
        )
        handle = (
            packed_recv_src_info,
            packed_recv_layout_range,
            num_max_dispatch_tokens_per_rank,
            x.size(1),
            num_experts,
            dedup_aux,
            (dedup_hdr_ptr, dedup_pos_ptr, dedup_count_ptr),
        )
        recv_tensors = (
            packed_recv_x,
            packed_recv_x_scales,
            packed_recv_count,
            packed_recv_src_info,
            packed_recv_layout_range,
            packed_recv_x_scales_storage,
            dedup_aux,
        )
        if return_recv_hook:
            hook = self._ll_recv_hook(hook, recv_tensors)
        return (
            (packed_recv_x, packed_recv_x_scales) if use_fp8 else packed_recv_x,
            packed_recv_count,
            handle,
            EventOverlap(
                event,
                (x, topk_idx, topk_weights, *recv_tensors) if async_finish else None,
            ),
            hook,
        )

    def low_latency_combine_dedup(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        handle: tuple,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        out: Optional[torch.Tensor] = None,
        compress: bool = False,
    ):
        """
        Reduce-before-send combine for a `low_latency_dispatch_dedup` handle: the expert side sums
        w_k * x_k over its local experts per received token (weights from the dispatch) and sends one
        BF16 row; this rank adds one partial per destination rank.
        If supplied, out must have shape [num_combined_tokens, hidden] on the same device as x.
        With `compress`, rows sent over RDMA use an exact per-row window code (3-bit exponent codes
        plus escapes); the result is bit-identical to the uncompressed combine.
        """
        _require_packed("x", x, torch.bfloat16)
        _require_packed("topk_idx", topk_idx, torch.int64)
        _require_packed("out", out, torch.bfloat16)
        (
            _src_info,
            _layout_range,
            num_max_dispatch_tokens_per_rank,
            hidden,
            num_experts,
            dedup_aux,
            (dedup_hdr_ptr, dedup_pos_ptr, dedup_count_ptr),
        ) = handle
        combined_x = _ll_combine_output(x, topk_idx, hidden, out)
        for proxy in self.proxies:
            proxy.notify_proxy_thread_adaptive_sleeper()
        compute_stream_ptr = self._ll_compute_stream_ptr(x.device)
        event, hook = self.runtime.low_latency_combine_dedup(
            x.data_ptr(),
            x.size(0),
            x.size(1),
            x.size(2),
            topk_idx.data_ptr(),
            topk_idx.size(0),
            topk_idx.size(1),
            dedup_hdr_ptr,
            dedup_pos_ptr,
            dedup_count_ptr,
            compute_stream_ptr,
            int(num_max_dispatch_tokens_per_rank),
            int(num_experts),
            bool(async_finish),
            bool(return_recv_hook),
            combined_x.data_ptr(),
            bool(compress),
        )
        tensors_to_record = (x, topk_idx, dedup_aux, combined_x)
        if return_recv_hook:
            hook = self._ll_recv_hook(hook, (topk_idx, combined_x))
        return (
            combined_x,
            EventOverlap(event, tensors_to_record if async_finish else None),
            hook,
        )

    def get_next_low_latency_combine_buffer(self, handle: object):
        """
        Get the raw registered RDMA buffer tensor for next low-latency combine, so that the next combine kernel can skip the copying.

        Arguments:
            handle: the communication handle given by the `dispatch` function.

        Returns:
            buffer: the raw RDMA low-latency buffer as a BF16 PyTorch tensor with shape
                `[num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, hidden]`, you should fill this buffer
                by yourself.
        """
        (
            src_info,
            layout_range,
            num_max_dispatch_tokens_per_rank,
            hidden,
            num_experts,
        ) = handle
        num_ranks = self.group.size()
        num_local_experts = num_experts // num_ranks
        num_recv_tokens = num_ranks * num_max_dispatch_tokens_per_rank
        self._next_low_latency_combine_buffer = torch.empty(
            (num_local_experts, num_recv_tokens, hidden),
            dtype=torch.bfloat16,
            device=src_info.device,
        )
        return self._next_low_latency_combine_buffer

    @staticmethod
    def get_low_latency_rdma_size_hint(
        num_max_dispatch_tokens_per_rank: int,
        hidden: int,
        num_ranks: int,
        num_experts: int,
    ) -> int:
        """
        Get a minimum size requirement for the RDMA buffer. The size calculation will be done with BF16.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_ranks: the number of EP group ranks.
            num_experts: the number of all experts.

        Returns:
            size: the RDMA buffer size recommended.
        """
        return ep.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts
        )

    @staticmethod
    def get_low_latency_ab_rdma_size_hint(
        num_max_dispatch_tokens_per_rank: int,
        hidden: int,
        num_ranks: int,
        num_experts: int,
    ) -> int:
        """
        RDMA buffer size for alternating the default and the dedup LL kernels on one buffer: the dedup data
        regions are placed after the default layout so that a peer one call ahead never writes into the
        other mode's regions.
        """
        return ep.get_low_latency_ab_rdma_size_hint(
            num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts
        )

    @staticmethod
    def get_low_latency_dedup_rdma_size_hint(
        num_max_dispatch_tokens_per_rank: int,
        hidden: int,
        num_ranks: int,
        num_experts: int,
    ) -> int:
        """
        Minimum RDMA buffer size for the per-rank dedup LL kernels only
        (`low_latency_dispatch_dedup` / `low_latency_combine_dedup`): the data regions are sized by ranks,
        not experts. A buffer of this size cannot run the default LL kernels.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_ranks: the number of EP group ranks.
            num_experts: the number of all experts.

        Returns:
            size: the RDMA buffer size recommended.
        """
        return ep.get_low_latency_dedup_rdma_size_hint(
            num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts
        )

    def get_comm_stream(self) -> torch.Stream:
        """
        Get the communication stream.

        Returns:
            stream: the communication stream.
        """
        ts = self.runtime.get_comm_stream()
        if isinstance(ts, torch.Stream):
            return torch.cuda.Stream(
                stream_id=ts.stream_id,
                device_index=ts.device_index,
                device_type=ts.device_type,
            )
        return torch.cuda.ExternalStream(int(ts))

    def get_local_buffer_tensor(
        self,
        dtype: torch.dtype,
        size: Optional[torch.Size] = None,
        offset: int = 0,
        use_rdma_buffer: bool = False,
    ) -> torch.Tensor:
        """
        Get the raw buffer (slice supported) as a PyTorch tensor.

        Argument:
            dtype: the data type (PyTorch `dtype`) for the tensor.
            size: the slice size (by elements) to get from the buffer.
            offset: the offset of the beginning element.
            use_rdma_buffer: whether to return the RDMA buffer.
        """
        assert dtype in {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.bool,
        }, f"Unsupported dtype for get_local_buffer_tensor: {dtype}"
        if use_rdma_buffer:
            tensor = self.scratch.view(dtype)
            if offset > 0:
                tensor = tensor[offset:]
        else:
            raise RuntimeError(
                "get_local_buffer_tensor(use_rdma_buffer=False) is not available "
                "without Torch C++ tensor bindings"
            )
        if size is None:
            return tensor

        assert tensor.numel() >= size.numel()
        return tensor[: size.numel()].view(size)

    @staticmethod
    def _unpack_bias(bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]):
        bias_0, bias_1 = None, None
        if isinstance(bias, torch.Tensor):
            bias_0 = bias
        elif isinstance(bias, tuple):
            assert len(bias) == 2
            bias_0, bias_1 = bias
        return bias_0, bias_1

    @staticmethod
    def _dtype_code(dtype: torch.dtype) -> int:
        table = {
            torch.uint8: 0,
            torch.int8: 1,
            torch.int16: 2,
            torch.int32: 3,
            torch.int64: 4,
            torch.float16: 5,
            torch.bfloat16: 6,
            torch.float32: 7,
            torch.float64: 8,
            torch.bool: 9,
            torch.float8_e4m3fn: 10,
            torch.float8_e4m3fnuz: 10,
        }
        if dtype not in table:
            raise ValueError(f"Unsupported dtype for uccl combine: {dtype}")
        return table[dtype]

    @staticmethod
    def _get_x_scales_metadata(
        x_scales: Optional[torch.Tensor],
    ) -> Tuple[int, int, int]:
        """Return the scale count and element strides expected by UCCL kernels."""
        if x_scales is None:
            return 0, 0, 0
        if x_scales.dim() == 1:
            return 1, int(x_scales.stride(0)), 0
        return (
            x_scales.size(1),
            int(x_scales.stride(0)),
            int(x_scales.stride(1)),
        )

    @staticmethod
    def _config_from_env(name: str) -> Optional[Config]:
        value = os.getenv(name)
        if not value:
            return None
        try:
            parts = [int(part.strip()) for part in value.split(",")]
        except ValueError as exc:
            raise ValueError(
                f"{name} must be five comma-separated integers, got {value!r}"
            ) from exc
        if len(parts) != 5:
            raise ValueError(
                f"{name} must be five comma-separated integers, got {value!r}"
            )
        return Config(*parts)

    @staticmethod
    def _validated_env_configs() -> Tuple[Optional[Config], Optional[Config]]:
        dispatch_config = Buffer._config_from_env("UCCL_EP_DISPATCH_CONFIG")
        combine_config = Buffer._config_from_env("UCCL_EP_COMBINE_CONFIG")

        dispatch_sms = (
            dispatch_config.num_sms if dispatch_config is not None else Buffer.num_sms
        )
        combine_sms = (
            combine_config.num_sms if combine_config is not None else Buffer.num_sms
        )
        if dispatch_sms != combine_sms:
            raise ValueError(
                "Dispatch and combine need to use the same SM count (as they share the channel count computation): "
                f"dispatch={dispatch_sms}, combine={combine_sms}. "
                "Set UCCL_EP_DISPATCH_CONFIG and UCCL_EP_COMBINE_CONFIG "
                "with matching first values."
            )

        return dispatch_config, combine_config

    @staticmethod
    def _sm120_default_config(num_ranks: int) -> Optional[Config]:
        """
        Dispatch and combine default for 4 ranks on compute capability 12.x
        (e.g. RTX PRO 6000), where the generic values leave combine slow. SM
        count and NVL values as in `ep/bench/sglang/common_deepep_config.sh`.
        Not used once `set_num_sms()` was called (even with 20) or with a
        `UCCL_EP_*_CONFIG` override.
        """
        if (
            num_ranks != 4
            or Buffer._num_sms_explicit
            or Buffer._validated_env_configs() != (None, None)
            or not torch.version.cuda  # ROCm GPUs can report 12.x too
            or not torch.cuda.is_available()
        ):
            return None
        device = torch.cuda.get_device_properties(torch.cuda.current_device())
        if device.major != 12 or device.multi_processor_count < 24:
            return None
        return Config(24, 16, 512, 6, Buffer._default_rdma_recv_tokens(num_ranks))

    @staticmethod
    def get_dispatch_config(num_ranks: int) -> Config:
        """
        Get a recommended dispatch config.

        Argument:
            num_ranks: the number of ranks.

        Returns:
            config: the recommended config.
        """

        env_config, _ = Buffer._validated_env_configs()
        if env_config is not None:
            return env_config
        sm120_config = Buffer._sm120_default_config(num_ranks)
        if sm120_config is not None:
            return sm120_config

        # TODO: automatically tune
        config_map = {
            2: (24, 256, 6),
            4: (24, 256, 6),
            8: (6, 256, 6),
            16: (36, 288, 20),
            24: (8, 288, 32),
            32: (32, 288, 32),
            64: (20, 288, 28),
            128: (20, 560, 32),
            144: (32, 720, 12),
            160: (28, 720, 12),
        }
        assert num_ranks in config_map, f"Unsupported number of EP ranks: {num_ranks}"
        return Config(
            Buffer.num_sms,
            *config_map[num_ranks],
            Buffer._default_rdma_recv_tokens(num_ranks),
        )

    @staticmethod
    def get_combine_config(num_ranks: int) -> Config:
        """
        Get a recommended combine config.

        Argument:
            num_ranks: the number of ranks.

        Returns:
            config: the recommended config.
        """

        _, env_config = Buffer._validated_env_configs()
        if env_config is not None:
            return env_config
        sm120_config = Buffer._sm120_default_config(num_ranks)
        if sm120_config is not None:
            return sm120_config

        # TODO: automatically tune
        config_map = {
            2: (10, 256, 6),
            4: (9, 256, 6),
            8: (4, 256, 6),
            16: (4, 288, 12),
            24: (1, 288, 8),
            32: (1, 288, 8),
            64: (1, 288, 20),
            128: (1, 560, 12),
            144: (2, 720, 8),
            160: (2, 720, 8),
        }
        assert num_ranks in config_map, f"Unsupported number of EP ranks: {num_ranks}"
        return Config(
            Buffer.num_sms,
            *config_map[num_ranks],
            Buffer._default_rdma_recv_tokens(num_ranks),
        )

    # noinspection PyTypeChecker
    def get_dispatch_layout(
        self,
        topk_idx: torch.Tensor,
        num_experts: int,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[
        torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, EventOverlap
    ]:
        """
        Calculate the layout required for later communication.

        Arguments:
            topk_idx: `[num_tokens, num_topk]`, dtype must be `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            num_experts: the number of experts.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.bool`, whether a token be sent to a rank.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        _require_dtype("topk_idx", topk_idx, torch.int64)
        if allocate_on_comm_stream:
            assert previous_event is not None and async_finish

        alloc_ctx = (
            torch.cuda.stream(self.get_comm_stream())
            if allocate_on_comm_stream
            else nullcontext()
        )
        with alloc_ctx:
            num_tokens_per_rank = torch.empty(
                (self.group_size,), dtype=torch.int, device=topk_idx.device
            )
            num_tokens_per_rdma_rank = (
                torch.empty(
                    (self.runtime.get_num_rdma_ranks(),),
                    dtype=torch.int,
                    device=topk_idx.device,
                )
                if self.runtime.get_num_rdma_ranks() > 1
                else None
            )
            num_tokens_per_expert = torch.empty(
                (num_experts,), dtype=torch.int, device=topk_idx.device
            )
            is_token_in_rank = torch.empty(
                (topk_idx.size(0), self.group_size),
                dtype=torch.bool,
                device=topk_idx.device,
            )

        event = self.runtime.get_dispatch_layout(
            topk_idx.data_ptr(),
            topk_idx.size(0),
            topk_idx.size(1),
            num_experts,
            num_tokens_per_rank.data_ptr(),
            (
                0
                if num_tokens_per_rdma_rank is None
                else num_tokens_per_rdma_rank.data_ptr()
            ),
            num_tokens_per_expert.data_ptr(),
            is_token_in_rank.data_ptr(),
            getattr(previous_event, "event", None),
            async_finish,
            allocate_on_comm_stream,
            self._ll_compute_stream_ptr(topk_idx.device),
        )
        previous_tensors_to_record = (
            ()
            if previous_event is None or previous_event.extra_tensors is None
            else previous_event.extra_tensors
        )
        tensors_to_record = previous_tensors_to_record + (
            topk_idx,
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
        )
        return (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            EventOverlap(
                event,
                tensors_to_record if async_finish else None,
            ),
        )

    # noinspection PyTypeChecker
    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        handle: Optional[Tuple] = None,
        num_tokens_per_rank: Optional[torch.Tensor] = None,
        num_tokens_per_rdma_rank: Optional[torch.Tensor] = None,
        is_token_in_rank: Optional[torch.Tensor] = None,
        num_tokens_per_expert: Optional[torch.Tensor] = None,
        topk_idx: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        expert_alignment: int = 1,
        num_worst_tokens: int = 0,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[
        Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        List[int],
        Tuple,
        EventOverlap,
    ]:
        """
        Dispatch tokens to different ranks, both intranode and internode settings are supported.
        Intranode kernels require all the ranks should be visible via NVLink.
        Internode kernels require the ranks in a node should be visible via NVLink, while the ranks with the same GPU
            index should be visible via RDMA.

        Arguments:
            x: `torch.Tensor` or tuple of `torch.Tensor`, for the first type, the shape must be `[num_tokens, hidden]`,
                and type must be `torch.bfloat16`; for the second type, the first element of the tuple must be shaped as
                `[num_tokens, hidden]` with type `torch.float8_e4m3fn`, the second must be `[num_tokens, hidden // 128]`
                 (requiring divisible) with type `torch.float`.
            handle: an optional communication handle, if set, the CPU will reuse the layout information to save some time.
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.bool`, whether a token be sent to a rank.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            topk_idx: `[num_tokens, num_topk]` with `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the expert weights of each token to dispatch.
            expert_alignment: align the number of tokens received by each local expert to this variable.
            num_worst_tokens: the worst number of tokens to receive, if specified, there will be no CPU sync, and it
                will be CUDA-graph compatible. Please also notice that this flag is for intranode only.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            recv_x: received tokens, the same type and tuple as the input `x`, but the number of tokens equals to the
                received token count.
            recv_topk_idx: received expert indices.
            recv_topk_weights: received expert weights.
            num_recv_tokens_per_expert_list: Python list shaped `[num_local_experts]`, the received token count by
                each local expert, aligned to the input `expert_alignment`. If `num_worst_tokens` is specified, the list
                will be empty.
            handle: the returned communication handle.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Default config
        config = self.get_dispatch_config(self.group_size) if config is None else config

        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            for proxy in self.proxies:
                proxy.notify_proxy_thread_adaptive_sleeper()

            return self.internode_dispatch(
                x,
                handle,
                num_tokens_per_rank,
                num_tokens_per_rdma_rank,
                is_token_in_rank,
                num_tokens_per_expert,
                topk_idx,
                topk_weights,
                expert_alignment,
                num_worst_tokens,
                config,
                previous_event,
                async_finish,
                allocate_on_comm_stream,
            )

        # Launch the kernel with cached or non-cached mode
        x, x_scales = x if isinstance(x, tuple) else (x, None)
        # The kernels copy scales as 4-byte words whatever the dtype says.
        _require_dtype("x_scales", x_scales, torch.float32, torch.int32)
        _require_dtype("topk_idx", topk_idx, torch.int64)
        _require_dtype("topk_weights", topk_weights, torch.float32)
        _require_dtype("num_tokens_per_rank", num_tokens_per_rank, torch.int32)
        _require_dtype("num_tokens_per_expert", num_tokens_per_expert, torch.int32)
        _require_dtype("is_token_in_rank", is_token_in_rank, torch.bool)
        if handle is not None:
            assert topk_idx is None and topk_weights is None
            (
                rank_prefix_matrix,
                channel_prefix_matrix,
                recv_channel_prefix_matrix,
                num_recv_tokens,
                recv_src_idx,
                is_token_in_rank,
                send_head,
            ) = handle
            _require_handle_channels(
                "intranode dispatch",
                config,
                channel_prefix_matrix=(channel_prefix_matrix, self.group_size),
                recv_channel_prefix_matrix=(
                    recv_channel_prefix_matrix,
                    self.group_size,
                ),
            )
            num_topk = 0
            num_scales, scale_token_stride, scale_hidden_stride = (
                self._get_x_scales_metadata(x_scales)
            )
            alloc_recv_tokens = max(num_recv_tokens, 1)
            alloc_ctx = (
                torch.cuda.stream(self.get_comm_stream())
                if allocate_on_comm_stream
                else nullcontext()
            )
            with alloc_ctx:
                recv_x = torch.empty(
                    (alloc_recv_tokens, x.size(1)), device=x.device, dtype=x.dtype
                )
                recv_x_scales = (
                    None
                    if x_scales is None
                    else torch.empty(
                        (
                            (alloc_recv_tokens,)
                            if x_scales.dim() == 1
                            else (alloc_recv_tokens, num_scales)
                        ),
                        device=x.device,
                        dtype=x_scales.dtype,
                    )
                )
            event = self.runtime.intranode_dispatch(
                x.data_ptr(),
                x.size(0),
                x.size(1),
                x.element_size(),
                0 if x_scales is None else x_scales.data_ptr(),
                int(num_scales),
                int(scale_token_stride),
                int(scale_hidden_stride),
                0,
                int(num_topk),
                0,
                is_token_in_rank.data_ptr(),
                rank_prefix_matrix.data_ptr(),
                channel_prefix_matrix.data_ptr(),
                0,
                int(num_worst_tokens),
                True,
                config,
                int(num_recv_tokens),
                recv_x.data_ptr(),
                0 if recv_x_scales is None else recv_x_scales.data_ptr(),
                0,
                0,
                recv_channel_prefix_matrix.data_ptr(),
                recv_src_idx.data_ptr(),
                send_head.data_ptr(),
                getattr(previous_event, "event", None),
                async_finish,
                allocate_on_comm_stream,
                self._ll_compute_stream_ptr(x.device),
            )
            recv_x = recv_x[:num_recv_tokens]
            if recv_x_scales is not None:
                recv_x_scales = recv_x_scales[:num_recv_tokens]
            previous_tensors_to_record = (
                ()
                if previous_event is None or previous_event.extra_tensors is None
                else previous_event.extra_tensors
            )
            tensors_to_record = previous_tensors_to_record + (
                x,
                x_scales,
                handle,
                recv_x,
                recv_x_scales,
            )
            return (
                (recv_x, recv_x_scales) if x_scales is not None else recv_x,
                None,
                None,
                None,
                None,
                EventOverlap(
                    event,
                    tensors_to_record if async_finish else None,
                ),
            )
        else:
            assert (
                num_tokens_per_rank is not None
                and is_token_in_rank is not None
                and num_tokens_per_expert is not None
            )
            num_channels = int(getattr(config, "num_sms", Buffer.num_sms)) // 2
            rank_prefix_matrix = torch.empty(
                (self.group_size, self.group_size), dtype=torch.int32, device=x.device
            )
            channel_prefix_matrix = torch.empty(
                (self.group_size, num_channels), dtype=torch.int32, device=x.device
            )
            num_recv_tokens, num_recv_tokens_per_expert_list, _ = (
                self.runtime.intranode_prepare(
                    num_tokens_per_rank.data_ptr(),
                    is_token_in_rank.data_ptr(),
                    num_tokens_per_expert.data_ptr(),
                    x.size(0),
                    num_tokens_per_expert.size(0),
                    rank_prefix_matrix.data_ptr(),
                    channel_prefix_matrix.data_ptr(),
                    expert_alignment,
                    num_worst_tokens,
                    config,
                    getattr(previous_event, "event", None),
                    False,
                    False,
                    self._ll_compute_stream_ptr(x.device),
                )
            )
            num_scales, scale_token_stride, scale_hidden_stride = (
                self._get_x_scales_metadata(x_scales)
            )
            alloc_recv_tokens = max(num_recv_tokens, 1)
            alloc_ctx = (
                torch.cuda.stream(self.get_comm_stream())
                if allocate_on_comm_stream
                else nullcontext()
            )
            with alloc_ctx:
                recv_x = torch.empty(
                    (alloc_recv_tokens, x.size(1)), device=x.device, dtype=x.dtype
                )
                recv_src_idx = torch.empty(
                    (alloc_recv_tokens,), dtype=torch.int32, device=x.device
                )
                recv_channel_prefix_matrix = torch.empty(
                    (self.group_size, num_channels), dtype=torch.int32, device=x.device
                )
                send_head = torch.empty(
                    (x.size(0), self.group_size), dtype=torch.int32, device=x.device
                )
                recv_topk_idx = None
                recv_topk_weights = None
                if topk_idx is not None:
                    recv_topk_idx = torch.empty(
                        (alloc_recv_tokens, topk_idx.size(1)),
                        dtype=topk_idx.dtype,
                        device=x.device,
                    )
                    recv_topk_weights = torch.empty(
                        (alloc_recv_tokens, topk_weights.size(1)),
                        dtype=topk_weights.dtype,
                        device=x.device,
                    )
                recv_x_scales = (
                    None
                    if x_scales is None
                    else torch.empty(
                        (
                            (alloc_recv_tokens,)
                            if x_scales.dim() == 1
                            else (alloc_recv_tokens, num_scales)
                        ),
                        device=x.device,
                        dtype=x_scales.dtype,
                    )
                )
            event = self.runtime.intranode_dispatch(
                x.data_ptr(),
                x.size(0),
                x.size(1),
                x.element_size(),
                0 if x_scales is None else x_scales.data_ptr(),
                int(num_scales),
                int(scale_token_stride),
                int(scale_hidden_stride),
                0 if topk_idx is None else topk_idx.data_ptr(),
                0 if topk_idx is None else int(topk_idx.size(1)),
                0 if topk_weights is None else topk_weights.data_ptr(),
                is_token_in_rank.data_ptr(),
                rank_prefix_matrix.data_ptr(),
                channel_prefix_matrix.data_ptr(),
                int(num_tokens_per_expert.size(0)),
                int(num_worst_tokens),
                False,
                config,
                int(num_recv_tokens),
                recv_x.data_ptr(),
                0 if recv_x_scales is None else recv_x_scales.data_ptr(),
                0 if recv_topk_idx is None else recv_topk_idx.data_ptr(),
                0 if recv_topk_weights is None else recv_topk_weights.data_ptr(),
                recv_channel_prefix_matrix.data_ptr(),
                recv_src_idx.data_ptr(),
                send_head.data_ptr(),
                None,
                async_finish,
                allocate_on_comm_stream,
                self._ll_compute_stream_ptr(x.device),
            )
            recv_x = recv_x[:num_recv_tokens]
            recv_src_idx = recv_src_idx[:num_recv_tokens]
            if recv_topk_idx is not None:
                recv_topk_idx = recv_topk_idx[:num_recv_tokens]
            if recv_topk_weights is not None:
                recv_topk_weights = recv_topk_weights[:num_recv_tokens]
            if recv_x_scales is not None:
                recv_x_scales = recv_x_scales[:num_recv_tokens]
            handle = (
                rank_prefix_matrix,
                channel_prefix_matrix,
                recv_channel_prefix_matrix,
                # Keep the logical count separate from the storage tensor so
                # cached dispatch avoids a GPU sync while cached combine still
                # gets a valid src_idx pointer when the count is 0.
                num_recv_tokens,
                recv_src_idx if num_recv_tokens > 0 else recv_src_idx.new_empty((1,)),
                is_token_in_rank,
                send_head,
            )
            previous_tensors_to_record = (
                ()
                if previous_event is None or previous_event.extra_tensors is None
                else previous_event.extra_tensors
            )
            tensors_to_record = previous_tensors_to_record + (
                x,
                x_scales,
                topk_idx,
                topk_weights,
                num_tokens_per_rank,
                num_tokens_per_expert,
                handle,
                recv_x,
                recv_x_scales,
                recv_topk_idx,
                recv_topk_weights,
            )
            return (
                (recv_x, recv_x_scales) if x_scales is not None else recv_x,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_list,
                handle,
                EventOverlap(
                    event,
                    tensors_to_record if async_finish else None,
                ),
            )

    # noinspection PyTypeChecker
    def combine(
        self,
        x: torch.Tensor,
        handle: Tuple,
        topk_weights: Optional[torch.Tensor] = None,
        bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """
        Combine (reduce) tokens (addition **without** weights) from different ranks, both intranode and internode
            settings are supported.
        Intranode kernels require all the ranks should be visible via NVLink.
        Internode kernels require the ranks in a node should be visible via NVLink, while the ranks with the same GPU
            index should be visible via RDMA.

        Arguments:
            x: `[num_tokens, hidden]` with `torch.bfloat16`, the tokens to send for reducing to its original ranks.
            handle: a must-set communication handle, you can obtain this from the dispatch function.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the tokens' top-k weights for reducing to its original ranks.
            bias: optional tensor, or tuple of two tensors, with the dtype of `x` and one row of `hidden` values per
                combined token; added to the output.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            recv_x: the reduced token from its dispatched ranks.
            recv_topk_weights: the reduced top-k weights from its dispatch ranks.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Default config
        config = self.get_combine_config(self.group_size) if config is None else config

        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            for proxy in self.proxies:
                proxy.notify_proxy_thread_adaptive_sleeper()

            return self.internode_combine(
                x,
                handle,
                topk_weights,
                bias,
                config,
                previous_event,
                async_finish,
                allocate_on_comm_stream,
            )

        _require_dtype("topk_weights", topk_weights, torch.float32)
        # NOTES: the second `_` is for the sending side, so we should use the third one
        (
            rank_prefix_matrix,
            _,
            channel_prefix_matrix,
            _,
            src_idx,
            is_recv_token_in_rank,
            send_head,
        ) = handle
        _require_handle_channels(
            "intranode combine",
            config,
            channel_prefix_matrix=(channel_prefix_matrix, self.group_size),
        )
        bias_0, bias_1 = Buffer._unpack_bias(bias)
        _require_dtype("bias", bias_0, x.dtype)
        _require_dtype("bias", bias_1, x.dtype)

        # Launch the kernel
        num_recv_tokens = send_head.size(0)
        num_topk = 0 if topk_weights is None else int(topk_weights.size(1))
        num_x_rows = x.size(0)
        if num_x_rows == 0:
            x = x.new_empty((1, x.size(1)))
        if src_idx.size(0) == 0:
            src_idx = src_idx.new_empty(
                (1,), dtype=src_idx.dtype, device=src_idx.device
            )
        if topk_weights is not None and topk_weights.size(0) == 0:
            topk_weights = topk_weights.new_empty(
                (1, num_topk), dtype=topk_weights.dtype, device=topk_weights.device
            )
        alloc_recv_tokens = max(num_recv_tokens, 1)
        alloc_ctx = (
            torch.cuda.stream(self.get_comm_stream())
            if allocate_on_comm_stream
            else nullcontext()
        )
        with alloc_ctx:
            recv_x = torch.empty(
                (alloc_recv_tokens, x.size(1)), device=x.device, dtype=x.dtype
            )
            recv_topk_weights = (
                None
                if topk_weights is None
                else torch.empty(
                    (alloc_recv_tokens, num_topk),
                    device=x.device,
                    dtype=topk_weights.dtype,
                )
            )
        event = self.runtime.intranode_combine(
            x.data_ptr(),
            num_x_rows,
            x.size(1),
            Buffer._dtype_code(x.dtype),
            x.element_size(),
            0 if topk_weights is None else topk_weights.data_ptr(),
            num_topk,
            0 if bias_0 is None else bias_0.data_ptr(),
            0 if bias_1 is None else bias_1.data_ptr(),
            src_idx.data_ptr(),
            num_recv_tokens,
            rank_prefix_matrix.data_ptr(),
            channel_prefix_matrix.data_ptr(),
            send_head.data_ptr(),
            config,
            recv_x.data_ptr(),
            0 if recv_topk_weights is None else recv_topk_weights.data_ptr(),
            getattr(previous_event, "event", None),
            async_finish,
            allocate_on_comm_stream,
            self._ll_compute_stream_ptr(x.device),
        )
        recv_x = recv_x[:num_recv_tokens]
        if recv_topk_weights is not None:
            recv_topk_weights = recv_topk_weights[:num_recv_tokens]
        previous_tensors_to_record = (
            ()
            if previous_event is None or previous_event.extra_tensors is None
            else previous_event.extra_tensors
        )
        tensors_to_record = previous_tensors_to_record + (
            x,
            topk_weights,
            bias_0,
            bias_1,
            handle,
            recv_x,
            recv_topk_weights,
        )
        return (
            recv_x,
            recv_topk_weights,
            EventOverlap(
                event,
                tensors_to_record if async_finish else None,
            ),
        )

    # noinspection PyTypeChecker
    def internode_dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        handle: Optional[Tuple] = None,
        num_tokens_per_rank: Optional[torch.Tensor] = None,
        num_tokens_per_rdma_rank: Optional[torch.Tensor] = None,
        is_token_in_rank: Optional[torch.Tensor] = None,
        num_tokens_per_expert: Optional[torch.Tensor] = None,
        topk_idx: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        expert_alignment: int = 1,
        num_worst_tokens: int = 0,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[
        Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        List[int],
        Tuple,
        EventOverlap,
    ]:
        """
        Internode dispatch implementation, for more details, please refer to the `dispatch` docs.
        Normally, you should not directly call this function.
        """
        assert config is not None

        x, x_scales = x if isinstance(x, tuple) else (x, None)
        _require_dtype("x_scales", x_scales, torch.float32, torch.int32)
        _require_dtype("topk_idx", topk_idx, torch.int64)
        _require_dtype("topk_weights", topk_weights, torch.float32)
        _require_dtype("num_tokens_per_rank", num_tokens_per_rank, torch.int32)
        _require_dtype(
            "num_tokens_per_rdma_rank", num_tokens_per_rdma_rank, torch.int32
        )
        _require_dtype("num_tokens_per_expert", num_tokens_per_expert, torch.int32)
        _require_dtype("is_token_in_rank", is_token_in_rank, torch.bool)
        num_scales, scale_token_stride, scale_hidden_stride = (
            self._get_x_scales_metadata(x_scales)
        )
        num_topk = 0 if topk_idx is None else int(topk_idx.size(1))
        num_rdma_ranks = self.runtime.get_num_rdma_ranks()
        num_channels = int(getattr(config, "num_sms", Buffer.num_sms)) // 2
        if handle is not None:
            assert topk_idx is None and topk_weights is None
            (
                is_token_in_rank,
                rdma_channel_prefix_matrix,
                gbl_channel_prefix_matrix,
                recv_rdma_channel_prefix_matrix,
                recv_rdma_rank_prefix_sum,
                recv_gbl_channel_prefix_matrix,
                recv_gbl_rank_prefix_sum,
                num_recv_tokens,
                num_rdma_recv_tokens,
                recv_src_meta,
                send_rdma_head,
                send_nvl_head,
            ) = handle
            _require_handle_channels(
                "internode dispatch",
                config,
                rdma_channel_prefix_matrix=(rdma_channel_prefix_matrix, num_rdma_ranks),
                gbl_channel_prefix_matrix=(gbl_channel_prefix_matrix, self.group_size),
                recv_rdma_channel_prefix_matrix=(
                    recv_rdma_channel_prefix_matrix,
                    num_rdma_ranks,
                ),
                recv_gbl_channel_prefix_matrix=(
                    recv_gbl_channel_prefix_matrix,
                    self.group_size,
                ),
            )
            # Allocate at least 1 row so data_ptr() is never null (zero-token ranks
            # produce empty tensors whose data_ptr()==0, which trips C++ assertions).
            alloc_recv_tokens = max(num_recv_tokens, 1)
            alloc_ctx = (
                torch.cuda.stream(self.get_comm_stream())
                if allocate_on_comm_stream
                else nullcontext()
            )
            with alloc_ctx:
                recv_x = torch.empty(
                    (alloc_recv_tokens, x.size(1)), device=x.device, dtype=x.dtype
                )
                recv_x_scales = (
                    None
                    if x_scales is None
                    else torch.empty(
                        (
                            (alloc_recv_tokens,)
                            if x_scales.dim() == 1
                            else (alloc_recv_tokens, num_scales)
                        ),
                        device=x.device,
                        dtype=x_scales.dtype,
                    )
                )
            event = self.runtime.internode_dispatch(
                x.data_ptr(),
                x.size(0),
                x.size(1),
                x.element_size(),
                0 if x_scales is None else x_scales.data_ptr(),
                int(num_scales),
                int(scale_token_stride),
                int(scale_hidden_stride),
                0,
                int(num_topk),
                0,
                is_token_in_rank.data_ptr(),
                rdma_channel_prefix_matrix.data_ptr(),
                recv_rdma_rank_prefix_sum.data_ptr(),
                gbl_channel_prefix_matrix.data_ptr(),
                recv_gbl_rank_prefix_sum.data_ptr(),
                0,
                int(num_worst_tokens),
                True,
                int(num_rdma_recv_tokens),
                config,
                recv_x.data_ptr(),
                0 if recv_x_scales is None else recv_x_scales.data_ptr(),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                getattr(previous_event, "event", None),
                async_finish,
                allocate_on_comm_stream,
                self._ll_compute_stream_ptr(x.device),
            )
            previous_tensors_to_record = (
                ()
                if previous_event is None or previous_event.extra_tensors is None
                else previous_event.extra_tensors
            )
            tensors_to_record = previous_tensors_to_record + (
                x,
                x_scales,
                handle,
                recv_x,
                recv_x_scales,
            )
            # Slice back to the real number of received tokens.
            recv_x = recv_x[:num_recv_tokens]
            if recv_x_scales is not None:
                recv_x_scales = recv_x_scales[:num_recv_tokens]
            return (
                (recv_x, recv_x_scales) if x_scales is not None else recv_x,
                None,
                None,
                None,
                None,
                EventOverlap(
                    event,
                    tensors_to_record if async_finish else None,
                ),
            )
        else:
            assert (
                num_tokens_per_rank is not None
                and num_tokens_per_rdma_rank is not None
                and is_token_in_rank is not None
                and num_tokens_per_expert is not None
            )
            # Allocate prefix-matrix / prefix-sum tensors on comm_stream so
            # the PyTorch caching allocator ties their lifetime to comm_stream
            # (mirrors DeepEP's at::cuda::setCurrentCUDAStream(comm_stream)
            # around its torch::empty calls).
            alloc_ctx = (
                torch.cuda.stream(self.get_comm_stream())
                if allocate_on_comm_stream
                else nullcontext()
            )
            with alloc_ctx:
                rdma_channel_prefix_matrix = torch.empty(
                    (num_rdma_ranks, num_channels),
                    dtype=torch.int32,
                    device=x.device,
                )
                recv_rdma_rank_prefix_sum = torch.empty(
                    (num_rdma_ranks,),
                    dtype=torch.int32,
                    device=x.device,
                )
                gbl_channel_prefix_matrix = torch.empty(
                    (self.group_size, num_channels),
                    dtype=torch.int32,
                    device=x.device,
                )
                recv_gbl_rank_prefix_sum = torch.empty(
                    (self.group_size,),
                    dtype=torch.int32,
                    device=x.device,
                )
            (
                num_recv_tokens,
                num_rdma_recv_tokens,
                num_recv_tokens_per_expert_list,
                _,
            ) = self.runtime.internode_prepare(
                num_tokens_per_rank.data_ptr(),
                num_tokens_per_rdma_rank.data_ptr(),
                num_tokens_per_expert.data_ptr(),
                is_token_in_rank.data_ptr(),
                x.size(0),
                x.size(1),
                x.element_size(),
                int(num_scales),
                int(num_topk),
                int(num_tokens_per_expert.size(0)),
                int(expert_alignment),
                int(num_worst_tokens),
                config,
                rdma_channel_prefix_matrix.data_ptr(),
                recv_rdma_rank_prefix_sum.data_ptr(),
                gbl_channel_prefix_matrix.data_ptr(),
                recv_gbl_rank_prefix_sum.data_ptr(),
                getattr(previous_event, "event", None),
                False,
                False,
                self._ll_compute_stream_ptr(x.device),
            )
            # Allocate at least 1 row so data_ptr() is never null (zero-token ranks
            # produce empty tensors whose data_ptr()==0, which trips C++ assertions).
            alloc_recv_tokens = max(num_recv_tokens, 1)
            alloc_rdma_recv_tokens = max(num_rdma_recv_tokens, 1)
            with alloc_ctx:
                recv_x = torch.empty(
                    (alloc_recv_tokens, x.size(1)), device=x.device, dtype=x.dtype
                )
                recv_x_scales = (
                    None
                    if x_scales is None
                    else torch.empty(
                        (
                            (alloc_recv_tokens,)
                            if x_scales.dim() == 1
                            else (alloc_recv_tokens, num_scales)
                        ),
                        device=x.device,
                        dtype=x_scales.dtype,
                    )
                )
                recv_topk_idx = (
                    None
                    if topk_idx is None
                    else torch.empty(
                        (alloc_recv_tokens, topk_idx.size(1)),
                        dtype=topk_idx.dtype,
                        device=x.device,
                    )
                )
                recv_topk_weights = (
                    None
                    if topk_weights is None
                    else torch.empty(
                        (alloc_recv_tokens, topk_weights.size(1)),
                        dtype=topk_weights.dtype,
                        device=x.device,
                    )
                )
                recv_src_meta = torch.empty(
                    (alloc_recv_tokens, self.runtime.get_source_meta_bytes()),
                    dtype=torch.uint8,
                    device=x.device,
                )
                recv_rdma_channel_prefix_matrix = torch.empty(
                    (num_rdma_ranks, num_channels), dtype=torch.int32, device=x.device
                )
                recv_gbl_channel_prefix_matrix = torch.empty(
                    (self.group_size, num_channels), dtype=torch.int32, device=x.device
                )
                # Keep at least 1 row so data_ptr() is never null on the
                # DP-attention / TBO empty-micro-batch case (x.size(0) == 0).
                send_rdma_head = torch.empty(
                    (max(x.size(0), 1), num_rdma_ranks),
                    dtype=torch.int32,
                    device=x.device,
                )
                send_nvl_head = torch.empty(
                    (alloc_rdma_recv_tokens, self.runtime.get_num_max_nvl_peers()),
                    dtype=torch.int32,
                    device=x.device,
                )
            event = self.runtime.internode_dispatch(
                x.data_ptr(),
                x.size(0),
                x.size(1),
                x.element_size(),
                0 if x_scales is None else x_scales.data_ptr(),
                int(num_scales),
                int(scale_token_stride),
                int(scale_hidden_stride),
                0 if topk_idx is None else topk_idx.data_ptr(),
                int(num_topk),
                0 if topk_weights is None else topk_weights.data_ptr(),
                is_token_in_rank.data_ptr(),
                rdma_channel_prefix_matrix.data_ptr(),
                recv_rdma_rank_prefix_sum.data_ptr(),
                gbl_channel_prefix_matrix.data_ptr(),
                recv_gbl_rank_prefix_sum.data_ptr(),
                int(num_tokens_per_expert.size(0)),
                int(num_worst_tokens),
                False,
                int(num_rdma_recv_tokens),
                config,
                recv_x.data_ptr(),
                0 if recv_x_scales is None else recv_x_scales.data_ptr(),
                0 if recv_topk_idx is None else recv_topk_idx.data_ptr(),
                0 if recv_topk_weights is None else recv_topk_weights.data_ptr(),
                recv_src_meta.data_ptr(),
                recv_rdma_channel_prefix_matrix.data_ptr(),
                recv_gbl_channel_prefix_matrix.data_ptr(),
                send_rdma_head.data_ptr(),
                send_nvl_head.data_ptr(),
                None,
                async_finish,
                allocate_on_comm_stream,
                self._ll_compute_stream_ptr(x.device),
            )
            # Slice recv tensors back to the real number of received tokens.
            recv_x = recv_x[:num_recv_tokens]
            if recv_x_scales is not None:
                recv_x_scales = recv_x_scales[:num_recv_tokens]
            if recv_topk_idx is not None:
                recv_topk_idx = recv_topk_idx[:num_recv_tokens]
            if recv_topk_weights is not None:
                recv_topk_weights = recv_topk_weights[:num_recv_tokens]
            recv_src_meta = recv_src_meta[:num_recv_tokens]
            # Keep at least 1 row so data_ptr() is never null (zero-token combine
            # assertion guard, matching the alloc_rdma_recv_tokens pattern above).
            send_nvl_head = send_nvl_head[: max(num_rdma_recv_tokens, 1)]
            handle = (
                is_token_in_rank,
                rdma_channel_prefix_matrix,
                gbl_channel_prefix_matrix,
                recv_rdma_channel_prefix_matrix,
                recv_rdma_rank_prefix_sum,
                recv_gbl_channel_prefix_matrix,
                recv_gbl_rank_prefix_sum,
                num_recv_tokens,
                num_rdma_recv_tokens,
                recv_src_meta,
                send_rdma_head,
                send_nvl_head,
            )
            previous_tensors_to_record = (
                ()
                if previous_event is None or previous_event.extra_tensors is None
                else previous_event.extra_tensors
            )
            tensors_to_record = previous_tensors_to_record + (
                x,
                x_scales,
                topk_idx,
                topk_weights,
                num_tokens_per_rank,
                num_tokens_per_rdma_rank,
                num_tokens_per_expert,
                handle,
                recv_x,
                recv_x_scales,
                recv_topk_idx,
                recv_topk_weights,
            )
            # Mirror DeepEP's record_stream tail: tag every tensor read or
            # written by comm_stream so the caching allocator does not recycle
            # their storage on the compute stream mid-kernel.
            comm_stream = self.get_comm_stream()
            _record_stream_safe(tensors_to_record, comm_stream)
            if allocate_on_comm_stream:
                _record_stream_safe(tensors_to_record, torch.cuda.current_stream())
            return (
                (recv_x, recv_x_scales) if x_scales is not None else recv_x,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_list,
                handle,
                EventOverlap(
                    event,
                    tensors_to_record if async_finish else None,
                ),
            )

    # noinspection PyTypeChecker
    def internode_combine(
        self,
        x: torch.Tensor,
        handle: Union[tuple, list],
        topk_weights: Optional[torch.Tensor] = None,
        bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """
        Internode combine implementation, for more details, please refer to the `combine` docs.
        Normally, you should not directly call this function.
        """
        assert config is not None

        _require_dtype("topk_weights", topk_weights, torch.float32)

        # Unpack handle and bias
        (
            is_combined_token_in_rank,
            _,
            _,
            rdma_channel_prefix_matrix,
            rdma_rank_prefix_sum,
            gbl_channel_prefix_matrix,
            gbl_rank_prefix_sum,
            _,
            _,
            src_meta,
            send_rdma_head,
            send_nvl_head,
        ) = handle
        _require_handle_channels(
            "internode combine",
            config,
            rdma_channel_prefix_matrix=(
                rdma_channel_prefix_matrix,
                self.runtime.get_num_rdma_ranks(),
            ),
            gbl_channel_prefix_matrix=(gbl_channel_prefix_matrix, self.group_size),
        )
        bias_0, bias_1 = Buffer._unpack_bias(bias)
        _require_dtype("bias", bias_0, x.dtype)
        _require_dtype("bias", bias_1, x.dtype)

        num_combined_tokens = int(is_combined_token_in_rank.size(0))
        num_topk = 0 if topk_weights is None else int(topk_weights.size(1))

        # Allocate at least 1 row so data_ptr() is never null (zero-token ranks
        # produce empty tensors whose data_ptr()==0, which trips C++ assertions).
        alloc_combined_tokens = max(num_combined_tokens, 1)
        num_x_rows = x.size(0)
        if num_x_rows == 0:
            x = x.new_empty((1, x.size(1)))
        if src_meta.size(0) == 0:
            src_meta = src_meta.new_empty((1,) + src_meta.shape[1:])

        alloc_ctx = (
            torch.cuda.stream(self.get_comm_stream())
            if allocate_on_comm_stream
            else nullcontext()
        )
        with alloc_ctx:
            combined_x = torch.empty(
                (alloc_combined_tokens, x.size(1)), device=x.device, dtype=x.dtype
            )
            combined_topk_weights = (
                None
                if topk_weights is None
                else torch.empty(
                    (alloc_combined_tokens, num_topk),
                    device=x.device,
                    dtype=topk_weights.dtype,
                )
            )
        event = self.runtime.internode_combine(
            x.data_ptr(),
            num_x_rows,
            x.size(1),
            Buffer._dtype_code(x.dtype),
            x.element_size(),
            0 if topk_weights is None else topk_weights.data_ptr(),
            num_topk,
            0 if bias_0 is None else bias_0.data_ptr(),
            0 if bias_1 is None else bias_1.data_ptr(),
            src_meta.data_ptr(),
            num_combined_tokens,
            is_combined_token_in_rank.data_ptr(),
            rdma_channel_prefix_matrix.data_ptr(),
            rdma_rank_prefix_sum.data_ptr(),
            gbl_channel_prefix_matrix.data_ptr(),
            send_rdma_head.data_ptr(),
            send_nvl_head.data_ptr(),
            config,
            combined_x.data_ptr(),
            0 if combined_topk_weights is None else combined_topk_weights.data_ptr(),
            getattr(previous_event, "event", None),
            async_finish,
            allocate_on_comm_stream,
            self._ll_compute_stream_ptr(x.device),
        )
        # Slice back to the real number of combined tokens.
        combined_x = combined_x[:num_combined_tokens]
        if combined_topk_weights is not None:
            combined_topk_weights = combined_topk_weights[:num_combined_tokens]
        previous_tensors_to_record = (
            ()
            if previous_event is None or previous_event.extra_tensors is None
            else previous_event.extra_tensors
        )
        tensors_to_record = previous_tensors_to_record + (
            x,
            topk_weights,
            bias_0,
            bias_1,
            handle,
            combined_x,
            combined_topk_weights,
        )
        # See internode_dispatch above for rationale on record_stream tail.
        comm_stream = self.get_comm_stream()
        _record_stream_safe(tensors_to_record, comm_stream)
        if allocate_on_comm_stream:
            _record_stream_safe(tensors_to_record, torch.cuda.current_stream())
        return (
            combined_x,
            combined_topk_weights,
            EventOverlap(
                event,
                tensors_to_record if async_finish else None,
            ),
        )

    def clean_low_latency_buffer(
        self, num_max_dispatch_tokens_per_rank: int, hidden: int, num_experts: int
    ) -> None:
        """
        As low-latency kernels require part of the buffer to be zero-initialized, so it is vital to clean the buffer
            if the buffer is dirty at some time.
        For example, after running the normal dispatch/combine, you must run this function before executing any
            low-latency kernel.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_experts: the number of all experts.
        """
        compute_stream_ptr = self._ll_compute_stream_ptr(torch.device("cuda"))
        self.runtime.clean_low_latency_buffer(
            num_max_dispatch_tokens_per_rank,
            hidden,
            num_experts,
            compute_stream_ptr,
        )
