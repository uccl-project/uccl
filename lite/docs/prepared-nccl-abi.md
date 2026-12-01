# Prepared NCCL ABI Interposer

`build/integration/libuccl_lite_nccl_prepared_abi.so` provides a drop-in
`LD_PRELOAD` interposer for unmodified NCCL applications.

## Environment Variables

- `LD_PRELOAD=/abs/path/to/libuccl_lite_nccl_prepared_abi.so`: intercepts standard `nccl*` calls.
- `UCCL_LITE_REAL_NCCL=/abs/path/to/libnccl.so.2`: real native NCCL shared library used as the baseline and fallback.
- `UCCL_LITE_AUTO_INIT=1`: enables opt-in automatic workload preparation during `ncclCommInitRank*`.
- `UCCL_LITE_AUTO_MANIFEST=/path/to/manifest`: exact list of collective shapes to qualify at communicator initialization.
- `UCCL_LITE_DROPIN=1`: enables opt-in dynamic drop-in mode for serving engines (such as vLLM) with dynamic token batch sizes, mixed init/metadata dtypes, and CUDA Graph capture (no manifest required).
  - `UCCL_LITE_DROPIN_CAPACITY` (default `134217728`, 128 MiB): per-rank peer staging capacity in bytes (capped at 1 GiB).
  - `UCCL_LITE_DROPIN_MIN_BYTES` / `UCCL_LITE_DROPIN_MAX_BYTES` (default `4096` / capacity): accelerated message size window.
  - `UCCL_LITE_DROPIN_CAPTURE` (default `1`): capture pure-GPU peer kernels (`<= 8 MiB`) directly into external CUDA Graphs via `PeerStagedCollectives::enqueueCapture`.
  - `UCCL_LITE_DROPIN_SYNC_CE` (default `1`): synchronize the stream after `> 8 MiB` Copy-Engine ring collectives so lazy PyTorch `cudaMalloc`/`cuModuleLoad` calls do not contend with the MSCCL++ `ProxyService` thread.
  - `UCCL_LITE_DROPIN_OPS` (default `ar,ag,rs`): comma-separated subset of collectives to accelerate.

Always pass `LD_PRELOAD` to the rank processes (for example `mpirun -np N env LD_PRELOAD=... ./app`)
rather than to the `mpirun` launcher itself.

## Auto-Init Manifest Format

```text
uccl-lite-auto-prepare-v1
dtype float32
capacity 268435456
flags 31
requests 3
allreduce 256 in 256
allgather 64 out 256
reducescatter 64 out 256
```

- `dtype`: `float32`, `bfloat16`, or `float16`.
- `capacity`: maximum complete message size in bytes (up to `1073741824`, 1 GiB).
- `flags`: bitmask of `ucclLiteOptionFlags` (`prepared_api.h`; `31` enables peer, host, packet, network, and resource probing).
- Each request line specifies `<op> <count> <in|out> <alignment>` (or explicit per-rank layouts with `ranks <N> ...`).
  For `allreduce`, `count` is total elements; for `allgather` / `reducescatter`, `count` is per-rank elements.
- You can generate a matching manifest automatically with:
  ```sh
  ./build/uccl_lite_bench --write-manifest /tmp/bench.manifest --ranks 4 --dtype fp32 --min-bytes 1024 --max-bytes 268435456
  ```

## Fallback & Safety Guarantees

- **Exact qualification**: Every manifest request is verified for numerical/bitwise
  correctness and timed against native NCCL using paired ABBA blocks. Requests where
  native NCCL is faster (for example large messages on single-socket PHB L4 or
  non-P2P dual-socket L4) remain on native NCCL with zero accelerated resource overhead.
- **Native handoff**: Unsupported operations, mismatched layouts/dtypes, non-blocking
  communicator init, NCCL groups, P2P sends/recvs, or external CUDA stream capture
  delegate cleanly to native NCCL.
- **Diagnostics**: Call `ucclLiteNcclReport()` (or pass `--report` to `uccl_lite_bench`)
  to inspect JSON admission counts, per-plan timings, and accelerated vs native call totals.

## PyTorch / vLLM Integration Notes

- **Communicator warmup signatures**: Frameworks that run a dummy init collective
  (for example, vLLM `PyNcclCommunicator.__init__` calls out-of-place FP32
  `ncclAllReduce` with `count=1`) must include that signature in
  `UCCL_LITE_AUTO_MANIFEST` (e.g. `allreduce 1 out 256`) so the warmup call
  does not trigger terminal native handoff. Note that a single communicator binds
  one dtype; passing an FP32 warmup on a BF16 communicator hands off to native NCCL.
- **Pre-warming lazy CUDA modules / allocator**: Large collectives (`>= 8 MiB`)
  use the MSCCL++ Copy-Engine proxy thread (`peer_ring_ce`). In PyTorch, warm up
  model kernels and caching allocator before launching asynchronous `>= 8 MiB`
  collectives so first-time lazy `cuModuleLoad` or `cudaMalloc` does not block
  the primary CUDA context while `ProxyService` issues `cudaMemcpyAsync`.
- **Stock vLLM serving (`UCCL_LITE_DROPIN=1`)**: For unmodified `vllm serve`
  deployments (including Full + Piecewise CUDA Graphs), swap the NCCL library
  purely via environment variables with no vLLM code or flag changes:
  ```sh
  VLLM_NCCL_SO_PATH=/abs/path/to/libuccl_lite_nccl_prepared_abi.so \
  UCCL_LITE_REAL_NCCL=/abs/path/to/libnccl.so.2 \
  UCCL_LITE_DROPIN=1 \
  vllm serve /path/to/model --tensor-parallel-size 8
  ```
  `DropinComm` lazily initializes `PeerStagedCollectives` on the first eligible
  `>= 4 KiB` BF16/FP32 collective (leaving unused communicators such as `ep:0`
  untouched), forwards mismatched-dtype or out-of-range metadata calls to native
  NCCL without permanently retiring the communicator, captures `<= 8 MiB`
  decode collectives into vLLM's CUDA Graphs, and retires cleanly via a
  LIFO `atexit` hook even if worker processes exit without calling
  `ncclCommDestroy`.
