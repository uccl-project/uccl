# Prepared NCCL ABI Interposer

`build/integration/libuccl_lite_nccl_prepared_abi.so` provides a drop-in
`LD_PRELOAD` interposer for unmodified NCCL applications.

## Environment Variables

- `LD_PRELOAD=/abs/path/to/libuccl_lite_nccl_prepared_abi.so`: intercepts standard `nccl*` calls.
- `UCCL_LITE_REAL_NCCL=/abs/path/to/libnccl.so.2`: real native NCCL shared library used as the baseline and fallback.
- `UCCL_LITE_DROPIN=1`: enables opt-in dynamic drop-in mode for serving engines (such as vLLM) with dynamic token batch sizes and mixed init/metadata dtypes. Peer resources are prepared lazily. Prepared FP32 requests can retain peer acceleration in external CUDA Graphs.
  - `UCCL_LITE_DROPIN_CAPACITY` (default `134217728`, 128 MiB): per-rank peer staging capacity in bytes (capped at 1 GiB).
  - `UCCL_LITE_DROPIN_MIN_BYTES` / `UCCL_LITE_DROPIN_MAX_BYTES` (default `4096` / capacity): accelerated message size window.
  - `UCCL_LITE_DROPIN_CAPTURE` (default `1`): enable ordered external capture for already-prepared FP32 peer calls up to 8 MiB complete size. BF16 capture, capture before peer warmup, and setting this flag to `0` retain a permanent native handoff. Unsupported shapes/operators in an otherwise supported FP32 capture use native NCCL within the same ordering chain.
  - `UCCL_LITE_DROPIN_SYNC_CE` (default `1`): synchronize the stream after `> 8 MiB` Copy-Engine ring collectives so lazy PyTorch `cudaMalloc`/`cuModuleLoad` calls do not contend with the MSCCL++ `ProxyService` thread.
  - `UCCL_LITE_DROPIN_OPS` (default `ar,ag,rs`): comma-separated subset of collectives to accelerate.

Always pass `LD_PRELOAD` to the rank processes (for example `mpirun -np N env LD_PRELOAD=... ./app`)
rather than to the `mpirun` launcher itself.

## Explicit Preparation

Applications that need exact-workload qualification call `ucclLiteNcclPrepare()`
after creating a ready, blocking native communicator. Distribute a shared ID
obtained from `ucclLiteGetUniqueId()`, initialize `ucclLiteOptions`, and supply the ordered
`ucclLiteRequest` list with each rank's exact layouts. Preparation is collective,
requires idle execution outside groups/capture, and keeps the native communicator
available as the baseline and fallback. See
[`prepared_abi.h`](../integration/nccl_lite/prepared/prepared_abi.h) and the
[explicit ABI check](../tests/nccl_mscclpp/prepared_abi.cu) for the contract and
an executable example.

The session API (`ucclLiteAttach` / `ucclLitePrepare` / `ucclLiteEnqueue`) is also
available. Automatic manifest-based preparation at communicator initialization
has been removed. Loading the interposer alone leaves calls on native NCCL;
use explicit preparation or enable dynamic drop-in mode.

## Fallback & Safety Guarantees

- **Exact qualification**: Every explicitly prepared request is verified for numerical/bitwise
  correctness and timed against native NCCL using paired ABBA blocks. Requests where
  native NCCL is faster (for example large messages on single-socket PHB L4 or
  non-P2P dual-socket L4) remain on native NCCL with zero accelerated resource overhead.
- **Explicit-mode native handoff**: Unsupported operations, mismatched
  layouts/dtypes, NCCL groups, P2P sends/recvs, or external CUDA stream capture
  delegate cleanly to native NCCL. Explicit preparation requires a ready,
  blocking communicator.
- **Dynamic initialization**: DROPIN leaves nonblocking communicators on native
  NCCL without creating peer resources or running a blocking bootstrap.
- **Diagnostics**: Call `ucclLiteNcclReport()` (or pass `--report` to `uccl_lite_bench`)
  to inspect JSON admission counts, per-plan timings, and accelerated vs native call totals.

## PyTorch / vLLM Integration Notes

- **Communicator warmup signatures**: If using explicit preparation, include
  framework initialization collectives in the request list when preparing
  before warmup. Undeclared requests hand the communicator to native NCCL.
  Dynamic drop-in forwards small or unsupported warmup calls without allocating
  peer resources and initializes its peer executor on the first eligible call.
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
  Registration exchanges placement/policy metadata and establishes a CPU
  agreement channel. Grouped initialization, multiple ranks per process,
  differing policies, missing shared-memory access, or non-P2P placement retain
  native ownership without allocating peer staging or starting proxy workers.
  `PeerStagedCollectives` is still initialized lazily on the first eligible
  `>= 4 KiB` BF16/FP32 collective.

  Every nonempty collective agrees its route across ranks before dispatch.
  Eager native fallbacks (such as a different dtype, size, or reduction operator)
  record completion events before later peer calls, including across streams.
  A group on any rank or a preceding P2P call hands future API calls to native
  NCCL permanently. Previously captured peer graphs remain ordered with that
  native work; a grouped completion is published only after `ncclGroupEnd` has
  actually enqueued the work. The direct runtime's owned `prepareGraph` /
  `launchGraph` interface remains available.

  Prepared FP32 capture uses a shared CUDA completion event, one external wait
  at each graph's root, and one private completion-publication leaf. Captured
  collectives are chained through graph dependencies, including across streams;
  the leaf is extended to cover the latest collective rather than publishing an
  event after every call. Each replay therefore waits for prior communicator
  work and publishes completion for later graphs or eager calls. Native calls
  within the capture participate in the same chain. All ranks must capture and
  launch corresponding collective sequences, as required by NCCL.

  CUDA user objects retain peer memory and the completion event for graphs,
  executable graphs, and clones. CUDA callbacks queue resource reclamation for
  a later application-thread ABI entry; process exit also drains outstanding
  graph work before MSCCL++ teardown. Native NCCL graphs retain their own
  communicator lifetime requirements.

  The historical graph-accelerated vLLM measurements predate these ordering and
  routing changes. Local FP32 graph microbenchmarks do not validate historical
  eight-GPU serving throughput; end-to-end performance still needs remeasurement.

## Regression Checks

Build with `make peer-ll-consistency-check nccl-dropin-check`, then run on the
four-GPU P2P topology (set `UCCL_LITE_REAL_NCCL` to your native library):

```sh
mpirun -np 4 ./build/uccl_lite_peer_ll_consistency_check
mpirun -np 4 ./build/uccl_lite_dropin_check streams fp32
mpirun -np 4 ./build/uccl_lite_dropin_check capture bf16
mpirun -np 4 ./build/uccl_lite_dropin_check groups fp32
mpirun -np 4 ./build/uccl_lite_dropin_check group-first bf16
mpirun -np 4 ./build/uccl_lite_dropin_check mixed-init fp32
mpirun -np 2 ./build/uccl_lite_dropin_check multi-local fp32
```

The drop-in check also supports `p2p` and `policy`; all modes accept both
`fp32` and `bf16`. It asserts full outputs/guards and diagnostic routing counts.

The extended graph suite is built with `make nccl-dropin-graph-check`. Run
`mpirun -np 4 ./build/uccl_lite_dropin_graph_check MODE`, where `MODE` is `mixed`,
`two`, `concurrent`, `group`, `group-single`, `lifetime`, `exit`, `early`, `reclaim`, or
`ag-rs`. It covers native/peer mixtures, two-stream captures, overlapping graph
lifetimes, cloned graphs, ordered native groups, resource retention after
communicator destruction, and process-exit cleanup.

The native-initialization checks are built with `make nccl-init-check`. Run
`mpirun -np 4 ./build/uccl_lite_nccl_init_check MODE` with `native`,
`removed-option`, `group`, `nonblocking`, or `env-nonblocking`. They verify that
plain native initialization and nonblocking communicators create no UCCL state,
and obsolete automatic-preparation settings do not trigger preparation.
