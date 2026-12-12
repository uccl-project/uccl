# Architecture

UCCL Lite separates topology discovery, collective planning, low-level transport
executors, exact-workload qualification, and NCCL integration into distinct layers.

## 1. Topology Discovery & Planning (`src/topology/`, `src/planner/`)

- `inspectTopology()` passively reads CUDA device properties, P2P accessibility,
  PCIe topology, NUMA affinity, and NIC metadata without allocating GPU memory or
  changing the caller's active CUDA device.
- `selectPeerGatherPlan()` (`peer_plan.cc`) orders participating ranks along
  NUMA/PCIe locality boundaries for ring and power-of-2 hypercube exchanges while
  keeping logical rank order intact for caller buffers.
- Additional planners model sparse P2P spanning trees (`peer_tree.hpp`), direct
  multi-node exchange (`direct_plan.cc`), and hierarchical network rails
  (`network_plan.cc`, `measured_network_plan.cc`, `overlap_model.cc`).

## 2. Collective Executors (`src/collectives/`, `src/multinode/`)

- **`PeerStagedCollectives`** (`peer_staged.cu`) implements single-node P2P
  AllReduce, AllGather, and ReduceScatter for FP32 and BF16 with four full-mesh
  fast paths plus a sparse P2P tree fallback:
  - `peer_ll.cuh`: 16-byte flagged LL16 packet exchange for low-latency FP32 messages
    (capped at 8–16 KiB on Ada/pre-Blackwell to avoid `STG.E.128.STRONG.SYS`
    serialization; up to 128 KiB on Blackwell `sm_120`).
  - `peer_direct_sm.cuh`: SM-driven direct P2P all-to-all and power-of-2 hypercube
    for pre-Blackwell GPUs across small/medium sizes (`4 KiB–2 MiB`).
  - `peer_ring_sm.cuh`: bidirectional CW+CCW SM ring for `4 KiB–8 MiB` with
    SM-count-aware lane sizing (preventing wave tail stalls on smaller-SM GPUs).
  - `peer_ring_ce.cuh`: pipelined MSCCL++ Copy-Engine ring (`>= 8 MiB`) with
    4 lanes and double-buffered ping-pong staging banks, saturating PCIe Gen4/Gen5
    full-duplex links (~52.3 GB/s on 8x RTX PRO 6000, ~19.6 GB/s on 4x L4 dual-socket).
  - Shared PTX/BF16/release-acquire helpers live in `peer_primitives.cuh`.
- **Host-packet & Direct-exchange backends** (`multiprocess_collectives.cc`,
  `multiprocess_packet_ag.cu`, `cpu_executor.cc`, `direct_exchange.cu`,
  `src/multinode/mscclpp_backend.cu`) support host-staged BF16 collectives and
  multi-node RDMA/TCP execution.

## 3. Prepared Runtime (`src/runtime/`)

- `PreparedLocalRuntime` (`prepared_local.cu`) and `PreparedNetworkRuntime`
  (`prepared_network.cu`) are unified behind `PreparedRuntime` (`prepared.cc`).
- Preparation is collective and exact-workload scoped: each `(op, count, layouts)`
  request runs paired ABBA timing and full oracle verification against the caller's
  native NCCL baseline (`qualification.cuh`). Only verified candidates that beat
  native NCCL with non-overlapping sample ranges are admitted; all other sizes or
  unsupported topologies fall back cleanly to native NCCL.

## 4. NCCL Integration (`integration/nccl_lite/prepared/`)

- `libuccl_lite_nccl_prepared.so` (`prepared_api.h`) offers an explicit C API
  for attaching a prepared runtime to an existing `ncclComm_t`.
- `libuccl_lite_nccl_prepared_abi.so` (`prepared_abi.h`) interposes standard
  `nccl*` symbols via `LD_PRELOAD`, coordinates single-node calls through a
  lock-free POSIX shared-memory agreement barrier (`local_agreement.hpp`), and
  supports dynamic serving via `UCCL_LITE_DROPIN=1`. Exact-workload qualification
  is requested explicitly through `ucclLiteNcclPrepare()` or the session C API.
