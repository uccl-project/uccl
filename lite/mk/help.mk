# Included from lite/Makefile; paths are relative to lite/.

help:
	@printf '%s\n' 'Topology-driven runtime targets:' '  make prepared-runtime prepared-runtime-check: unified discovery/selection API and checks' '  make topology calibrate-hardware planner: discovery, calibration and resource planning' '  make peer-runtime: standalone peer library' '  make prepared-local-runtime: multiprocess selection core' '  make prepared-network-runtime prepared-network-check: distributed caller-baseline selection and checks' '  make nccl-runtime: common strict NCCL adapter' '  make native-nccl-fallback: optional caller-owned native adapter' '  make nccl-prepared-api nccl-prepared-api-check: native communicator C extension and checks' '  make nccl-prepared-abi nccl-auto-init-check: native NCCL ABI with opt-in automatic preparation' '  make prepared-local-check prepared-scalar-check prepared-graph-check: build correctness clients' '  make network-runtime-check: build the two-host registry checker' 'See docs/build.md and docs/topology-runtime-status.md for supported capabilities.'
	@printf '%s\n' 'UCCL Lite targets:' '  make single-node  (default): AllReduce and All-to-All' '  make peer-collectives: four-GPU AllGather/ReduceScatter + NCCL comparison' '  make fusion: dense and expert-parallel MoE benchmarks' '  make probes: hardware topology/bandwidth and GEMM/overlap diagnostics' '  make headers: compile-check reusable MoE headers' '  make all: all of the above' '  make multinode: two-node benchmarks (Open MPI required)' '  make <name>: build one executable, e.g. multinode_allreduce' 'See docs/build.md for dependency paths and launch commands.'
	@printf '%s\n' '  make cpu-router: optional static/shared CPU-router module' '  make local-collectives: two-NUMA BF16 fallback library' '  make adaptive-collectives: BF16 dispatcher + local/router calibration (optional NCCL control)' '  make router-checks local-collectives-check: core, policy, eager, and graph correctness executables'
	@printf '%s\n' '  make eight-gpu-alltoall: BF16 host/peer paths against NCCL on two four-GPU NUMA groups'
	@printf '%s\n' '  make nccl_4l4_mpi_baseline nccl_2x4l4_baseline: checked FP32 AllReduce and AR/AG/RS controls'
	@printf '%s\n' '  make multinode_host_allgather: experimental two-copy host-RDMA AllGather + NCCL control'
	@printf '%s\n' '  make host-memory-bw-triad: NUMA-local large-working-set host DRAM probe'
	@printf '%s\n' '  make peer-ag-rs-packet: FP32 AllGather peer paths plus optional host-packet router'

	@printf '%s\n' '  make peer-ring-check: signed-input asynchronous ring RS check' '  make peer-hybrid-allreduce peer-hybrid-check: experimental in-place ring/packet AR and independent check'

	@printf '%s\n' '  make peer-small-medium-check: phased LL and host-gather checks' '  make resident-collectives resident-check: experimental prepared collectives and boundary checks'
	@printf '%s\n' '  make compact-collectives: experimental BF16 mapped-host AG and resident AR/AG/RS, with router/NCCL controls'

# Included from lite/Makefile; paths are relative to lite/.

.PHONY: help
