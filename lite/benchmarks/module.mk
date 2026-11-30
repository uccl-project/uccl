# Included from lite/Makefile; paths are relative to lite/.

COLLECTIVES := allreduce alltoall

PEER_COLLECTIVES := peer_ag_rs

NCCL_CONTROLS := nccl_4l4_mpi_baseline nccl_2x4l4_baseline

MULTINODE := multinode_allreduce multinode_cpu_router host_hierarchical_allreduce

HOST_MULTINODE := multinode_host_allgather multinode_host_rdma_allgather

FUSION := dense_fusion fused_moe fused_moe_layer fused_moe_layer_qwen router_fusion_8l4

PROBES := gemm_probe mma_gemm_probe mma_peak_probe moe_overlap_probe cutlass_gemm_probe hardware_profiler

ALL_NAMES := $(COLLECTIVES) $(PEER_COLLECTIVES) $(NCCL_CONTROLS) $(MULTINODE) $(HOST_MULTINODE) host_allreduce $(FUSION) $(PROBES)

BIN = $(addprefix $(BUILD)/uccl_lite_,$(1))

all: single-node peer-collectives fusion probes headers

single-node: $(call BIN,$(COLLECTIVES))

peer-collectives: $(call BIN,$(PEER_COLLECTIVES))

peer-ag-rs-packet: $(BUILD)/uccl_lite_peer_ag_rs_packet

eight-gpu-alltoall: $(BUILD)/uccl_lite_alltoall_8l4

duplex-allgather-8l4: $(BUILD)/uccl_lite_duplex_allgather_8l4

host-memory-bw-triad: $(BUILD)/host_memory_bw_4l4_20261111/stream_triad

fusion: $(call BIN,$(FUSION))

probes: $(call BIN,$(PROBES))

multinode: $(call BIN,$(MULTINODE) host_allreduce)

headers: $(BUILD)/header_check.o

$(ALL_NAMES): %: $(BUILD)/uccl_lite_%

$(call BIN,allreduce alltoall): $(BUILD)/uccl_lite_%: benchmarks/collectives/%.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 $(MSCCLPP_INC) $< -o $@ $(MSCCLPP_LIB) -lcudart -lpthread

$(BUILD)/uccl_lite_peer_ag_rs: benchmarks/collectives/peer_ag_rs.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MSCCLPP_INC) -I$(NCCL_HOME)/include $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

$(BUILD)/uccl_lite_peer_ag_rs_packet: benchmarks/collectives/peer_ag_rs.cu $(BUILD)/cpu_router/libuccl_lite_cpu_router.a | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_PACKET_ROUTER $(MSCCLPP_INC) $(ROUTER_INC) -I$(NCCL_HOME)/include $< $(ROUTER_STATIC) -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl

$(BUILD)/uccl_lite_nccl_4l4_mpi_baseline: benchmarks/collectives/nccl_4l4_mpi_baseline.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

$(BUILD)/uccl_lite_nccl_2x4l4_baseline: benchmarks/collectives/nccl_2x4l4_baseline.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

$(BUILD)/uccl_lite_alltoall_8l4: benchmarks/collectives/alltoall_8l4_bench.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -I$(NCCL_HOME)/include $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread

$(BUILD)/uccl_lite_duplex_allgather_8l4: benchmarks/cpu_router/duplex_allgather_8l4.cu $(BUILD)/cpu_router/libuccl_lite_cpu_router.a | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(ROUTER_INC) -I$(NCCL_HOME)/include $< $(ROUTER_STATIC) -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl

$(call BIN,$(MULTINODE)): $(BUILD)/uccl_lite_%: benchmarks/collectives/%.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 $(IB_INC) $(MPI_INC) $< -o $@ $(IB_LIB) $(MPI_LIB) -lcudart -lpthread

$(BUILD)/uccl_lite_multinode_cpu_router: benchmarks/collectives/multinode_allreduce.cu

$(BUILD)/uccl_lite_multinode_host_allgather: benchmarks/collectives/multinode_host_allgather.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -lcudart -lpthread

# Optional pre-registered host RDMA data plane; the MPI-only target stays independent.
$(BUILD)/uccl_lite_multinode_host_rdma_allgather: benchmarks/collectives/multinode_host_allgather.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 -DUCCL_LITE_HOST_RDMA $(IB_INC) $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(IB_LIB) $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -lcudart -lpthread

# This fallback deliberately has no MSCCL++ dependency or GPU-memory registration.
$(BUILD)/uccl_lite_host_allreduce: benchmarks/collectives/host_allreduce.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 $(MPI_INC) $< -o $@ $(MPI_LIB) -lcudart -lpthread

$(call BIN,dense_fusion fused_moe fused_moe_layer): $(BUILD)/uccl_lite_%: benchmarks/fusion/%.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(FUSION_FLAGS) $(FUSION_INC) $< -o $@ $(FUSION_LIB) -lcudart -lpthread

$(BUILD)/uccl_lite_router_fusion_8l4: benchmarks/fusion/router_fusion_8l4.cu $(BUILD)/cpu_router/libuccl_lite_cpu_router.a | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(FUSION_FLAGS) $(ROUTER_INC) -I$(NCCL_HOME)/include $< $(ROUTER_STATIC) -o $@ -L$(NCCL_HOME)/lib -lnccl -lcublas -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl

$(BUILD)/uccl_lite_fused_moe_layer_qwen: benchmarks/fusion/fused_moe_layer.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DMOE_QWEN36 $(FUSION_FLAGS) $(FUSION_INC) $< -o $@ $(FUSION_LIB) -lcudart -lpthread

$(call BIN,gemm_probe mma_gemm_probe mma_peak_probe moe_overlap_probe): $(BUILD)/uccl_lite_%: benchmarks/probes/%.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 $< -o $@ -lcublas

$(BUILD)/uccl_lite_cutlass_gemm_probe: benchmarks/probes/cutlass_gemm_probe.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(FUSION_FLAGS) -Iinclude/uccl_lite -I$(CUTLASS_HOME)/include $< -o $@ -lcublas

$(BUILD)/uccl_lite_hardware_profiler: benchmarks/probes/hardware_profiler.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $< -o $@ -Xcompiler=-pthread

$(BUILD)/host_memory_bw_4l4_20261111/stream_triad: benchmarks/probes/host_memory_triad.cc | $(BUILD)
	mkdir -p $(@D)
	$(CXX) -O3 -march=native -fopenmp -std=c++17 $< -o $@

$(BUILD)/header_check.o: benchmarks/header_check.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(FUSION_FLAGS) $(FUSION_INC) -c $< -o $@

compact-collectives: $(BUILD)/uccl_lite_compact_collectives

$(BUILD)/uccl_lite_compact_collectives: benchmarks/cpu_router/compact_collectives.cu benchmarks/cpu_router/compact_transport.cuh benchmarks/cpu_router/host_ring.cuh $(ROUTER_STATIC) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(ROUTER_INC) -I$(NCCL_HOME)/include $< $(ROUTER_STATIC) -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl

# Historical figures are rendered from a verified bundle into a fresh build directory.
BENCHMARK_SNAPSHOT ?= $(BUILD)/uccl-lite-benchmarks-v1

benchmark-figures: FIGURE_SUITE := all

nccl-dropin-figures: FIGURE_SUITE := nccl-dropin

nccl-local8-figures: FIGURE_SUITE := nccl-local8

benchmark-figures nccl-dropin-figures nccl-local8-figures:
	@test -f "$(BENCHMARK_SNAPSHOT)/reproduce.sh" || { echo "Extract the benchmark bundle first; see benchmarks/README.md." >&2; exit 1; }
	@mkdir -p "$(BUILD)"
	@cd "$(BUILD)" && BENCHMARK_SNAPSHOT="$(abspath $(BENCHMARK_SNAPSHOT))" \
	  PYTHON="$(if $(findstring /,$(PYTHON)),$(abspath $(PYTHON)),$(PYTHON))" \
	  bash "$(abspath $(BENCHMARK_SNAPSHOT))/reproduce.sh" "$(FIGURE_SUITE)"

peer-hybrid-allreduce: $(BUILD)/uccl_lite_peer_hybrid_allreduce

$(BUILD)/uccl_lite_peer_hybrid_allreduce: benchmarks/collectives/peer_hybrid_allreduce.cu benchmarks/collectives/peer_ag_rs.cu $(BUILD)/cpu_router/libuccl_lite_cpu_router.a | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_PACKET_ROUTER $(MSCCLPP_INC) $(ROUTER_INC) -I$(NCCL_HOME)/include $< $(ROUTER_STATIC) -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl

resident-collectives: $(BUILD)/uccl_lite_resident_collectives

$(BUILD)/uccl_lite_resident_collectives: benchmarks/collectives/resident_collectives.cu benchmarks/collectives/peer_ag_rs.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MSCCLPP_INC) -I$(NCCL_HOME)/include $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

JOINT_OBJECTS := $(CORE_CALL_OBJECT) $(BUILD)/joint_collectives.o $(BUILD)/peer_collectives.o $(PLANNER_OBJECTS) $(BUILD)/runtime/peer_calibration.o $(BUILD)/topology/calibration.o

joint-bench: $(BUILD)/uccl_lite_joint_bench

joint-nccl-reference: $(BUILD)/uccl_lite_joint_nccl_reference

$(BUILD)/uccl_lite_joint_bench: benchmarks/joint/joint_bench.cu $(JOINT_OBJECTS) $(ROUTER_STATIC) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(ROUTER_INC) -I$(NCCL_HOME)/include $< $(JOINT_OBJECTS) $(ROUTER_STATIC) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl -o $@

$(BUILD)/uccl_lite_joint_nccl_reference: benchmarks/joint/joint_bench.cu benchmarks/cpu_router/nccl_identity.hpp | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DNCCL_REFERENCE_ONLY -I$(NCCL_HOME)/include $< -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -o $@

pro6000-ag-rs: $(BUILD)/uccl_lite_pro6000_ag_rs

pro6000-ag-rs-reference: $(BUILD)/uccl_lite_pro6000_ag_rs_nccl

$(BUILD)/uccl_lite_pro6000_ag_rs: benchmarks/collectives/pcie_ring_ag_rs.cu benchmarks/collectives/pcie_ring_ag_rs.cuh benchmarks/collectives/pcie_hierarchical_allreduce.cuh include/uccl_lite/allreduce_validation.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 -Iinclude $(MSCCLPP_INC) $< -o $@ $(MSCCLPP_LIB) -lcudart -lpthread

$(BUILD)/uccl_lite_pro6000_ag_rs_nccl: benchmarks/collectives/pcie_ring_ag_rs.cu include/uccl_lite/allreduce_validation.cuh benchmarks/collectives/nccl_abi_report.hpp | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 -DUCCL_LITE_NCCL_REFERENCE -Iinclude -Ibenchmarks $(MSCCLPP_INC) -I$(NCCL_HOME)/include $< -o $@ $(MSCCLPP_LIB) -L$(NCCL_HOME)/lib -l:libnccl.so.2 -lcudart -lpthread -ldl -Xlinker -rpath=$(NCCL_HOME)/lib

pro6000-ar: $(BUILD)/uccl_lite_pro6000_ar

pro6000-ar-reference: $(BUILD)/uccl_lite_pro6000_ar_nccl

$(BUILD)/uccl_lite_pro6000_ar: benchmarks/collectives/pcie_hierarchical_allreduce.cu benchmarks/collectives/pcie_hierarchical_allreduce.cuh include/uccl_lite/allreduce_validation.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 -Iinclude $(MSCCLPP_INC) $< -o $@ $(MSCCLPP_LIB) -lcudart -lpthread

$(BUILD)/uccl_lite_pro6000_ar_nccl: benchmarks/collectives/pcie_hierarchical_allreduce.cu include/uccl_lite/allreduce_validation.cuh benchmarks/collectives/nccl_abi_report.hpp | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 -DUCCL_LITE_NCCL_REFERENCE -Iinclude -Ibenchmarks $(MSCCLPP_INC) -I$(NCCL_HOME)/include $< -o $@ $(MSCCLPP_LIB) -L$(NCCL_HOME)/lib -l:libnccl.so.2 -lcudart -lpthread -ldl -Xlinker -rpath=$(NCCL_HOME)/lib

# Direct prepared-core benchmark reuses the NCCL reference harness timing/checking code.
.PHONY: pro6000-core-reference pro6000-core-check
pro6000-core-reference: $(BUILD)/uccl_lite_pro6000_ar_core $(BUILD)/uccl_lite_pro6000_ag_rs_core
pro6000-core-check: $(BUILD)/uccl_lite_pro6000_ar_core4 $(BUILD)/uccl_lite_pro6000_ag_rs_core4
$(BUILD)/uccl_lite_pro6000_ar_core $(BUILD)/uccl_lite_pro6000_ar_core4: private CORE_REFERENCE_SOURCE = benchmarks/collectives/pcie_hierarchical_allreduce.cu
$(BUILD)/uccl_lite_pro6000_ar_core $(BUILD)/uccl_lite_pro6000_ar_core4: benchmarks/collectives/pcie_hierarchical_allreduce.cu
$(BUILD)/uccl_lite_pro6000_ag_rs_core $(BUILD)/uccl_lite_pro6000_ag_rs_core4: private CORE_REFERENCE_SOURCE = benchmarks/collectives/pcie_ring_ag_rs.cu
$(BUILD)/uccl_lite_pro6000_ag_rs_core $(BUILD)/uccl_lite_pro6000_ag_rs_core4: benchmarks/collectives/pcie_ring_ag_rs.cu
$(BUILD)/uccl_lite_pro6000_ar_core $(BUILD)/uccl_lite_pro6000_ar_core4 $(BUILD)/uccl_lite_pro6000_ag_rs_core $(BUILD)/uccl_lite_pro6000_ag_rs_core4: benchmarks/collectives/prepared_runtime_bench.hpp include/uccl_lite/allreduce_validation.cuh $(BUILD)/runtime/libuccl_lite_prepared.so $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) $(if $(filter %core4,$@),-DUCCL_LITE_RANKS=4,) -std=c++20 -DUCCL_LITE_NCCL_REFERENCE -DUCCL_LITE_PREPARED_REFERENCE -Iinclude -Ibenchmarks -Iintegration/nccl_lite/prepared $(MSCCLPP_INC) -I$(NCCL_HOME)/include $(CORE_REFERENCE_SOURCE) $(BUILD)/integration/native_fallback.o -o $@ -L$(BUILD)/runtime -luccl_lite_prepared -Xlinker=-rpath=$(abspath $(BUILD)/runtime) $(MSCCLPP_LIB) -L$(NCCL_HOME)/lib -l:libnccl.so.2 -lcudart -lpthread -ldl -Xlinker -rpath=$(NCCL_HOME)/lib

calibrate-network: $(BUILD)/uccl_lite_calibrate_network

network-profile-report: $(BUILD)/uccl_lite_network_profile_report

$(BUILD)/uccl_lite_network_profile_report: benchmarks/probes/network_profile_report.cc $(PLANNER_STATIC)
	$(CXX) -O2 -std=c++17 -Iinclude $< $(PLANNER_STATIC) -o $@

$(BUILD)/uccl_lite_calibrate_network: benchmarks/probes/calibrate_network.cu $(TOPOLOGY_STATIC) $(PLANNER_STATIC)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(IB_INC) $(MPI_INC) $< $(TOPOLOGY_STATIC) $(PLANNER_STATIC) $(MPI_LIB) $(IB_LIB) -ldl -o $@

router-worker-calibrate: $(BUILD)/uccl_lite_router_worker_calibrate

$(BUILD)/uccl_lite_router_worker_calibrate: benchmarks/cpu_router/worker_plans.cu benchmarks/joint/joint_bench.cu $(JOINT_OBJECTS) $(ROUTER_STATIC)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(ROUTER_INC) -I$(NCCL_HOME)/include $< $(JOINT_OBJECTS) $(ROUTER_STATIC) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl -o $@

# Included from lite/Makefile; paths are relative to lite/.

.PHONY: all single-node peer-collectives peer-ag-rs-packet eight-gpu-alltoall duplex-allgather-8l4 host-memory-bw-triad fusion probes multinode headers $(ALL_NAMES)

.PHONY: compact-collectives

.PHONY: benchmark-figures nccl-dropin-figures nccl-local8-figures

.PHONY: peer-hybrid-allreduce

.PHONY: resident-collectives

# Joint peer/router experiment: reference excludes every mutable solution object.
.PHONY: joint-bench joint-nccl-reference

# Matched FP32 in-place C++ AllReduce; the UCCL target does not link NCCL.
.PHONY: pro6000-ag-rs pro6000-ag-rs-reference

.PHONY: pro6000-ar pro6000-ar-reference

# Collective preparation/qualification shared by local multiprocess callers.
.PHONY: calibrate-network network-profile-report

.PHONY: router-worker-calibrate

# Algorithm-named entry points; hardware-named targets remain compatibility aliases.
.PHONY: pcie-allreduce-bench pcie-ag-rs-bench
pcie-allreduce-bench: pro6000-ar pro6000-ar-reference
pcie-ag-rs-bench: pro6000-ag-rs pro6000-ag-rs-reference

# Documented host-reduction experiment, with two GPUs per MPI rank.
.PHONY: multinode_host_reduce
multinode_host_reduce: $(BUILD)/uccl_lite_multinode_host_reduce
$(BUILD)/uccl_lite_multinode_host_reduce: benchmarks/collectives/multinode_host_reduce.cu include/uccl_lite/multinode_host_common.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread
