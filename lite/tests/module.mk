# Included from lite/Makefile; paths are relative to lite/.

peer-ring-check: $(BUILD)/uccl_lite_peer_ring_check

$(BUILD)/uccl_lite_peer_ring_check: tests/collectives/peer_ring_check.cu benchmarks/collectives/peer_ag_rs.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MSCCLPP_INC) -I$(NCCL_HOME)/include $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

peer-hybrid-check: $(BUILD)/uccl_lite_peer_hybrid_check

$(BUILD)/uccl_lite_peer_hybrid_check: tests/collectives/peer_hybrid_check.cu benchmarks/collectives/peer_ag_rs.cu $(BUILD)/cpu_router/libuccl_lite_cpu_router.a | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_PACKET_ROUTER $(MSCCLPP_INC) $(ROUTER_INC) -I$(NCCL_HOME)/include $< $(ROUTER_STATIC) -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl

peer-small-medium-check: $(BUILD)/uccl_lite_peer_small_medium_check

$(BUILD)/uccl_lite_peer_small_medium_check: tests/collectives/peer_small_medium_check.cu benchmarks/collectives/peer_ag_rs.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MSCCLPP_INC) -I$(NCCL_HOME)/include $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

resident-check: $(BUILD)/uccl_lite_resident_check

$(BUILD)/uccl_lite_resident_check: tests/collectives/resident_check.cu benchmarks/collectives/resident_collectives.cu benchmarks/collectives/peer_ag_rs.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MSCCLPP_INC) -I$(NCCL_HOME)/include $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

joint-peer-check: $(BUILD)/uccl_lite_joint_peer_check

$(BUILD)/uccl_lite_joint_peer_check: tests/collectives/joint_peer_check.cu tests/planner/peer_fixture.hpp benchmarks/joint/joint_bench.cu $(JOINT_OBJECTS) $(ROUTER_STATIC) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(ROUTER_INC) -I$(NCCL_HOME)/include $< $(JOINT_OBJECTS) $(ROUTER_STATIC) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl -o $@

pro6000-ag-rs-evidence-check:
	$(PYTHON) -B -m unittest discover -s tests -p test_pro6000_ag_rs_evidence.py -v

pro6000-ar-evidence-check:
	$(PYTHON) -B -m unittest discover -s tests -p test_pro6000_allreduce_evidence.py -v

joint-policy-check: $(BUILD)/uccl_lite_joint_policy_check

$(BUILD)/uccl_lite_joint_policy_check: tests/collectives/joint_policy_check.cc $(JOINT_OBJECTS) $(ROUTER_STATIC)
	$(CXX) -O2 -std=c++17 $(ROUTER_INC) $< $(JOINT_OBJECTS) $(ROUTER_LIB) -o $@

peer-qualification-check: $(BUILD)/uccl_lite_peer_qualification_check

$(BUILD)/uccl_lite_peer_qualification_check: tests/collectives/peer_qualification_check.cu $(BUILD)/runtime/peer_calibration.o $(TOPOLOGY_STATIC) $(PLANNER_STATIC)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $< $(BUILD)/runtime/peer_calibration.o $(TOPOLOGY_STATIC) $(PLANNER_STATIC) -ldl -o $@

peer-graph-check: $(BUILD)/uccl_lite_peer_graph_check

peer-tree-check: $(BUILD)/uccl_lite_peer_tree_check

$(BUILD)/uccl_lite_peer_tree_check: tests/collectives/peer_tree_check.cu $(BUILD)/collectives/peer_staged.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) $< $(BUILD)/collectives/peer_staged.o $(MPI_LIB) $(IB_LIB) -o $@

$(BUILD)/uccl_lite_peer_graph_check: tests/collectives/peer_graph_check.cu $(BUILD)/collectives/peer_staged.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) $< $(BUILD)/collectives/peer_staged.o $(MPI_LIB) $(IB_LIB) -o $@

nccl-auto-init-check: $(BUILD)/uccl_lite_auto_manifest_check $(BUILD)/uccl_lite_auto_init_check nccl-prepared-abi-check
	$(BUILD)/uccl_lite_auto_manifest_check

$(BUILD)/uccl_lite_auto_manifest_check: tests/nccl_mscclpp/auto_manifest.cc $(BUILD)/integration/auto_manifest.o
	$(CXX) -O2 -std=c++17 -Iintegration/nccl_lite/prepared -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include $^ -o $@

$(BUILD)/uccl_lite_auto_init_check: tests/nccl_mscclpp/auto_init.cu $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared_abi -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(abspath $(BUILD)/integration) -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -o $@

nccl-prepared-abi-check: $(BUILD)/uccl_lite_prepared_abi_check $(BUILD)/integration/libuccl_lite_delayed_native_test.so $(BUILD)/integration/prepared_abi_c_check.o

nccl-prepared-abi-check: $(BUILD)/uccl_lite_prepared_abi_bf16_check

$(BUILD)/uccl_lite_prepared_abi_bf16_check: tests/nccl_mscclpp/prepared_abi_bf16.cu $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared_abi -luccl_lite_nccl_prepared -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(abspath $(BUILD)/integration) -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -o $@

$(BUILD)/integration/prepared_abi_c_check.o: tests/nccl_mscclpp/prepared_abi_c.c integration/nccl_lite/prepared/prepared_abi.h integration/nccl_lite/prepared/prepared_api.h
	mkdir -p $(@D)
	$(CC) -std=c11 -Wall -Wextra -Werror -Iintegration/nccl_lite/prepared -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@

native-group-reference: $(BUILD)/uccl_lite_native_group_reference

$(BUILD)/uccl_lite_native_group_reference: tests/nccl_mscclpp/native_group_reference.cu
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -I$(NCCL_HOME)/include $(MPI_INC) $< $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -o $@

$(BUILD)/integration/libuccl_lite_delayed_native_test.so: tests/nccl_mscclpp/delayed_native.cc
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -shared -pthread -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include $< -Wl,--no-as-needed -L$(NCCL_HOME)/lib -lnccl -Wl,-rpath,$(NCCL_HOME)/lib -ldl -o $@

$(BUILD)/uccl_lite_prepared_abi_check: tests/nccl_mscclpp/prepared_abi.cu $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared_abi -luccl_lite_nccl_prepared -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(abspath $(BUILD)/integration) -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -o $@

nccl-prepared-api-check: $(BUILD)/uccl_lite_nccl_prepared_api_check $(BUILD)/integration/prepared_api_c_check.o

$(BUILD)/integration/prepared_api_c_check.o: tests/nccl_mscclpp/prepared_api_c.c integration/nccl_lite/prepared/prepared_api.h
	mkdir -p $(@D)
	$(CC) -std=c11 -Wall -Wextra -Werror -Iintegration/nccl_lite/prepared -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@

$(BUILD)/uccl_lite_nccl_prepared_api_check: tests/nccl_mscclpp/prepared_api.cu tests/collectives/scalar_oracle.cuh $(BUILD)/integration/libuccl_lite_nccl_prepared.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared -Xlinker=-rpath=$(abspath $(BUILD)/integration) $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -o $@

native-fallback-check: $(BUILD)/uccl_lite_native_fallback_check

prepared-scalar-check: $(BUILD)/uccl_lite_prepared_scalar_check $(BUILD)/nccl_runtime/scalar_rank_abi_check

peer-packet-mapping-check: $(BUILD)/uccl_lite_peer_packet_mapping_check

$(BUILD)/uccl_lite_peer_packet_mapping_check: tests/collectives/peer_packet_mapping_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_local.a
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_local.a $(MPI_LIB) $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

$(BUILD)/uccl_lite_prepared_scalar_check: tests/collectives/prepared_scalar_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

$(BUILD)/nccl_runtime/scalar_rank_abi_check: tests/nccl_mscclpp/scalar_rank_abi.cu tests/collectives/scalar_oracle.cuh
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -o $@

$(BUILD)/uccl_lite_native_fallback_check: tests/collectives/native_fallback_check.cu tests/collectives/prepared_local_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

prepared-network-check: $(BUILD)/uccl_lite_prepared_network_check

automatic-network-check: $(BUILD)/uccl_lite_automatic_network_check

network-cache-runtime-check: $(BUILD)/uccl_lite_network_cache_runtime_check

$(BUILD)/uccl_lite_network_cache_runtime_check: tests/collectives/network_cache_runtime_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

$(BUILD)/uccl_lite_automatic_network_check: tests/collectives/automatic_network_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

$(BUILD)/uccl_lite_prepared_network_check: tests/collectives/prepared_network_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

prepared-runtime-check: $(BUILD)/uccl_lite_prepared_runtime_check

prepared-runtime-check: $(BUILD)/uccl_lite_prepared_runtime_shared_check

$(BUILD)/uccl_lite_prepared_runtime_shared_check: tests/collectives/prepared_runtime_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared.so $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/integration/native_fallback.o -L$(BUILD)/runtime -luccl_lite_prepared -Xlinker=-rpath=$(abspath $(BUILD)/runtime) $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl -o $@

$(BUILD)/uccl_lite_prepared_runtime_check: tests/collectives/prepared_runtime_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

prepared-graph-check: $(BUILD)/uccl_lite_prepared_graph_check

$(BUILD)/uccl_lite_prepared_graph_check: tests/collectives/prepared_graph_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

prepared-local-check: $(BUILD)/uccl_lite_prepared_local_check $(BUILD)/uccl_lite_local_plan_check

$(BUILD)/uccl_lite_prepared_local_check: tests/collectives/prepared_local_check.cu $(BUILD)/runtime/libuccl_lite_prepared_local.a
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_local.a $(MPI_LIB) -lcuda -Xcompiler=-pthread -ldl -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Xlinker=-rpath=$(MSCCLPP_IB_BUILD)/lib -o $@

runtime-registry-check: $(BUILD)/uccl_lite_backend_spec_check

$(BUILD)/uccl_lite_backend_spec_check: tests/nccl_mscclpp/backend_spec_check.cc src/runtime/backend_registry.cc include/uccl_lite/runtime/collective_backend.hpp
	$(CXX) -O2 -std=c++17 -Iinclude -I$(CUDA_HOME)/include tests/nccl_mscclpp/backend_spec_check.cc src/runtime/backend_registry.cc -o $@

rank-permutation-check: $(BUILD)/uccl_lite_rank_permutation_check

$(BUILD)/uccl_lite_rank_permutation_check: tests/collectives/rank_permutation_check.cu $(BUILD)/runtime/rank_permutation.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Isrc/runtime $^ -o $@

peer-runtime-check: $(BUILD)/uccl_lite_peer_runtime_check $(BUILD)/uccl_lite_peer_runtime_static_check

$(BUILD)/uccl_lite_peer_runtime_check: tests/collectives/peer_runtime_check.cu $(BUILD)/runtime/libuccl_lite_peer.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $< -L$(BUILD)/runtime -luccl_lite_peer -Xlinker=-rpath=$(abspath $(BUILD)/runtime) -o $@

$(BUILD)/uccl_lite_peer_runtime_static_check: tests/collectives/peer_runtime_check.cu $(BUILD)/runtime/libuccl_lite_peer.a
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $< $(BUILD)/runtime/libuccl_lite_peer.a -Xcompiler=-pthread -ldl -o $@

$(BUILD)/nccl_runtime/host_rank_abi_check: tests/nccl_mscclpp/host_rank_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib

$(BUILD)/nccl_runtime/network_profile_fixture: tests/nccl_mscclpp/network_profile_fixture.cc $(PLANNER_STATIC)
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -Iinclude $< $(PLANNER_STATIC) -o $@

$(BUILD)/nccl_runtime/network_prepare_rejection: tests/nccl_mscclpp/network_prepare_rejection.cc
	mkdir -p $(@D)
	$(MPICXX) -O2 -std=c++17 -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include $< -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 -L$(NCCL_HOME)/lib -lnccl -Wl,-rpath,$(NCCL_HOME)/lib -o $@

$(BUILD)/uccl_lite_network_prepare_check: tests/collectives/network_prepare_check.cu $(BUILD)/runtime/network_backend.o $(BUILD)/runtime/network_probe.o $(BUILD)/runtime/rank_permutation.o $(BUILD)/multinode/network_hierarchy.o $(PLANNER_STATIC) $(TOPOLOGY_STATIC)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) $< $(BUILD)/runtime/network_backend.o $(BUILD)/runtime/network_probe.o $(BUILD)/runtime/rank_permutation.o $(BUILD)/multinode/network_hierarchy.o $(PLANNER_STATIC) $(TOPOLOGY_STATIC) $(MPI_LIB) $(IB_LIB) -lcuda -ldl -Xcompiler=-pthread -o $@

network-candidates-check: $(BUILD)/uccl_lite_network_selection_check $(BUILD)/uccl_lite_network_candidates_check
	$(BUILD)/uccl_lite_network_selection_check

$(BUILD)/uccl_lite_network_selection_check: tests/planner/network_selection_check.cc $(BUILD)/runtime/network_selection.o
	$(CXX) -O2 -std=c++17 -Iinclude -I$(CUDA_HOME)/include $^ -o $@

$(BUILD)/uccl_lite_network_candidates_check: tests/collectives/network_candidates_check.cu $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(IB_INC) $(MPI_INC) -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $< $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o $(IB_LIB) $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -ldl -lcuda -Xcompiler=-pthread -o $@

network-candidates-check: $(BUILD)/uccl_lite_network_pool_demotion_check

$(BUILD)/uccl_lite_network_pool_demotion_check: tests/collectives/network_pool_demotion_check.cu $(BUILD)/runtime/libuccl_lite_prepared.so $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/integration/native_fallback.o -L$(BUILD)/runtime -luccl_lite_prepared -Xlinker=-rpath=$(abspath $(BUILD)/runtime) $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -ldl -Xcompiler=-pthread -o $@

strict-distributed-check: $(BUILD)/nccl_runtime/distributed_rank_abi_check

$(BUILD)/nccl_runtime/distributed_rank_abi_check: tests/nccl_mscclpp/distributed_rank_abi.cu $(BUILD)/nccl_runtime/strict/libnccl.so.2
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -I$(NCCL_HOME)/include $(MPI_INC) $< $(MPI_LIB) $(BUILD)/nccl_runtime/libuccl_lite_nccl_runtime.so -Xlinker=-rpath=$(abspath $(BUILD)/nccl_runtime/strict) -o $@

direct-cache-check: $(BUILD)/uccl_lite_direct_cache_runtime_check $(BUILD)/uccl_lite_network_cache_check
	$(BUILD)/uccl_lite_network_cache_check

$(BUILD)/uccl_lite_direct_cache_runtime_check: tests/collectives/direct_cache_runtime_check.cu $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(IB_INC) $(MPI_INC) -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $< $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o $(IB_LIB) $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -ldl -lcuda -Xcompiler=-pthread -o $@

direct-calibration-check: $(BUILD)/uccl_lite_direct_calibration_check

$(BUILD)/uccl_lite_direct_calibration_check: tests/collectives/direct_calibration_check.cu src/runtime/qualification.cuh $(BUILD)/collectives/libuccl_lite_direct_exchange.a $(PLANNER_STATIC) $(TOPOLOGY_STATIC)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(IB_INC) $(MPI_INC) -Isrc/runtime $< $(BUILD)/collectives/libuccl_lite_direct_exchange.a $(PLANNER_STATIC) $(TOPOLOGY_STATIC) $(IB_LIB) $(MPI_LIB) -ldl -Xcompiler=-pthread -o $@

.PHONY: peer-ring-check

.PHONY: peer-hybrid-check

.PHONY: peer-small-medium-check

.PHONY: resident-check

.PHONY: joint-peer-check

# Matched FP32 in-place C++ AllReduce; the UCCL target does not link NCCL.
.PHONY: pro6000-ag-rs-evidence-check

.PHONY: pro6000-ar-evidence-check

.PHONY: joint-policy-check

.PHONY: peer-qualification-check

.PHONY: peer-graph-check

.PHONY: peer-tree-check

.PHONY: nccl-prepared-api-check

.PHONY: nccl-auto-init-check

.PHONY: nccl-prepared-abi-check

.PHONY: native-group-reference

.PHONY: native-fallback-check

.PHONY: prepared-scalar-check

.PHONY: peer-packet-mapping-check

.PHONY: prepared-network-check

.PHONY: automatic-network-check

.PHONY: network-cache-runtime-check

.PHONY: prepared-runtime-check

.PHONY: prepared-graph-check

.PHONY: prepared-local-check

.PHONY: runtime-registry-check

.PHONY: rank-permutation-check

.PHONY: peer-runtime-check

.PHONY: network-candidates-check

.PHONY: strict-distributed-check

.PHONY: direct-cache-check

.PHONY: direct-calibration-check

.PHONY: local-agreement-check
local-agreement-check: $(BUILD)/uccl_lite_local_agreement_check
	$(BUILD)/uccl_lite_local_agreement_check
$(BUILD)/uccl_lite_local_agreement_check: tests/nccl_mscclpp/local_agreement.cc include/uccl_lite/bootstrap/local_agreement.hpp | $(BUILD)
	$(CXX) -O2 -std=c++17 -pthread -Iinclude $< -o $@

.PHONY: stream-lifetime-check
stream-lifetime-check: $(BUILD)/uccl_lite_stream_lifetime_check
$(BUILD)/uccl_lite_stream_lifetime_check: tests/collectives/stream_lifetime_check.cu $(BUILD)/runtime/libuccl_lite_prepared.so $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/integration/native_fallback.o -L$(BUILD)/runtime -luccl_lite_prepared -Xlinker=-rpath=$(abspath $(BUILD)/runtime) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lpthread -ldl -o $@
