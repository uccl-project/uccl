# Included from lite/Makefile; paths are relative to lite/.

CPU_CHECK_BINS := \
	$(BUILD)/uccl_lite_planner_check \
	$(BUILD)/uccl_lite_peer_plan_check \
	$(BUILD)/uccl_lite_hardware_profile_check \
	$(BUILD)/uccl_lite_network_plan_check \
	$(BUILD)/uccl_lite_peer_profile_check \
	$(BUILD)/uccl_lite_local_plan_check \
	$(BUILD)/uccl_lite_network_profile_check \
	$(BUILD)/uccl_lite_measured_network_plan_check \
	$(BUILD)/uccl_lite_network_group_check \
	$(BUILD)/uccl_lite_overlap_model_check \
	$(BUILD)/uccl_lite_network_cache_check \
	$(BUILD)/uccl_lite_peer_tree_plan_check \
	$(BUILD)/uccl_lite_direct_plan_check \
	$(BUILD)/uccl_lite_peer_gather_plan_check \
	$(BUILD)/uccl_lite_network_selection_check \
	$(BUILD)/uccl_lite_topology_check \
	$(BUILD)/uccl_lite_local_agreement_check \
	$(BUILD)/uccl_lite_auto_manifest_check

.PHONY: cpu-checks gpu-checks peer-graph-check peer-tree-check \
  prepared-local-check prepared-scalar-check prepared-graph-check \
  prepared-runtime-check prepared-network-check native-fallback-check \
  stream-lifetime-check nccl-prepared-api-check nccl-prepared-abi-check \
  nccl-auto-init-check local-agreement-check

cpu-checks: $(CPU_CHECK_BINS)
	@for bin in $(CPU_CHECK_BINS); do echo "[RUN] $$bin"; $$bin || exit 1; done

gpu-checks: calibration-check direct-exchange-check peer-graph-check \
  peer-tree-check prepared-local-check prepared-scalar-check \
  prepared-graph-check prepared-runtime-check prepared-network-check \
  native-fallback-check stream-lifetime-check nccl-prepared-api-check \
  nccl-prepared-abi-check nccl-auto-init-check \
  $(BUILD)/uccl_lite_network_profile_fixture \
  $(BUILD)/uccl_lite_network_prepare_rejection

$(BUILD)/uccl_lite_network_selection_check: tests/planner/network_selection_check.cc $(BUILD)/runtime/network_selection.o
	$(CXX) -O2 -std=c++17 -Iinclude -I$(CUDA_HOME)/include $^ -o $@

local-agreement-check: $(BUILD)/uccl_lite_local_agreement_check
	$(BUILD)/uccl_lite_local_agreement_check
$(BUILD)/uccl_lite_local_agreement_check: tests/nccl_mscclpp/local_agreement.cc include/uccl_lite/bootstrap/local_agreement.hpp | $(BUILD)
	$(CXX) -O2 -std=c++17 -pthread -Iinclude $< -o $@

$(BUILD)/uccl_lite_auto_manifest_check: tests/nccl_mscclpp/auto_manifest.cc $(BUILD)/integration/auto_manifest.o
	$(CXX) -O2 -std=c++17 -Iintegration/nccl_lite/prepared -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include $^ -o $@

peer-graph-check: $(BUILD)/uccl_lite_peer_graph_check
$(BUILD)/uccl_lite_peer_graph_check: tests/collectives/peer_graph_check.cu $(BUILD)/collectives/peer_staged.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) $< $(BUILD)/collectives/peer_staged.o $(MPI_LIB) $(IB_LIB) -o $@

peer-tree-check: $(BUILD)/uccl_lite_peer_tree_check
$(BUILD)/uccl_lite_peer_tree_check: tests/collectives/peer_tree_check.cu $(BUILD)/collectives/peer_staged.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) $< $(BUILD)/collectives/peer_staged.o $(MPI_LIB) $(IB_LIB) -o $@

prepared-local-check: $(BUILD)/uccl_lite_prepared_local_check $(BUILD)/uccl_lite_local_plan_check
$(BUILD)/uccl_lite_prepared_local_check: tests/collectives/prepared_local_check.cu tests/collectives/prepared_local_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_local.a
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_local.a $(MPI_LIB) -lcuda -Xcompiler=-pthread -ldl $(IB_LIB) -o $@

native-fallback-check: $(BUILD)/uccl_lite_native_fallback_check
$(BUILD)/uccl_lite_native_fallback_check: tests/collectives/native_fallback_check.cu tests/collectives/prepared_local_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

prepared-scalar-check: $(BUILD)/uccl_lite_prepared_scalar_check
$(BUILD)/uccl_lite_prepared_scalar_check: tests/collectives/prepared_scalar_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

prepared-graph-check: $(BUILD)/uccl_lite_prepared_graph_check
$(BUILD)/uccl_lite_prepared_graph_check: tests/collectives/prepared_graph_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_local.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

prepared-network-check: $(BUILD)/uccl_lite_prepared_network_check
$(BUILD)/uccl_lite_prepared_network_check: tests/collectives/prepared_network_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@

prepared-runtime-check: $(BUILD)/uccl_lite_prepared_runtime_check $(BUILD)/uccl_lite_prepared_runtime_shared_check
$(BUILD)/uccl_lite_prepared_runtime_check: tests/collectives/prepared_runtime_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared.a $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/runtime/libuccl_lite_prepared.a $(BUILD)/integration/native_fallback.o $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(IB_LIB) -lcuda -Xcompiler=-pthread -ldl -o $@
$(BUILD)/uccl_lite_prepared_runtime_shared_check: tests/collectives/prepared_runtime_check.cu tests/collectives/scalar_oracle.cuh $(BUILD)/runtime/libuccl_lite_prepared.so $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/integration/native_fallback.o -L$(BUILD)/runtime -luccl_lite_prepared -Xlinker=-rpath=$(abspath $(BUILD)/runtime) $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread -ldl -o $@

stream-lifetime-check: $(BUILD)/uccl_lite_stream_lifetime_check
$(BUILD)/uccl_lite_stream_lifetime_check: tests/collectives/stream_lifetime_check.cu $(BUILD)/runtime/libuccl_lite_prepared.so $(BUILD)/integration/native_fallback.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< $(BUILD)/integration/native_fallback.o -L$(BUILD)/runtime -luccl_lite_prepared -Xlinker=-rpath=$(abspath $(BUILD)/runtime) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lpthread -ldl -o $@

nccl-prepared-api-check: $(BUILD)/uccl_lite_nccl_prepared_api_check $(BUILD)/integration/prepared_api_c_check.o
$(BUILD)/integration/prepared_api_c_check.o: tests/nccl_mscclpp/prepared_api_c.c integration/nccl_lite/prepared/prepared_api.h
	mkdir -p $(@D)
	$(CC) -std=c11 -Wall -Wextra -Werror -Iintegration/nccl_lite/prepared -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@
$(BUILD)/uccl_lite_nccl_prepared_api_check: tests/nccl_mscclpp/prepared_api.cu tests/collectives/scalar_oracle.cuh $(BUILD)/integration/libuccl_lite_nccl_prepared.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared -Xlinker=-rpath=$(abspath $(BUILD)/integration) $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib -o $@

nccl-prepared-abi-check: $(BUILD)/uccl_lite_prepared_abi_check $(BUILD)/uccl_lite_prepared_abi_bf16_check $(BUILD)/integration/libuccl_lite_delayed_native_test.so $(BUILD)/integration/prepared_abi_c_check.o
$(BUILD)/integration/prepared_abi_c_check.o: tests/nccl_mscclpp/prepared_abi_c.c integration/nccl_lite/prepared/prepared_abi.h integration/nccl_lite/prepared/prepared_api.h
	mkdir -p $(@D)
	$(CC) -std=c11 -Wall -Wextra -Werror -Iintegration/nccl_lite/prepared -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@
$(BUILD)/integration/libuccl_lite_delayed_native_test.so: tests/nccl_mscclpp/delayed_native.cc
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -shared -pthread -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include $< -Wl,--no-as-needed -L$(NCCL_HOME)/lib -lnccl -Wl,-rpath,$(NCCL_HOME)/lib -ldl -o $@
$(BUILD)/uccl_lite_prepared_abi_check: tests/nccl_mscclpp/prepared_abi.cu $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared_abi -luccl_lite_nccl_prepared -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(abspath $(BUILD)/integration) -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -o $@
$(BUILD)/uccl_lite_prepared_abi_bf16_check: tests/nccl_mscclpp/prepared_abi_bf16.cu $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared_abi -luccl_lite_nccl_prepared -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(abspath $(BUILD)/integration) -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -o $@

nccl-auto-init-check: $(BUILD)/uccl_lite_auto_manifest_check $(BUILD)/uccl_lite_auto_init_check nccl-prepared-abi-check
	$(BUILD)/uccl_lite_auto_manifest_check
$(BUILD)/uccl_lite_auto_init_check: tests/nccl_mscclpp/auto_init.cu $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared_abi -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(abspath $(BUILD)/integration) -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -o $@

$(BUILD)/uccl_lite_network_profile_fixture: tests/nccl_mscclpp/network_profile_fixture.cc $(PLANNER_STATIC) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Iinclude $< $(PLANNER_STATIC) -o $@

$(BUILD)/uccl_lite_network_prepare_rejection: tests/nccl_mscclpp/network_prepare_rejection.cc | $(BUILD)
	$(MPICXX) -O2 -std=c++17 -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include $< -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 -L$(NCCL_HOME)/lib -lnccl -Wl,-rpath,$(NCCL_HOME)/lib -o $@

.PHONY: peer-ll-consistency-check nccl-dropin-check
peer-ll-consistency-check: $(BUILD)/uccl_lite_peer_ll_consistency_check
$(BUILD)/uccl_lite_peer_ll_consistency_check: tests/collectives/peer_ll_consistency_check.cu $(BUILD)/collectives/peer_staged.o
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $(MPI_INC) $< $(BUILD)/collectives/peer_staged.o $(MPI_LIB) $(IB_LIB) -o $@

nccl-dropin-check: $(BUILD)/uccl_lite_dropin_check
$(BUILD)/uccl_lite_dropin_check: tests/nccl_mscclpp/dropin.cu $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared_abi -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(abspath $(BUILD)/integration) -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -o $@

gpu-checks: peer-ll-consistency-check nccl-dropin-check

.PHONY: nccl-dropin-graph-check
nccl-dropin-graph-check: $(BUILD)/uccl_lite_dropin_graph_check
$(BUILD)/uccl_lite_dropin_graph_check: tests/nccl_mscclpp/dropin_graph.cu $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/integration -luccl_lite_nccl_prepared_abi -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(abspath $(BUILD)/integration) -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -o $@

gpu-checks: nccl-dropin-graph-check
