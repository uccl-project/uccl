# Included from lite/Makefile; paths are relative to lite/.

# Shared ABI frontend; providers describe runtime capabilities instead of
# compiling different dtype/topology constants into the NCCL entry points.
$(BUILD)/nccl_runtime/frontend.o: integration/nccl_lite/strict/mscclpp_strict.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@

nccl-runtime: $(BUILD)/nccl_runtime/strict/libnccl.so.2

RUNTIME_BACKEND_OBJECTS = $(BUILD)/runtime/backend_registry_all.o $(BUILD)/runtime/peer_packet_backend.o $(BUILD)/runtime/host_packet_backend.o $(BUILD)/runtime/network_backend.o $(BUILD)/runtime/network_probe.o $(BUILD)/runtime/rank_permutation.o $(BUILD)/planner/network_plan.o $(BUILD)/collectives/peer_packet.o $(BUILD)/multinode/network_hierarchy.o $(BUILD)/collectives/host_packet_control.o $(BUILD)/collectives/host_packet_device.o

RUNTIME_BACKEND_OBJECTS += $(BUILD)/planner/network_profile.o $(BUILD)/planner/measured_network_plan.o

RUNTIME_BACKEND_OBJECTS += $(BUILD)/runtime/peer_staged_backend.o $(BUILD)/collectives/peer_staged.o

RUNTIME_BACKEND_OBJECTS += $(BUILD)/runtime/prepared_local_backend.o $(BUILD)/runtime/prepared_local.o $(BUILD)/planner/planner.o $(BUILD)/planner/peer_plan.o $(BUILD)/planner/local_plan.o $(BUILD)/planner/hardware_profile.o $(BUILD)/topology/calibration.o

RUNTIME_BACKEND_OBJECTS += $(BUILD)/planner/overlap_model.o $(BUILD)/planner/direct_plan.o

RUNTIME_BACKEND_OBJECTS += $(BUILD)/runtime/prepared_distributed_backend.o $(BUILD)/runtime/prepared_network.o $(BUILD)/runtime/network_selection.o $(BUILD)/runtime/direct_exchange_backend.o $(BUILD)/collectives/direct_exchange.o $(BUILD)/planner/network_cache.o

native-nccl-fallback: $(BUILD)/integration/libuccl_lite_native_fallback.so

nccl-prepared-abi: $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so

$(BUILD)/integration/auto_%.o: integration/nccl_lite/prepared/auto_%.cc integration/nccl_lite/prepared/auto_init.hpp integration/nccl_lite/prepared/auto_manifest.hpp integration/nccl_lite/prepared/prepared_abi.h integration/nccl_lite/prepared/prepared_api.h
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -pthread -MMD -MP -Iintegration/nccl_lite/prepared -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@

$(BUILD)/integration/prepared_abi.o: integration/nccl_lite/prepared/prepared_abi.cu integration/nccl_lite/prepared/prepared_abi.h integration/nccl_lite/prepared/auto_init.hpp src/runtime/qualification.cuh
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -Isrc/runtime -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -c $< -o $@

$(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so: $(BUILD)/integration/prepared_abi.o $(BUILD)/integration/auto_init.o $(BUILD)/integration/auto_manifest.o $(BUILD)/integration/native_fallback.o $(BUILD)/runtime/libuccl_lite_prepared.so $(BUILD)/integration/libuccl_lite_nccl_prepared.so integration/nccl_lite/prepared/prepared_abi.map
	$(CXX) -shared -pthread $(BUILD)/integration/prepared_abi.o $(BUILD)/integration/auto_init.o $(BUILD)/integration/auto_manifest.o $(BUILD)/integration/native_fallback.o -Wl,-z,defs -Wl,--version-script=integration/nccl_lite/prepared/prepared_abi.map -L$(BUILD)/runtime -luccl_lite_prepared -L$(BUILD)/integration -Wl,--no-as-needed -luccl_lite_nccl_prepared -L$(NCCL_HOME)/lib -lnccl -Wl,--as-needed -Wl,-rpath,'$$ORIGIN:$$ORIGIN/../runtime' -Wl,-rpath,$(NCCL_HOME)/lib -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Wl,-rpath,$(MSCCLPP_IB_BUILD)/lib -L$(CUDA_HOME)/lib64 -lcudart -lcuda -Wl,-rpath,$(CUDA_HOME)/lib64 -ldl -o $@

nccl-prepared-api: $(BUILD)/integration/libuccl_lite_nccl_prepared.so

$(BUILD)/integration/prepared_api.o: integration/nccl_lite/prepared/prepared_api.cc integration/nccl_lite/prepared/prepared_api.h
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@

$(BUILD)/integration/libuccl_lite_nccl_prepared.so: $(BUILD)/integration/prepared_api.o $(BUILD)/integration/native_fallback.o $(BUILD)/runtime/libuccl_lite_prepared.so integration/nccl_lite/prepared/prepared_api.map
	$(CXX) -shared -pthread $(BUILD)/integration/prepared_api.o $(BUILD)/integration/native_fallback.o -Wl,-z,defs -Wl,--version-script=integration/nccl_lite/prepared/prepared_api.map -L$(BUILD)/runtime -luccl_lite_prepared -Wl,-rpath,'$$ORIGIN/../runtime' -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 -ldl -o $@

$(BUILD)/integration/native_fallback.o: integration/nccl_lite/prepared/native_fallback.cc integration/nccl_lite/prepared/native_fallback.hpp
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -MMD -MP -Iinclude -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@

$(BUILD)/integration/libuccl_lite_native_fallback.so: $(BUILD)/integration/native_fallback.o
	$(CXX) -shared $< -Wl,-z,defs -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 -ldl -o $@

$(BUILD)/nccl_runtime/libuccl_lite_nccl_runtime.so: $(BUILD)/nccl_runtime/frontend.o $(RUNTIME_BACKEND_OBJECTS) $(ROUTER_STATIC) integration/nccl_lite/strict/mscclpp_exports.version
	$(CXX) -shared -pthread $(BUILD)/nccl_runtime/frontend.o $(RUNTIME_BACKEND_OBJECTS) $(ROUTER_STATIC) -Wl,--version-script=integration/nccl_lite/strict/mscclpp_exports.version -Wl,-soname,libnccl.so.2 -Wl,-z,defs -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Wl,-rpath,$(MSCCLPP_IB_BUILD)/lib -L$(CUDA_HOME)/lib64 -lcudart -lcuda -ldl -Wl,-rpath,$(CUDA_HOME)/lib64 -o $@

$(BUILD)/nccl_runtime/strict/libnccl.so.2: $(BUILD)/nccl_runtime/libuccl_lite_nccl_runtime.so
	mkdir -p $(@D)
	ln -sfn ../libuccl_lite_nccl_runtime.so $@

.PHONY: nccl-runtime

.PHONY: native-nccl-fallback

.PHONY: nccl-prepared-api

.PHONY: nccl-prepared-abi
