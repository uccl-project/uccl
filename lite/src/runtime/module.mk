# Included from lite/Makefile; paths are relative to lite/.

.PHONY: prepared-local-runtime prepared-network-runtime prepared-runtime
prepared-local-runtime: $(BUILD)/runtime/libuccl_lite_prepared_local.a
prepared-network-runtime: $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/runtime/libuccl_lite_prepared_network.so
prepared-runtime: $(BUILD)/runtime/libuccl_lite_prepared.a $(BUILD)/runtime/libuccl_lite_prepared.so

$(BUILD)/runtime/%.o: src/runtime/%.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/runtime/network_backend.o $(BUILD)/runtime/network_probe.o $(BUILD)/runtime/network_selection.o: $(BUILD)/runtime/%.o: src/runtime/%.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -I$(CUDA_HOME)/include -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -c $< -o $@

$(BUILD)/runtime/prepared.o: src/runtime/prepared.cc
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -I$(CUDA_HOME)/include -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -c $< -o $@

$(BUILD)/runtime/prepared_local.o: src/runtime/prepared_local.cu src/runtime/qualification.cuh
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c $< -o $@

$(BUILD)/runtime/prepared_network.o: src/runtime/prepared_network.cu src/runtime/qualification.cuh src/runtime/network_preflight.hpp
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -c $< -o $@

$(BUILD)/runtime/rank_permutation.o: src/runtime/rank_permutation.cu src/runtime/rank_permutation.hpp
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c $< -o $@

PREPARED_LOCAL_OBJECTS = \
	$(BUILD)/runtime/prepared_local.o \
	$(BUILD)/runtime/peer_staged_backend.o \
	$(BUILD)/collectives/peer_staged.o \
	$(BUILD)/runtime/host_packet_backend.o \
	$(BUILD)/collectives/host_packet_control.o \
	$(BUILD)/collectives/host_packet_device.o \
	$(BUILD)/cpu_router/cpu_executor.o \
	$(PLANNER_OBJECTS) \
	$(TOPOLOGY_OBJECTS) \
	$(BUILD)/topology/calibration.o

PREPARED_NETWORK_OBJECTS = \
	$(BUILD)/runtime/network_selection.o \
	$(BUILD)/runtime/direct_exchange_backend.o \
	$(BUILD)/collectives/direct_exchange.o \
	$(BUILD)/runtime/prepared_network.o \
	$(BUILD)/runtime/network_backend.o \
	$(BUILD)/runtime/network_probe.o \
	$(BUILD)/runtime/rank_permutation.o \
	$(BUILD)/multinode/network_hierarchy.o \
	$(PLANNER_OBJECTS) \
	$(TOPOLOGY_OBJECTS)

PREPARED_OBJECTS = $(sort $(PREPARED_LOCAL_OBJECTS) $(PREPARED_NETWORK_OBJECTS) $(BUILD)/runtime/prepared.o)

$(BUILD)/runtime/libuccl_lite_prepared_local.a: $(PREPARED_LOCAL_OBJECTS) Makefile
	rm -f $@.tmp
	$(AR) rcs $@.tmp $(PREPARED_LOCAL_OBJECTS)
	mv $@.tmp $@

$(BUILD)/runtime/libuccl_lite_prepared_network.a: $(PREPARED_NETWORK_OBJECTS) Makefile
	rm -f $@.tmp
	$(AR) rcs $@.tmp $(PREPARED_NETWORK_OBJECTS)
	mv $@.tmp $@

$(BUILD)/runtime/libuccl_lite_prepared_network.so: $(PREPARED_NETWORK_OBJECTS) Makefile
	$(CXX) -shared -pthread $(PREPARED_NETWORK_OBJECTS) -Wl,-z,defs -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Wl,-rpath,$(MSCCLPP_IB_BUILD)/lib -L$(CUDA_HOME)/lib64 -lcudart -lcuda -ldl -Wl,-rpath,$(CUDA_HOME)/lib64 -o $@

$(BUILD)/runtime/libuccl_lite_prepared.a: $(PREPARED_OBJECTS) Makefile
	rm -f $@.tmp
	$(AR) rcs $@.tmp $(PREPARED_OBJECTS)
	mv $@.tmp $@

$(BUILD)/runtime/libuccl_lite_prepared.so: $(PREPARED_OBJECTS) Makefile
	$(CXX) -shared -pthread $(PREPARED_OBJECTS) -Wl,-z,defs -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Wl,-rpath,$(MSCCLPP_IB_BUILD)/lib -L$(CUDA_HOME)/lib64 -lcudart -lcuda -ldl -Wl,-rpath,$(CUDA_HOME)/lib64 -o $@

-include $(wildcard $(BUILD)/runtime/*.d)
