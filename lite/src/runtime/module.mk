# Included from lite/Makefile; paths are relative to lite/.

$(BUILD)/joint_collectives.o: src/collectives/joint_collectives.cu include/uccl_lite/joint_collectives.hpp | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(ROUTER_INC) -c $< -o $@

$(BUILD)/peer_collectives.o: src/collectives/peer_collectives.cu include/uccl_lite/collectives/peer_collectives.hpp include/uccl_lite/collectives/device_primitives.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c $< -o $@

$(BUILD)/runtime/peer_calibration.o: src/runtime/peer_calibration.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c $< -o $@

-include $(wildcard $(BUILD)/runtime/*.d)

$(BUILD)/runtime/%.o: src/runtime/%.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/runtime/peer_packet_backend.o: src/runtime/peer_packet_backend.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c src/runtime/peer_packet_backend.cu -o $@

$(BUILD)/runtime/backend_registry_peer.o: src/runtime/backend_registry.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -MMD -MP -DUCCL_LITE_REGISTER_PEER_PACKET -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/runtime/backend_registry_host.o: src/runtime/backend_registry.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -MMD -MP -DUCCL_LITE_REGISTER_HOST_PACKET -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/runtime/backend_registry_network.o: src/runtime/backend_registry.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -MMD -MP -DUCCL_LITE_REGISTER_NETWORK_HIERARCHY -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/runtime/backend_registry_all.o: src/runtime/backend_registry.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -MMD -MP -DUCCL_LITE_REGISTER_PEER_PACKET -DUCCL_LITE_REGISTER_HOST_PACKET -DUCCL_LITE_REGISTER_PEER_STAGED -DUCCL_LITE_REGISTER_PREPARED_LOCAL -DUCCL_LITE_REGISTER_NETWORK_HIERARCHY -DUCCL_LITE_REGISTER_PREPARED_DISTRIBUTED -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/collectives/peer_staged.o: src/collectives/peer_staged.cu src/collectives/peer_ll.cuh src/collectives/peer_ring_sm.cuh src/collectives/peer_ring_ce.cuh src/collectives/peer_direct_sm.cuh
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -MMD -MP -c $< -o $@

prepared-local-runtime: $(BUILD)/runtime/libuccl_lite_prepared_local.a

prepared-network-runtime: $(BUILD)/runtime/libuccl_lite_prepared_network.a $(BUILD)/runtime/libuccl_lite_prepared_network.so

PREPARED_NETWORK_OBJECTS = $(BUILD)/runtime/network_selection.o $(BUILD)/runtime/direct_exchange_backend.o $(BUILD)/collectives/direct_exchange.o $(BUILD)/runtime/prepared_network.o $(BUILD)/runtime/network_backend.o $(BUILD)/runtime/network_probe.o $(BUILD)/runtime/rank_permutation.o $(BUILD)/multinode/network_hierarchy.o $(PLANNER_OBJECTS) $(TOPOLOGY_OBJECTS)

$(BUILD)/runtime/prepared_network.o: src/runtime/prepared_network.cu src/runtime/qualification.cuh src/runtime/network_preflight.hpp
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -c $< -o $@

$(BUILD)/runtime/libuccl_lite_prepared_network.a: $(PREPARED_NETWORK_OBJECTS) Makefile
	@if test -e $@.tmp; then rm $@.tmp; fi
	$(AR) rcs $@.tmp $(PREPARED_NETWORK_OBJECTS)
	mv $@.tmp $@

$(BUILD)/runtime/libuccl_lite_prepared_network.so: $(PREPARED_NETWORK_OBJECTS) Makefile
	$(CXX) -shared -pthread $(PREPARED_NETWORK_OBJECTS) -Wl,-z,defs -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Wl,-rpath,$(MSCCLPP_IB_BUILD)/lib -L$(CUDA_HOME)/lib64 -lcudart -lcuda -ldl -Wl,-rpath,$(CUDA_HOME)/lib64 -o $@

PREPARED_LOCAL_OBJECTS = $(BUILD)/runtime/prepared_local.o $(BUILD)/runtime/peer_staged_backend.o $(BUILD)/collectives/peer_staged.o $(BUILD)/runtime/host_packet_backend.o $(BUILD)/collectives/host_packet_control.o $(BUILD)/collectives/host_packet_device.o $(BUILD)/cpu_router/cpu_executor.o $(PLANNER_OBJECTS) $(TOPOLOGY_OBJECTS) $(BUILD)/topology/calibration.o

PREPARED_LOCAL_OBJECTS += $(BUILD)/runtime/peer_packet_backend.o $(BUILD)/collectives/peer_packet.o

prepared-runtime: $(BUILD)/runtime/libuccl_lite_prepared.a $(BUILD)/runtime/libuccl_lite_prepared.so

PREPARED_OBJECTS = $(sort $(PREPARED_LOCAL_OBJECTS) $(PREPARED_NETWORK_OBJECTS) $(BUILD)/runtime/prepared.o)

$(BUILD)/runtime/prepared.o: src/runtime/prepared.cc
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -I$(CUDA_HOME)/include -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -c $< -o $@

$(BUILD)/runtime/libuccl_lite_prepared.a: $(PREPARED_OBJECTS) Makefile
	@if test -e $@.tmp; then rm $@.tmp; fi
	$(AR) rcs $@.tmp $(PREPARED_OBJECTS)
	mv $@.tmp $@

$(BUILD)/runtime/libuccl_lite_prepared.so: $(PREPARED_OBJECTS) Makefile
	$(CXX) -shared -pthread $(PREPARED_OBJECTS) -Wl,-z,defs -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Wl,-rpath,$(MSCCLPP_IB_BUILD)/lib -L$(CUDA_HOME)/lib64 -lcudart -lcuda -ldl -Wl,-rpath,$(CUDA_HOME)/lib64 -o $@

$(BUILD)/runtime/prepared_local.o: src/runtime/prepared_local.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c $< -o $@

$(BUILD)/runtime/libuccl_lite_prepared_local.a: $(PREPARED_LOCAL_OBJECTS) Makefile
	rm -f $@.tmp
	$(AR) rcs $@.tmp $(PREPARED_LOCAL_OBJECTS)
	mv $@.tmp $@

$(BUILD)/runtime/rank_permutation.o: src/runtime/rank_permutation.cu src/runtime/rank_permutation.hpp
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c $< -o $@

$(BUILD)/runtime/network_backend.o $(BUILD)/runtime/network_probe.o $(BUILD)/runtime/network_selection.o: $(BUILD)/runtime/%.o: src/runtime/%.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -I$(CUDA_HOME)/include -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -c $< -o $@

# Standalone peer/runtime package: no CPU-router, NCCL or MSCCL++ link dependency.
PEER_RUNTIME_OBJECTS = $(CORE_CALL_OBJECT) $(BUILD)/peer_collectives.o $(PLANNER_OBJECTS) $(TOPOLOGY_OBJECTS) $(BUILD)/runtime/peer_calibration.o $(BUILD)/topology/calibration.o

peer-runtime: $(BUILD)/runtime/libuccl_lite_peer.a $(BUILD)/runtime/libuccl_lite_peer.so

peer-runtime-flags:

$(BUILD)/runtime/peer.flags: peer-runtime-flags
	mkdir -p $(@D)
	@printf '%s\n' '$(NVCC) $(NVCC_FLAGS) $(CUDA_HOME) -fPIC' > $@.tmp
	@cmp -s $@.tmp $@ || mv $@.tmp $@
	@rm -f $@.tmp

$(BUILD)/peer_collectives.o $(BUILD)/runtime/peer_calibration.o $(BUILD)/topology/calibration.o: $(BUILD)/runtime/peer.flags

$(BUILD)/runtime/libuccl_lite_peer.a: $(PEER_RUNTIME_OBJECTS) Makefile
	rm -f $@.tmp
	$(AR) rcs $@.tmp $(PEER_RUNTIME_OBJECTS)
	mv $@.tmp $@

$(BUILD)/runtime/libuccl_lite_peer.so: $(PEER_RUNTIME_OBJECTS) Makefile
	$(CXX) -shared -pthread $(PEER_RUNTIME_OBJECTS) -Wl,-z,defs -L$(CUDA_HOME)/lib64 -lcudart -ldl -Wl,-rpath,$(CUDA_HOME)/lib64 -o $@

$(BUILD)/runtime/prepared_distributed_backend.o: src/runtime/prepared_distributed_backend.cu src/runtime/qualification.cuh
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -Isrc/runtime -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -c $< -o $@

.PHONY: prepared-local-runtime

.PHONY: prepared-network-runtime

.PHONY: prepared-runtime

.PHONY: peer-runtime peer-runtime-flags
