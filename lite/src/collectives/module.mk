# Collective algorithm objects for the prepared runtime.

HOST_PACKET_BYTES ?= 1048576
HOST_PACKET_DEVICE_FLAGS = -DUCCL_LITE_MP_PACKET_BYTES=$(HOST_PACKET_BYTES) -DUCCL_LITE_MP_AG_BLOCKS=64 -DUCCL_LITE_MP_AG_SMALL_BLOCKS=1 -DUCCL_LITE_MP_AG_SINGLE_PRODUCERS=32 -DUCCL_LITE_MP_WAIT_LANES=8 -DUCCL_LITE_MP_RS_BLOCKS=64 -DUCCL_LITE_MP_RS_SINGLE_TILE_PRODUCERS=56
HOST_PACKET_CONTROL_FLAGS = -DUCCL_LITE_MP_PACKET_BYTES=$(HOST_PACKET_BYTES) -DUCCL_LITE_MP_AG_PIPELINE_MIN_BYTES=4194304 -DUCCL_LITE_MP_PARALLEL_RS_SINGLE_TILE -DUCCL_LITE_MP_POLL_WORKERS -DUCCL_LITE_MP_GLOBAL_WORKER_ISOLATION

.PHONY: collective-build-flags direct-exchange direct-exchange-check
collective-build-flags:
direct-exchange: $(BUILD)/collectives/libuccl_lite_direct_exchange.a
direct-exchange-check: $(BUILD)/uccl_lite_direct_exchange_check

$(BUILD)/collectives/host_packet.flags: collective-build-flags
	mkdir -p $(@D)
	@printf '%s\n' '$(NVCC) $(NVCC_FLAGS) $(HOST_PACKET_DEVICE_FLAGS)' '$(CXX) $(HOST_PACKET_CONTROL_FLAGS)' '$(CUDA_HOME)' > $@.tmp
	@cmp -s $@.tmp $@ || mv $@.tmp $@
	@rm -f $@.tmp

$(BUILD)/collectives/peer_staged.o: src/collectives/peer_staged.cu src/collectives/peer_primitives.cuh src/collectives/peer_ll.cuh src/collectives/peer_direct_sm.cuh src/collectives/peer_ring_sm.cuh src/collectives/peer_ring_ce.cuh
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC $(IB_INC) -c $< -o $@

$(BUILD)/collectives/host_packet_device.o: src/collectives/multiprocess_packet_ag.cu $(BUILD)/collectives/host_packet.flags src/collectives/module.mk
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) $(HOST_PACKET_DEVICE_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c $< -o $@

$(BUILD)/collectives/host_packet_control.o: src/collectives/multiprocess_collectives.cc $(BUILD)/collectives/host_packet.flags src/collectives/module.mk
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -pthread -MMD -MP $(HOST_PACKET_CONTROL_FLAGS) -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/cpu_router/cpu_executor.o: src/cpu_router/cpu_executor.cc
	mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -Iinclude/uccl_lite/cpu_router -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/collectives/direct_exchange.o: src/collectives/direct_exchange.cu include/uccl_lite/collectives/direct_exchange.hpp
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC $(IB_INC) -c $< -o $@

$(BUILD)/runtime/direct_exchange_backend.o: src/runtime/direct_exchange_backend.cc
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -MMD -MP -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/collectives/libuccl_lite_direct_exchange.a: $(BUILD)/collectives/direct_exchange.o $(BUILD)/runtime/direct_exchange_backend.o
	rm -f $@.tmp
	$(AR) rcs $@.tmp $^
	mv $@.tmp $@

$(BUILD)/uccl_lite_direct_exchange_check: tests/collectives/direct_exchange_check.cu $(BUILD)/collectives/libuccl_lite_direct_exchange.a $(PLANNER_STATIC) $(TOPOLOGY_STATIC)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(IB_INC) $(MPI_INC) $< $(BUILD)/collectives/libuccl_lite_direct_exchange.a $(PLANNER_STATIC) $(TOPOLOGY_STATIC) $(IB_LIB) $(MPI_LIB) -ldl -Xcompiler=-pthread -o $@

-include $(wildcard $(BUILD)/collectives/*.d)
-include $(wildcard $(BUILD)/cpu_router/*.d)
