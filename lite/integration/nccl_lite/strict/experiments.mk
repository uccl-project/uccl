# Included from lite/Makefile; paths are relative to lite/.

uccl_lite_nccl_policy_force:

$(BUILD)/nccl_lite/build.policy: uccl_lite_nccl_policy_force
	mkdir -p $(@D)
	@printf '%s\n' '$(UCCL_LITE_NCCL_POLICY)' > $@.tmp
	@cmp -s $@.tmp $@ || mv $@.tmp $@
	@rm -f $@.tmp

nccl-mscclpp: nccl-mscclpp-strict

nccl-mscclpp-strict: $(BUILD)/nccl_lite/strict/libnccl.so.2 $(BUILD)/nccl_lite/libuccl_lite_nccl_mscclpp.so

nccl-local8-strict: $(BUILD)/nccl_local8/strict/libnccl.so.2

LOCAL8_PACKET_BYTES ?= 1048576

LOCAL8_PACKET_FLAGS = $(call uccl_lite_host_packet_device_flags,$(LOCAL8_PACKET_BYTES))

LOCAL8_HOST_FLAGS = $(call uccl_lite_host_packet_control_flags,$(LOCAL8_PACKET_BYTES))

LOCAL8_OBJECTS = $(BUILD)/nccl_runtime/frontend.o $(TOPOLOGY_OBJECTS) $(BUILD)/runtime/backend_registry_host.o $(BUILD)/runtime/host_packet_backend.o $(BUILD)/nccl_local8/multiprocess.o $(BUILD)/nccl_local8/packet.o $(BUILD)/cpu_router/cpu_executor.o

uccl_lite_local8_flags_force:

$(BUILD)/nccl_local8/build.flags: uccl_lite_local8_flags_force
	mkdir -p $(@D)
	@printf '%s\n' '$(NVCC) $(NVCC_FLAGS) $(LOCAL8_PACKET_FLAGS)' '$(CXX) $(LOCAL8_HOST_FLAGS)' '$(CUDA_HOME) $(NCCL_HOME)' > $@.tmp
	@cmp -s $@.tmp $@ || mv $@.tmp $@
	@rm -f $@.tmp

$(BUILD)/nccl_local8/packet.o: src/collectives/multiprocess_packet_ag.cu $(BUILD)/nccl_local8/build.flags
	$(NVCC) $(NVCC_FLAGS) $(LOCAL8_PACKET_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c $< -o $@

$(BUILD)/nccl_local8/multiprocess.o: src/collectives/multiprocess_collectives.cc $(BUILD)/nccl_local8/build.flags
	$(CXX) -O3 -std=c++17 -fPIC -pthread -MMD -MP $(LOCAL8_HOST_FLAGS) -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(BUILD)/nccl_local8/libuccl_lite_nccl_local8.so: $(LOCAL8_OBJECTS) integration/nccl_lite/strict/mscclpp_exports.version
	$(CXX) -shared -pthread $(LOCAL8_OBJECTS) -Wl,--version-script=integration/nccl_lite/strict/mscclpp_exports.version -Wl,-soname,libnccl.so.2 -Wl,-z,defs -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 -o $@

$(BUILD)/nccl_local8/strict/libnccl.so.2: $(BUILD)/nccl_local8/libuccl_lite_nccl_local8.so
	mkdir -p $(@D)
	ln -sfn ../libuccl_lite_nccl_local8.so $@

-include $(wildcard $(BUILD)/nccl_local8/*.d)

$(BUILD)/nccl_local8/strict_abi_check: tests/nccl_mscclpp/strict_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_ABI_LOCAL8 -DUCCL_LITE_ABI_EXTENDED -DUCCL_LITE_ABI_BOUNDARY512 -DUCCL_LITE_ABI_SERIAL_PACKET -DUCCL_LITE_ABI_MEDIUM64 -DUCCL_LITE_ABI_MEDIUM128 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(abspath $(NCCL_HOME)/lib)

$(BUILD)/nccl_local8/reference_timing_check: tests/nccl_mscclpp/local8_reference.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(abspath $(NCCL_HOME)/lib)

$(BUILD)/nccl_local8/queue_check: tests/nccl_mscclpp/local8_queue.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(abspath $(NCCL_HOME)/lib)

$(BUILD)/nccl_lite/libuccl_lite_nccl_strict.so: $(BUILD)/nccl_runtime/frontend.o $(BUILD)/runtime/backend_registry_network.o $(BUILD)/runtime/network_backend.o $(BUILD)/runtime/network_probe.o $(BUILD)/runtime/rank_permutation.o $(BUILD)/planner/network_plan.o $(BUILD)/planner/network_profile.o $(BUILD)/planner/measured_network_plan.o $(TOPOLOGY_OBJECTS) $(BUILD)/nccl_lite/mscclpp_backend.o $(PLANNER_STATIC) include/uccl_lite/collectives.h integration/nccl_lite/strict/host_control.h integration/nccl_lite/strict/mscclpp_exports.version
	$(CXX) -O3 -std=c++17 -fPIC -shared -pthread -Iinclude -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include $(BUILD)/nccl_runtime/frontend.o $(BUILD)/runtime/backend_registry_network.o $(BUILD)/runtime/network_backend.o $(BUILD)/runtime/network_probe.o $(BUILD)/runtime/rank_permutation.o $(BUILD)/planner/network_plan.o $(BUILD)/planner/network_profile.o $(BUILD)/planner/measured_network_plan.o $(TOPOLOGY_OBJECTS) $(BUILD)/nccl_lite/mscclpp_backend.o $(PLANNER_STATIC) -Wl,--version-script=integration/nccl_lite/strict/mscclpp_exports.version -Wl,-soname,libnccl.so.2 -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Wl,-rpath,$(MSCCLPP_IB_BUILD)/lib -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 $(UCCL_LITE_NCCL_POLICY_LIBS) $(NCCL_STRICT_EXTRA_LIBS) -ldl -o $@

$(BUILD)/nccl_lite/strict/libnccl.so.2: $(BUILD)/nccl_lite/libuccl_lite_nccl_strict.so
	mkdir -p $(@D)
	ln -sfn ../libuccl_lite_nccl_strict.so $@

$(BUILD)/nccl_lite/mscclpp_backend.o: src/multinode/mscclpp_backend.cu src/multinode/device_collectives.cuh src/multinode/algorithm_transport.h include/uccl_lite/collectives.h
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) $(UCCL_LITE_NCCL_POLICY_FLAGS) -std=c++20 -Xcompiler=-fPIC -Xcompiler=-fvisibility=hidden $(IB_INC) -c $< -o $@

$(BUILD)/nccl_lite/mscclpp_backend.o: $(BUILD)/nccl_lite/build.policy integration/nccl_lite/strict/policy.mk

$(BUILD)/nccl_lite/network_sizes_check: tests/multinode/network_sizes.cu $(BUILD)/nccl_lite/mscclpp_backend.o
	$(NVCC) $(NVCC_FLAGS) -std=c++20 $(IB_INC) $(MPI_INC) $< $(BUILD)/nccl_lite/mscclpp_backend.o -o $@ $(IB_LIB) $(MPI_LIB) -lcudart -lpthread $(UCCL_LITE_NCCL_POLICY_LIBS) $(NCCL_STRICT_EXTRA_LIBS)

$(BUILD)/nccl_lite/network_queue_check: tests/multinode/network_queue.cu $(BUILD)/nccl_lite/mscclpp_backend.o
	$(NVCC) $(NVCC_FLAGS) -std=c++20 $(IB_INC) $(MPI_INC) $< $(BUILD)/nccl_lite/mscclpp_backend.o -o $@ $(IB_LIB) $(MPI_LIB) -lcudart -lpthread $(UCCL_LITE_NCCL_POLICY_LIBS) $(NCCL_STRICT_EXTRA_LIBS)

$(BUILD)/nccl_lite/shared_host_packets_check: tests/multinode/shared_host_packets.cu src/multinode/shared_host_packets.h
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 $(IB_INC) $(MPI_INC) $< -o $@ $(IB_LIB) $(MPI_LIB) -lcudart -lpthread

# The previous mixed-adapter filename now resolves to the strict library too.
$(BUILD)/nccl_lite/libuccl_lite_nccl_mscclpp.so: $(BUILD)/nccl_lite/libuccl_lite_nccl_strict.so
	ln -sfn libuccl_lite_nccl_strict.so $@

-include $(wildcard $(BUILD)/nccl_lite/*.d)

$(BUILD)/nccl_lite/mscclpp_abi_check: tests/nccl_mscclpp/abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

$(BUILD)/nccl_lite/mscclpp_strict_abi_check: tests/nccl_mscclpp/strict_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

$(BUILD)/nccl_lite/mscclpp_strict_abi_extended_check: tests/nccl_mscclpp/strict_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_ABI_EXTENDED $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

$(BUILD)/nccl_lite/mscclpp_strict_abi_boundary_check: tests/nccl_mscclpp/strict_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_ABI_EXTENDED -DUCCL_LITE_ABI_BOUNDARY512 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

$(BUILD)/nccl_lite/mscclpp_strict_abi_serial_check: tests/nccl_mscclpp/strict_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_ABI_EXTENDED -DUCCL_LITE_ABI_BOUNDARY512 -DUCCL_LITE_ABI_SERIAL_PACKET $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

$(BUILD)/nccl_lite/mscclpp_strict_abi_medium64_check: tests/nccl_mscclpp/strict_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_ABI_EXTENDED -DUCCL_LITE_ABI_BOUNDARY512 -DUCCL_LITE_ABI_SERIAL_PACKET -DUCCL_LITE_ABI_MEDIUM64 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

$(BUILD)/nccl_lite/mscclpp_strict_abi_medium128_check: tests/nccl_mscclpp/strict_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_ABI_EXTENDED -DUCCL_LITE_ABI_BOUNDARY512 -DUCCL_LITE_ABI_SERIAL_PACKET -DUCCL_LITE_ABI_MEDIUM64 -DUCCL_LITE_ABI_MEDIUM128 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib

$(BUILD)/nccl_lite/mscclpp_control_check: tests/nccl_dropin/host_control.cc integration/nccl_lite/strict/host_control.h include/uccl_lite/bootstrap/control.hpp
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -pthread $< -o $@

$(BUILD)/nccl_lite/host_packet_transport_check: tests/multinode/host_packet_transport.cu src/multinode/host_packet_transport.h src/multinode/shared_host_packets.h
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 $(IB_INC) $(MPI_INC) $< -o $@ $(IB_LIB) $(MPI_LIB) -lcudart -lpthread

$(BUILD)/nccl_lite/host_packet_callbacks_check: tests/multinode/host_packet_callbacks.cu src/multinode/host_packet_transport.h src/multinode/shared_host_packets.h
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++20 $(IB_INC) $(MPI_INC) $< -o $@ $(IB_LIB) $(MPI_LIB) -lcudart -lpthread

$(BUILD)/nccl_lite/async_host_gather_check: tests/multinode/async_host_gather.cu src/multinode/async_host_gather.cuh src/multinode/host_packet_transport.h src/multinode/shared_host_packets.h
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) $(UCCL_LITE_NCCL_POLICY_FLAGS) -std=c++20 $(IB_INC) $(MPI_INC) $< -o $@ $(IB_LIB) $(MPI_LIB) -lcudart -lpthread

$(BUILD)/nccl_lite/async_host_gather_check: $(BUILD)/nccl_lite/build.policy integration/nccl_lite/strict/policy.mk

# Asynchronous graph calls with fresh data and allocation reuse; no native link.
$(BUILD)/nccl_lite/sync_device_check: tests/nccl_mscclpp/sync_device.cu $(BUILD)/nccl_lite/strict/libnccl.so.2
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(BUILD)/nccl_lite -l:libuccl_lite_nccl_strict.so -lcuda -Xlinker -rpath=$(abspath $(BUILD)/nccl_lite/strict)

$(BUILD)/nccl_lite/graph_queue_check: tests/nccl_mscclpp/graph_queue.cu $(BUILD)/nccl_lite/strict/libnccl.so.2
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(BUILD)/nccl_lite -l:libuccl_lite_nccl_strict.so -Xlinker -rpath=$(abspath $(BUILD)/nccl_lite/strict)

$(BUILD)/nccl_lite/layout_queue_check: tests/nccl_mscclpp/layout_queue.cu $(BUILD)/nccl_lite/strict/libnccl.so.2
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(BUILD)/nccl_lite -l:libuccl_lite_nccl_strict.so -Xlinker -rpath=$(abspath $(BUILD)/nccl_lite/strict)

# Explicit per-call comparison including internal retirement; no native link.
$(BUILD)/nccl_lite/reference_timing_check: tests/nccl_mscclpp/reference_timing.cu $(BUILD)/nccl_lite/strict/libnccl.so.2
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(BUILD)/nccl_lite -l:libuccl_lite_nccl_strict.so -Xlinker -rpath=$(abspath $(BUILD)/nccl_lite/strict)

uccl_lite_nccl_local_policy_force:

$(BUILD)/nccl_local:
	mkdir -p $@

$(BUILD)/nccl_local/build.policy: export UCCL_LOCAL_BUILD_POLICY = $(UCCL_LITE_NCCL_LOCAL_POLICY)

$(BUILD)/nccl_local/build.policy: export UCCL_LOCAL_BUILD_NVCC = $(NVCC)

$(BUILD)/nccl_local/build.policy: export UCCL_LOCAL_BUILD_CXX = $(CXX)

$(BUILD)/nccl_local/build.policy: export UCCL_LOCAL_BUILD_NVCC_FLAGS = $(NVCC_FLAGS) $(UCCL_LITE_NCCL_LOCAL_FLAGS) $(UCCL_LITE_NCCL_LOCAL_REPRO_FLAGS)

$(BUILD)/nccl_local/build.policy: export UCCL_LOCAL_BUILD_INCLUDES = $(MSCCLPP_INC) -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include

$(BUILD)/nccl_local/build.policy: export UCCL_LOCAL_BUILD_LIBS = $(MSCCLPP_BUILD)/lib $(CUDA_HOME)/lib64 $(UCCL_LITE_NCCL_LOCAL_LIBS) $(NCCL_LOCAL_EXTRA_LIBS)

$(BUILD)/nccl_local/build.policy: uccl_lite_nccl_local_policy_force integration/nccl_lite/tools/write_build_stamp.py | $(BUILD)/nccl_local
	$(PYTHON) -B integration/nccl_lite/tools/write_build_stamp.py $@

nccl-local-strict: $(BUILD)/nccl_local/strict/libnccl.so.2

$(BUILD)/nccl_local/local_strict.o: src/collectives/peer_packet.cu include/uccl_lite/collectives/peer_packet.hpp $(BUILD)/nccl_local/build.policy integration/nccl_lite/strict/local_policy.mk
	mkdir -p $(@D) $(@D)/cuda-intermediates
	$(NVCC) $(NVCC_FLAGS) $(UCCL_LITE_NCCL_LOCAL_FLAGS) $(UCCL_LITE_NCCL_LOCAL_REPRO_FLAGS) -std=c++17 -Xcompiler=-fPIC -Xcompiler=-fvisibility=hidden $(MSCCLPP_INC) -c $< -o $@

$(BUILD)/nccl_local/libuccl_lite_nccl_local_strict.so: $(BUILD)/nccl_runtime/frontend.o $(BUILD)/runtime/backend_registry_peer.o $(BUILD)/runtime/peer_packet_backend.o $(TOPOLOGY_OBJECTS) $(BUILD)/nccl_local/local_strict.o $(PLANNER_STATIC) integration/nccl_lite/strict/host_control.h integration/nccl_lite/strict/mscclpp_exports.version $(BUILD)/nccl_local/build.policy $(UCCL_LITE_NCCL_LOCAL_DEPS)
	$(CXX) -O3 -std=c++17 -MMD -MP -MF $(BUILD)/nccl_local/mscclpp_strict.d -MT $@ -fPIC -shared -pthread -Iinclude -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include $(BUILD)/nccl_runtime/frontend.o $(BUILD)/runtime/backend_registry_peer.o $(BUILD)/runtime/peer_packet_backend.o $(TOPOLOGY_OBJECTS) $(BUILD)/nccl_local/local_strict.o $(PLANNER_STATIC) -Wl,--version-script=integration/nccl_lite/strict/mscclpp_exports.version -Wl,-soname,libnccl.so.2 -L$(MSCCLPP_BUILD)/lib -lmscclpp -Wl,-rpath,$(MSCCLPP_BUILD)/lib -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 $(UCCL_LITE_NCCL_LOCAL_LIBS) $(NCCL_LOCAL_EXTRA_LIBS) -o $@

$(BUILD)/nccl_local/strict/libnccl.so.2: $(BUILD)/nccl_local/libuccl_lite_nccl_local_strict.so
	mkdir -p $(@D)
	ln -sfn ../libuccl_lite_nccl_local_strict.so $@

-include $(BUILD)/nccl_local/local_strict.d $(BUILD)/nccl_local/mscclpp_strict.d

$(BUILD)/nccl_local/strict_abi_check: tests/nccl_mscclpp/strict_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_ABI_LOCAL -DUCCL_LITE_ABI_EXTENDED -DUCCL_LITE_ABI_BOUNDARY512 -DUCCL_LITE_ABI_SERIAL_PACKET -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

$(BUILD)/nccl_local/reference_timing_check: tests/nccl_mscclpp/reference_timing.cu $(BUILD)/nccl_local/strict/libnccl.so.2
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_REFERENCE_LOCAL $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(BUILD)/nccl_local -l:libuccl_lite_nccl_local_strict.so -Xlinker -rpath=$(abspath $(BUILD)/nccl_local/strict)

$(BUILD)/nccl_local/queue_check: tests/nccl_mscclpp/local_queue.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

# Local event-timing client for the original peer AG/RS timing scope.
$(BUILD)/nccl_local/reference_event_check: tests/nccl_mscclpp/reference_timing.cu $(BUILD)/nccl_local/strict/libnccl.so.2
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_REFERENCE_LOCAL $(MPI_INC) -I$(NCCL_HOME)/include $< -o $@ $(MPI_LIB) -L$(BUILD)/nccl_local -l:libuccl_lite_nccl_local_strict.so -Xlinker -rpath=$(abspath $(BUILD)/nccl_local/strict)

$(BUILD)/nccl_local/ring_queue_check: tests/nccl_mscclpp/local_queue.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_LOCAL_RING_QUEUE -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

$(BUILD)/nccl_local/strict_abi_diagnostic_check: tests/nccl_mscclpp/strict_abi.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_ABI_LOCAL -DUCCL_LITE_ABI_EXTENDED -DUCCL_LITE_ABI_BOUNDARY512 -DUCCL_LITE_ABI_SERIAL_PACKET -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

$(BUILD)/nccl_local/sm_queue_check: tests/nccl_mscclpp/local_queue.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_LOCAL_SM_QUEUE -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

$(BUILD)/nccl_local/hierarchy_queue_check: tests/nccl_mscclpp/local_queue.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_LOCAL_HIER_QUEUE -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

$(BUILD)/nccl_local/gather_queue_check: tests/nccl_mscclpp/local_queue.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_LOCAL_AG_GRAPH_QUEUE -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

# Read-only diagnostic against the frozen original; never an admission gate.
LOCAL_REFERENCE ?= build/local_reference/source

$(BUILD)/nccl_local/standalone_completion_probe: tests/nccl_mscclpp/standalone_completion_probe.cu $(LOCAL_REFERENCE)/src/collectives/peer_ag_rs.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 $(MSCCLPP_INC) -I$(LOCAL_REFERENCE)/src/collectives -I$(NCCL_HOME)/include $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib -Xcompiler=-pthread

$(BUILD)/nccl_local/ring4_queue_check: tests/nccl_mscclpp/local_queue.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_LOCAL_RING_QUEUE -DUCCL_LITE_LOCAL_RING4_QUEUE -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

# Medium-AG epoch range: changing 16/32/64/128/256-KiB calls and streams.
$(BUILD)/nccl_local/gather_range_queue_check: tests/nccl_mscclpp/local_queue.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_LOCAL_AG_GRAPH_QUEUE -DUCCL_LITE_LOCAL_AG_GRAPH_RANGE_QUEUE -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart

# Three legacy allocations and one stream-ordered allocation; same queue checks.
$(BUILD)/nccl_local/mixed_allocation_queue_check: tests/nccl_mscclpp/local_queue.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -DUCCL_LITE_LOCAL_HIER_QUEUE -DUCCL_LITE_LOCAL_MIXED_ALLOC_QUEUE -I$(NCCL_HOME)/include $(MPI_INC) $< -o $@ -L$(NCCL_HOME)/lib -lnccl -Xlinker -rpath=$(NCCL_HOME)/lib $(MPI_LIB) -lcudart -lcuda

# Track named policy changes even when an existing BUILD directory is reused.
# Experimental EXTRA_NVCC_FLAGS changes still require a fresh BUILD directory.
.PHONY: uccl_lite_nccl_policy_force

.PHONY: nccl-mscclpp nccl-mscclpp-strict

# Eight-L4 BF16 transport, sharing the strict ABI and CPU control protocol.
# This target has no native NCCL or MSCCL++ link dependency.
.PHONY: nccl-local8-strict uccl_lite_local8_flags_force

.PHONY: uccl_lite_nccl_local_policy_force

.PHONY: nccl-local-strict
