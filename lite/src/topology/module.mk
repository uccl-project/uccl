TOPOLOGY_OBJECTS := $(BUILD)/topology/discovery.o $(BUILD)/topology/hardware.o
TOPOLOGY_STATIC := $(BUILD)/topology/libuccl_lite_topology.a

.PHONY: topology topology-check calibration-check
topology: $(TOPOLOGY_STATIC)
topology-check: $(BUILD)/uccl_lite_topology_check
calibration-check: $(BUILD)/uccl_lite_calibration_check

$(BUILD)/topology/%.o: src/topology/%.cc
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -MMD -MP -Iinclude -I$(CUDA_HOME)/include -c $< -o $@

$(TOPOLOGY_STATIC): $(TOPOLOGY_OBJECTS) src/topology/module.mk
	rm -f $@.tmp
	$(AR) rcs $@.tmp $(TOPOLOGY_OBJECTS)
	mv $@.tmp $@

$(BUILD)/uccl_lite_topology_check: tests/topology/discovery_check.cc $(BUILD)/topology/hardware.o
	$(CXX) -O2 -std=c++17 -Iinclude $^ -o $@

$(BUILD)/topology/calibration.o: src/topology/calibration.cu
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -c $< -o $@

$(BUILD)/uccl_lite_calibration_check: tests/topology/calibration_check.cu $(BUILD)/topology/calibration.o $(TOPOLOGY_STATIC) $(PLANNER_STATIC)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude $< $(BUILD)/topology/calibration.o $(TOPOLOGY_STATIC) $(PLANNER_STATIC) -ldl -o $@

-include $(wildcard $(BUILD)/topology/*.d)
