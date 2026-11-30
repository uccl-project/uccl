# Multi-node network collective objects for the prepared runtime.
include src/multinode/network_hierarchy_flags.mk

.PHONY: network-build-flags
network-build-flags:

$(BUILD)/multinode/network_hierarchy.flags: network-build-flags
	mkdir -p $(@D)
	@printf '%s\n' '$(NVCC) $(NVCC_FLAGS) $(NETWORK_HIERARCHY_RETAINED_FLAGS)' '$(IB_INC)' > $@.tmp
	@cmp -s $@.tmp $@ || mv $@.tmp $@
	@rm -f $@.tmp

$(BUILD)/multinode/network_hierarchy.o: src/multinode/mscclpp_backend.cu $(BUILD)/multinode/network_hierarchy.flags src/multinode/module.mk src/multinode/network_hierarchy_flags.mk
	$(NVCC) $(NVCC_FLAGS) $(NETWORK_HIERARCHY_RETAINED_FLAGS) -std=c++20 -Xcompiler=-fPIC -Xcompiler=-fvisibility=hidden $(IB_INC) -c $< -o $@

-include $(wildcard $(BUILD)/multinode/*.d)
