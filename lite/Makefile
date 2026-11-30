# UCCL Lite build composition. Run make from this directory.
.DEFAULT_GOAL := all

include mk/toolchain.mk
include src/planner/module.mk
include src/topology/module.mk
include src/collectives/module.mk
include src/multinode/module.mk
include src/runtime/module.mk
include integration/nccl_lite/module.mk
include benchmarks/module.mk
include tests/module.mk
include mk/help.mk

.PHONY: all clean
all: prepared-runtime nccl-prepared-api nccl-prepared-abi bench

clean:
	rm -rf $(BUILD)
