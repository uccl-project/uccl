# UCCL Lite: configuration and module composition. Run make from this directory.
.DEFAULT_GOAL := single-node

include mk/toolchain.mk
include src/planner/module.mk
include src/topology/module.mk
include src/cpu_router/module.mk
include src/collectives/module.mk
include src/multinode/module.mk
include benchmarks/module.mk
include src/runtime/module.mk
include integration/nccl_lite/strict/policy.mk
include integration/nccl_lite/strict/local_policy.mk
include integration/nccl_lite/strict/experiments.mk
include integration/nccl_lite/module.mk
include tests/module.mk
include mk/help.mk
