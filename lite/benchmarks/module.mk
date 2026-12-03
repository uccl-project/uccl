# Included from lite/Makefile; paths are relative to lite/.

.PHONY: bench
bench: $(BUILD)/uccl_lite_bench

$(BUILD)/uccl_lite_bench: benchmarks/bench_collectives.cu $(BUILD)/runtime/libuccl_lite_prepared.so | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Iinclude -I$(NCCL_HOME)/include $(MPI_INC) $< -L$(BUILD)/runtime -luccl_lite_prepared -Xlinker=-rpath=$(abspath $(BUILD)/runtime) -L$(NCCL_HOME)/lib -lnccl -Xlinker=-rpath=$(NCCL_HOME)/lib $(MPI_LIB) -ldl -Xcompiler=-pthread -o $@

# Redraw the recorded PR #6 data; all generated artifacts stay under build/.
.PHONY: simplified-results
simplified-results:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) benchmarks/plot_simplified_results.py --output $(BUILD)/simplified-results
