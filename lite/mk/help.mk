# Included from lite/Makefile; paths are relative to lite/.

.PHONY: help
help:
	@printf '%s\n' \
	  'UCCL Lite build targets:' \
	  '  make all                 Build prepared runtime, NCCL API/ABI interposer, and benchmark' \
	  '  make prepared-runtime    Build libuccl_lite_prepared.{a,so}' \
	  '  make nccl-prepared-api   Build libuccl_lite_nccl_prepared.so' \
	  '  make nccl-prepared-abi   Build drop-in libuccl_lite_nccl_prepared_abi.so' \
	  '  make bench               Build unified MPI benchmark (build/uccl_lite_bench)' \
	  '  make simplified-results  Redraw selected historical figures (Python, Matplotlib, NumPy; no GPUs)' \
	  '  make cpu-checks          Build and run all 17 CPU unit checks' \
	  '  make gpu-checks          Build all GPU/MPI correctness checks' \
	  '  make clean               Remove build directory' \
	  'See docs/build.md for dependency variables (CUDA_HOME, CUDA_ARCH, MSCCLPP_HOME, NCCL_HOME).'
