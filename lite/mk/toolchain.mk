# Included from lite/Makefile; paths are relative to lite/.

# UCCL Lite standalone benchmarks. External dependencies are never vendored.
.DEFAULT_GOAL := single-node

CUDA_HOME ?= /usr/local/cuda

NVCC ?= $(CUDA_HOME)/bin/nvcc

CUDA_ARCH ?= sm_89

MSCCLPP_HOME ?= $(HOME)/third_party/mscclpp

MSCCLPP_BUILD ?= $(if $(wildcard $(MSCCLPP_HOME)/lib/libmscclpp.*),$(MSCCLPP_HOME),$(MSCCLPP_HOME)/build)

MSCCLPP_IB_BUILD ?= $(MSCCLPP_HOME)/build-ib

NCCL_HOME ?= $(HOME)/third_party/nccl/build

CUTLASS_HOME ?= $(HOME)/third_party/cutlass

MPICXX ?= mpicxx

BUILD := build

EXTRA_NVCC_FLAGS ?=

NVCC_FLAGS := -O3 -arch=$(CUDA_ARCH) -MMD -MP $(EXTRA_NVCC_FLAGS)

MSCCLPP_INC = -Iinclude -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_BUILD)/include

MSCCLPP_LIB = -L$(MSCCLPP_BUILD)/lib -lmscclpp -Xlinker -rpath=$(MSCCLPP_BUILD)/lib

IB_INC = -Iinclude -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include

IB_LIB = -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Xlinker -rpath=$(MSCCLPP_IB_BUILD)/lib

MPI_INC = $(shell $(MPICXX) --showme:compile)

# Open MPI emits host-compiler -Wl options; nvcc needs -Xlinker instead.
MPI_LIB = $(shell $(MPICXX) --showme:link | sed 's/-Wl,/-Xlinker /g')

FUSION_INC = $(MSCCLPP_INC) -Iinclude/uccl_lite -I$(CUTLASS_HOME)/include -I$(NCCL_HOME)/include

FUSION_FLAGS := --expt-relaxed-constexpr -diag-suppress 20012,20014

FUSION_LIB = $(MSCCLPP_LIB) -L$(NCCL_HOME)/lib -lnccl -lcublas -Xlinker -rpath=$(NCCL_HOME)/lib

$(BUILD):
	mkdir -p $@

CORE_CALL_OBJECT := $(BUILD)/runtime/collective_call.o

-include $(wildcard $(BUILD)/*.d)

PYTHON ?= python3

-include $(wildcard $(BUILD)/integration/*.d)

-include $(wildcard $(BUILD)/nccl_runtime/*.d)
