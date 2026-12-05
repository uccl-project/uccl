# Included from lite/Makefile; paths are relative to lite/.

CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDA_ARCH ?= sm_89

MSCCLPP_HOME ?= $(HOME)/third_party/mscclpp
MSCCLPP_BUILD ?= $(if $(wildcard $(MSCCLPP_HOME)/lib/libmscclpp.*),$(MSCCLPP_HOME),$(MSCCLPP_HOME)/build)
MSCCLPP_IB_BUILD ?= $(MSCCLPP_BUILD)
NCCL_HOME ?= $(HOME)/third_party/nccl/build
MPICXX ?= mpicxx
PYTHON ?= python3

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

$(BUILD):
	mkdir -p $@

-include $(wildcard $(BUILD)/*.d)
-include $(wildcard $(BUILD)/integration/*.d)
