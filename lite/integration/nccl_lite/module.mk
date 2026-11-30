# Included from lite/Makefile; paths are relative to lite/.

.PHONY: native-nccl-fallback nccl-prepared-api nccl-prepared-abi
native-nccl-fallback: $(BUILD)/integration/libuccl_lite_native_fallback.so
nccl-prepared-api: $(BUILD)/integration/libuccl_lite_nccl_prepared.so
nccl-prepared-abi: $(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so

$(BUILD)/integration/native_fallback.o: integration/nccl_lite/prepared/native_fallback.cc integration/nccl_lite/prepared/native_fallback.hpp
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -MMD -MP -Iinclude -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@

$(BUILD)/integration/libuccl_lite_native_fallback.so: $(BUILD)/integration/native_fallback.o
	$(CXX) -shared $< -Wl,-z,defs -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 -ldl -o $@

$(BUILD)/integration/prepared_api.o: integration/nccl_lite/prepared/prepared_api.cc integration/nccl_lite/prepared/prepared_api.h
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -pthread -MMD -MP -Iinclude -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@

$(BUILD)/integration/libuccl_lite_nccl_prepared.so: $(BUILD)/integration/prepared_api.o $(BUILD)/integration/native_fallback.o $(BUILD)/runtime/libuccl_lite_prepared.so integration/nccl_lite/prepared/prepared_api.map
	$(CXX) -shared -pthread $(BUILD)/integration/prepared_api.o $(BUILD)/integration/native_fallback.o -Wl,-z,defs -Wl,--version-script=integration/nccl_lite/prepared/prepared_api.map -L$(BUILD)/runtime -luccl_lite_prepared -Wl,-rpath,'$$ORIGIN/../runtime' -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 -ldl -o $@

$(BUILD)/integration/auto_%.o: integration/nccl_lite/prepared/auto_%.cc integration/nccl_lite/prepared/auto_init.hpp integration/nccl_lite/prepared/auto_manifest.hpp integration/nccl_lite/prepared/prepared_abi.h integration/nccl_lite/prepared/prepared_api.h
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -fPIC -pthread -MMD -MP -Iintegration/nccl_lite/prepared -I$(CUDA_HOME)/include -I$(NCCL_HOME)/include -c $< -o $@

$(BUILD)/integration/prepared_abi.o: integration/nccl_lite/prepared/prepared_abi.cu integration/nccl_lite/prepared/prepared_abi.h integration/nccl_lite/prepared/auto_init.hpp src/runtime/qualification.cuh
	mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -std=c++17 -Xcompiler=-fPIC -Iinclude -Isrc/runtime -Iintegration/nccl_lite/prepared -I$(NCCL_HOME)/include -I$(MSCCLPP_HOME)/include -I$(MSCCLPP_IB_BUILD)/include -c $< -o $@

$(BUILD)/integration/libuccl_lite_nccl_prepared_abi.so: $(BUILD)/integration/prepared_abi.o $(BUILD)/integration/auto_init.o $(BUILD)/integration/auto_manifest.o $(BUILD)/integration/native_fallback.o $(BUILD)/runtime/libuccl_lite_prepared.so $(BUILD)/integration/libuccl_lite_nccl_prepared.so integration/nccl_lite/prepared/prepared_abi.map
	$(CXX) -shared -pthread $(BUILD)/integration/prepared_abi.o $(BUILD)/integration/auto_init.o $(BUILD)/integration/auto_manifest.o $(BUILD)/integration/native_fallback.o -Wl,-z,defs -Wl,--version-script=integration/nccl_lite/prepared/prepared_abi.map -L$(BUILD)/runtime -luccl_lite_prepared -L$(BUILD)/integration -Wl,--no-as-needed -luccl_lite_nccl_prepared -L$(NCCL_HOME)/lib -lnccl -Wl,--as-needed -Wl,-rpath,'$$ORIGIN:$$ORIGIN/../runtime' -Wl,-rpath,$(NCCL_HOME)/lib -L$(MSCCLPP_IB_BUILD)/lib -lmscclpp -Wl,-rpath,$(MSCCLPP_IB_BUILD)/lib -L$(CUDA_HOME)/lib64 -lcudart -lcuda -Wl,-rpath,$(CUDA_HOME)/lib64 -ldl -o $@
