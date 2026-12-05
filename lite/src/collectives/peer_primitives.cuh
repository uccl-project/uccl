#pragma once
// Shared device primitives for direct same-host peer collectives:
// system-scoped release/acquire flag helpers, coherent streaming PTX loads,
// weak non-allocating remote PCIe stores, and FP32/BF16 vector conversions.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace uccl_lite::peer_prim {

__device__ __forceinline__ void stReleaseSys(uint64_t* ptr, uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;"
               :
               : "l"(ptr), "l"(val)
               : "memory");
}

__device__ __forceinline__ void waitAcquireSys(uint64_t const* ptr,
                                               uint64_t expected) {
  uint64_t v = 0;
  do {
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                 : "=l"(v)
                 : "l"(ptr)
                 : "memory");
  } while (v < expected);
}

__device__ __forceinline__ float4 ldStreamF4(float4 const* ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stRemoteF4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("st.global.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#endif
}

__device__ __forceinline__ uint4 ldStreamU4(uint4 const* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stRemoteU4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#endif
}

struct __align__(8) Bf16x4 {
  __nv_bfloat162 lo;
  __nv_bfloat162 hi;
};
static_assert(sizeof(Bf16x4) == 8, "Bf16x4 must be 8 bytes");

__device__ __forceinline__ float decodeVal(float v) { return v; }
__device__ __forceinline__ float decodeVal(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <class T>
__device__ __forceinline__ T encodeVal(float v);
template <>
__device__ __forceinline__ float encodeVal<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ __nv_bfloat16 encodeVal<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float4 addFloat4(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 unpackBf16x4(Bf16x4 v) {
  float2 f0 = __bfloat1622float2(v.lo);
  float2 f1 = __bfloat1622float2(v.hi);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 unpackBf16x4U2(uint2 v) {
  Bf16x4 b;
  b.lo = *reinterpret_cast<__nv_bfloat162 const*>(&v.x);
  b.hi = *reinterpret_cast<__nv_bfloat162 const*>(&v.y);
  return unpackBf16x4(b);
}

__device__ __forceinline__ Bf16x4 packBf16x4(float4 v) {
  Bf16x4 out;
  out.lo = __float22bfloat162_rn(make_float2(v.x, v.y));
  out.hi = __float22bfloat162_rn(make_float2(v.z, v.w));
  return out;
}

__device__ __forceinline__ uint2 packBf16x4U2(float4 v) {
  Bf16x4 b = packBf16x4(v);
  uint2 r;
  r.x = *reinterpret_cast<unsigned int const*>(&b.lo);
  r.y = *reinterpret_cast<unsigned int const*>(&b.hi);
  return r;
}

}  // namespace uccl_lite::peer_prim
