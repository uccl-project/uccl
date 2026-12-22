#pragma once
#include "common.h"
#include "memory_allocator.h"
#include "util/gpu_rt.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

size_t get_min_compress_bytes_from_env();
extern size_t const& kMinCompressBytes;

size_t get_compress_buffer_bytes_from_env();
extern size_t const& kCompressBufferSize;
// Upper bound on the decompression buffers of one process together, one per
// sending peer. Never less than the preallocated buffer.
extern size_t const& kDecompressMaxBytes;

enum class CompressStrategy {
  kNone,         // no compression
  kSplitOnly,    // only split, no encode
  kSplitEncode,  // split + encode (default)
};

CompressStrategy get_compress_strategy_from_env();

#if defined USE_DIETGPU
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__) || \
    defined(__HIPCC__)
#include "dietgpu/float/GpuFloatCodec_hip.h"
#include "dietgpu/utils/DeviceUtils_hip.h"
#include "dietgpu/utils/GreenContext_hip.h"
#include "dietgpu/utils/StackDeviceMemory_hip.h"
#include <hip/hip_fp16.h>
#else
#include "dietgpu/float/GpuFloatCodec.h"
#include "dietgpu/utils/DeviceUtils.h"
#include "dietgpu/utils/GreenContext.h"
#include "dietgpu/utils/StackDeviceMemory.h"
#include <cuda_fp16.h>
#endif

dietgpu::FloatType to_dietgpu(FloatType t);
FloatType from_dietgpu(dietgpu::FloatType t);

/**
 * @brief Wrapper around dietgpu::FloatCompressSplitContext that exposes a
 * FloatType-based constructor and get_float_type() accessor, hiding the
 * internal dietgpu::FloatType from external callers.
 */
struct FloatCompressCtx : public dietgpu::FloatCompressSplitContext,
                          public CompressionContext {
  FloatCompressCtx();
  explicit FloatCompressCtx(FloatType ft);

  // Raw device buffer for the [in_ptr, inSize, out_ptr] tuple in params_dev.
  // Plain cudaMalloc so each ctx frees independently (no LIFO constraint).
  void* raw_params_dev = nullptr;

  FloatCompressCtx(FloatCompressCtx const&) = delete;
  FloatCompressCtx& operator=(FloatCompressCtx const&) = delete;

  ~FloatCompressCtx() override;

  FloatType get_float_type() const override;
  size_t get_max_size() const override;
};

#else

/**
 * @brief Dummy device allocation that mimics dietgpu's
 * StackDeviceMemory::Reservation. Provides a no-op release() method for
 * compatibility.
 */
struct DummyDevAlloc {
  void release() {}
  void* data() { return nullptr; }
};

/**
 * @brief Dummy compression context that mirrors the interface of
 * dietgpu::FloatCompressSplitContext. This allows code to compile
 * without #ifdef guards scattered throughout.
 */
struct DummyCompressCtx : public CompressionContext {
  FloatType float_type = FloatType::kUndefined;
  size_t max_size = 0;
  DummyDevAlloc params_dev;
  DummyDevAlloc histogram_dev;
  DummyDevAlloc toComp_dev;

  DummyCompressCtx();
  explicit DummyCompressCtx(FloatType ft);

  FloatType get_float_type() const override;
  size_t get_max_size() const override;
};

#endif

CompressCtx make_compress_ctx(FloatType ft);

/**
 * @brief Abstract interface for compressor backends.
 *
 * This pure virtual interface defines the compression/decompression operations
 * without any DietGPU-specific types. Implementations can use DietGPU or
 * provide a null/stub implementation.
 */
class ICompressorBackend {
 public:
  virtual ~ICompressorBackend() = default;

  /**
   * @brief Get the compression buffer.
   * @return Shared pointer to the compression buffer RegMemBlock.
   */
  virtual std::shared_ptr<RegMemBlock> get_compress_buffer() const = 0;

  /**
   * @brief Get the decompression buffer.
   * @return Shared pointer to the decompression buffer RegMemBlock.
   */
  virtual std::shared_ptr<RegMemBlock> get_decompress_buffer() const = 0;

  /**
   * @brief Compress a send request's data.
   * @param req The send request to compress.
   * @return true on success, false on failure.
   */
  virtual bool compress(std::shared_ptr<RDMASendRequest> req) = 0;

  /**
   * @brief Decompress data from RemoteMemInfo to RegMemBlock.
   * @param input The RemoteMemInfo containing compressed data.
   * @param output The RegMemBlock to write decompressed data to.
   * @param float_type The float type.
   * @return true on success, false on failure.
   */
  virtual bool decompress(RemoteMemInfo const& input, RegMemBlock& output,
                          FloatType float_type) = 0;

  // Queue decompress asynchronously. on_done fires via gpuLaunchHostFunc after
  // the kernel completes; it must not call any GPU APIs.
  virtual void decompress_async(RemoteMemInfo const& input, RegMemBlock& output,
                                FloatType float_type, gpuHostFn_t on_done,
                                void* user_data) = 0;

  /**
   * @brief Check if a request should be compressed based on size threshold.
   * @param size The size in bytes to check.
   * @return true if the size meets the minimum compression threshold.
   */
  virtual bool should_compress(size_t size) = 0;

  /**
   * @brief Check if data should be compressed and split first.
   * @param size The size in bytes to check.
   * @return true if should compress and split first.
   */
  virtual bool should_compress_and_split_first(size_t size) = 0;

  /**
   * @brief Prepare a context for split+encode two-phase compression.
   * @param addr Device pointer to the input float data.
   * @param size Size of the input data in bytes.
   * @param ctx Compression context.
   */
  virtual void prepare_split_context(void* addr, size_t size,
                                     CompressCtx ctx) = 0;

  /**
   * @brief Phase 1 of two-phase compression: split float data.
   * @param req The send request with compress_ctx already prepared.
   * @return true on success, false on failure.
   */
  virtual bool compress_split_one_batch(
      std::shared_ptr<RDMASendRequest> req) = 0;

  /**
   * @brief Phase 2 of two-phase compression: ANS encode.
   * @param req The send request with compress_ctx already split.
   * @return compressed size on success, 0 on failure.
   */
  virtual uint32_t compress_encode_one_batch(
      std::shared_ptr<RDMASendRequest> req) = 0;

  /**
   * @brief Get the compression strategy.
   * @return The current compression strategy.
   */
  virtual CompressStrategy get_compress_strategy() = 0;

  /**
   * @brief Whether this backend can compress the given float type.
   */
  virtual bool supports_float_type(FloatType /*float_type*/) const {
    return true;
  }
};

/**
 * @brief Null compressor backend that provides no-op implementations.
 *
 * This backend is used when DietGPU is not available. All compression
 * operations return false or no-op results.
 */
class NullCompressorBackend : public ICompressorBackend {
 public:
  NullCompressorBackend();
  ~NullCompressorBackend() override;

  std::shared_ptr<RegMemBlock> get_compress_buffer() const override;

  std::shared_ptr<RegMemBlock> get_decompress_buffer() const override;

  bool compress(std::shared_ptr<RDMASendRequest> req) override;

  bool decompress(RemoteMemInfo const& input, RegMemBlock& output,
                  FloatType float_type) override;

  void decompress_async(RemoteMemInfo const& input, RegMemBlock& output,
                        FloatType float_type, gpuHostFn_t on_done,
                        void* user_data) override;

  bool should_compress(size_t size) override;

  bool should_compress_and_split_first(size_t size) override;

  void prepare_split_context(void* addr, size_t size, CompressCtx ctx) override;

  bool compress_split_one_batch(std::shared_ptr<RDMASendRequest> req) override;

  uint32_t compress_encode_one_batch(
      std::shared_ptr<RDMASendRequest> req) override;

  CompressStrategy get_compress_strategy() override;

 private:
  CompressStrategy compress_strategy_;
};

#ifdef USE_DIETGPU
/**
 * @brief DietGPU-based compressor backend.
 *
 * This backend uses DietGPU library for GPU float compression and
 * decompression.
 */
class DietGPUCompressorBackend : public ICompressorBackend {
 public:
  DietGPUCompressorBackend();
  ~DietGPUCompressorBackend() override;

  std::shared_ptr<RegMemBlock> get_compress_buffer() const override;

  std::shared_ptr<RegMemBlock> get_decompress_buffer() const override;

  bool compress(std::shared_ptr<RDMASendRequest> req) override;

  bool decompress(RemoteMemInfo const& input, RegMemBlock& output,
                  FloatType float_type) override;

  void decompress_async(RemoteMemInfo const& input, RegMemBlock& output,
                        FloatType float_type, gpuHostFn_t on_done,
                        void* user_data) override;

  bool should_compress(size_t size) override;

  bool should_compress_and_split_first(size_t size) override;

  void prepare_split_context(void* addr, size_t size, CompressCtx ctx) override;

  bool compress_split_one_batch(std::shared_ptr<RDMASendRequest> req) override;

  uint32_t compress_encode_one_batch(
      std::shared_ptr<RDMASendRequest> req) override;

  CompressStrategy get_compress_strategy() override;

 private:
  uint32_t* dev_compressed_size_;
  std::shared_ptr<RegMemBlock> buffer_;            // Compression buffer
  std::shared_ptr<RegMemBlock> decompressBuffer_;  // Decompression buffer
  gpuStream_t stream_;                             // GPU stream
  dietgpu::StackDeviceMemory* res_;  // Device memory for compress/decompress
  CompressStrategy compress_strategy_;
};

#endif  // USE_DIETGPU

#ifdef USE_NFH
struct nfh_encoder;
struct nfh_decoder;

/**
 * @brief NFH compressor backend (BF16 only, selected with
 * UCCL_P2P_COMPRESS_CODEC=nfh).
 *
 * The split phase writes the sign/mantissa byte plane, which is posted at
 * once; the exponent encoder runs on a second stream concurrently with the
 * split and its output is posted in phase 2. The compressed size never
 * exceeds the input size. See rdma/nfh/nfh_codec.h for the format.
 */
class NFHCompressorBackend : public ICompressorBackend {
 public:
  NFHCompressorBackend();
  ~NFHCompressorBackend() override;

  std::shared_ptr<RegMemBlock> get_compress_buffer() const override;

  std::shared_ptr<RegMemBlock> get_decompress_buffer() const override;

  bool compress(std::shared_ptr<RDMASendRequest> req) override;

  bool decompress(RemoteMemInfo const& input, RegMemBlock& output,
                  FloatType float_type) override;

  void decompress_async(RemoteMemInfo const& input, RegMemBlock& output,
                        FloatType float_type, gpuHostFn_t on_done,
                        void* user_data) override;

  bool should_compress(size_t size) override;

  bool should_compress_and_split_first(size_t size) override;

  void prepare_split_context(void* addr, size_t size, CompressCtx ctx) override;

  bool compress_split_one_batch(std::shared_ptr<RDMASendRequest> req) override;

  uint32_t compress_encode_one_batch(
      std::shared_ptr<RDMASendRequest> req) override;

  CompressStrategy get_compress_strategy() override;

  bool supports_float_type(FloatType float_type) const override;

 private:
  static void report_decode_status(void* self);

  int device_ = 0;
  std::shared_ptr<RegMemBlock> buffer_;            // Compression buffer
  std::shared_ptr<RegMemBlock> decompressBuffer_;  // Decompression buffer
  gpuStream_t stream_ = nullptr;                   // split and decode
  gpuStream_t encode_stream_ = nullptr;  // exponent encoder, overlaps split
  nfh_encoder* enc_ = nullptr;
  nfh_decoder* dec_ = nullptr;
  int* decode_status_ = nullptr;  // mapped host flag written by the decoder
  // Split -> encode hand-off of the request being compressed.
  void const* split_in_ = nullptr;
  size_t split_n_ = 0;
  bool encode_queued_ = false;
  CompressStrategy compress_strategy_;
};
#endif  // USE_NFH

/**
 * @brief Compressor class for handling GPU float compression and decompression.
 *
 * This class is a facade that delegates to the backend selected by the build
 * (USE_DIETGPU, USE_NFH) and UCCL_P2P_COMPRESS_CODEC. It manages a singleton
 * instance and forwards all operations to the selected backend.
 */
class Compressor {
 public:
  static Compressor& get_instance();

  // Non-copyable, non-movable
  Compressor(Compressor const&) = delete;
  Compressor& operator=(Compressor const&) = delete;
  Compressor(Compressor&&) = delete;
  Compressor& operator=(Compressor&&) = delete;

  /**
   * @brief Take ownership of the compression buffer.
   *
   * There is one buffer per process and each message is compressed at its
   * start, so the lock has to be held from the first kernel that writes a
   * message until the NIC has read all of it.
   */
  std::unique_lock<std::mutex> lock_compress_buffer();

  /**
   * @brief Get the compression buffer.
   * @return Shared pointer to the compression buffer RegMemBlock.
   */
  std::shared_ptr<RegMemBlock> get_compress_buffer() const;

  /**
   * @brief Get the decompression buffer.
   * @return Shared pointer to the decompression buffer RegMemBlock.
   */
  std::shared_ptr<RegMemBlock> get_decompress_buffer() const;

  /**
   * @brief Count one more sender that needs a decompression buffer.
   * @return How many came before it in this process; 0 is given the
   * preallocated buffer.
   */
  size_t claim_decompress_buffer() {
    return decompress_buffers_claimed_.fetch_add(1);
  }

  /**
   * @brief Compress a send request's data.
   * @param req The send request to compress.
   * @return true on success, false on failure.
   */
  bool compress(std::shared_ptr<RDMASendRequest> req);

  /**
   * @brief Decompress data from RemoteMemInfo to RegMemBlock.
   * @param input The RemoteMemInfo containing compressed data.
   * @param output The RegMemBlock to write decompressed data to.
   * @param float_type The float type as uint32_t.
   * @return true on success, false on failure.
   */
  bool decompress(RemoteMemInfo const& input, RegMemBlock& output,
                  FloatType float_type);

  void decompress_async(RemoteMemInfo const& input, RegMemBlock& output,
                        FloatType float_type, gpuHostFn_t on_done,
                        void* user_data);

  /**
   * @brief Check if a request should be compressed based on size threshold.
   * @param size The size in bytes to check.
   * @return true if the size meets the minimum compression threshold.
   */
  bool should_compress(size_t size);

  /**
   * @brief Check if data should be compressed and split first.
   * @param size The size in bytes to check.
   * @return true if should compress and split first.
   */
  bool should_compress_and_split_first(size_t size);

  /**
   * @brief Prepare a context for split+encode two-phase compression.
   * @param addr Device pointer to the input float data.
   * @param size Size of the input data in bytes.
   * @param ctx Compression context.
   */
  void prepare_split_context(void* addr, size_t size, CompressCtx ctx);

  /**
   * @brief Phase 1 of two-phase compression: split float data.
   * @param req The send request with compress_ctx already prepared.
   * @return true on success, false on failure.
   */
  bool compress_split_one_batch(std::shared_ptr<RDMASendRequest> req);

  /**
   * @brief Phase 2 of two-phase compression: ANS encode.
   * @param req The send request with compress_ctx already split.
   * @return compressed size on success, 0 on failure.
   */
  uint32_t compress_encode_one_batch(std::shared_ptr<RDMASendRequest> req);

  /**
   * @brief Get the compression strategy.
   * @return The current compression strategy.
   */
  CompressStrategy get_compress_strategy();

  /**
   * @brief Whether the selected backend can compress the given float type.
   */
  bool supports_float_type(FloatType float_type) const;

 private:
  Compressor();

  ~Compressor();

  std::atomic<size_t> decompress_buffers_claimed_{0};
  std::unique_ptr<ICompressorBackend> backend_;
  std::mutex compress_buffer_mu_;
  // The sending threads and the receive proxy share the backend's stream and
  // scratch allocator, neither of which is safe to use concurrently.
  std::mutex codec_mu_;
};
