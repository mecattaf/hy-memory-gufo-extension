#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>

namespace hymemory::native {

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t bytes);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
  // Previous users must be complete before growth. Contents are not retained.
  // Release the old allocation before replacing it, so live device storage
  // never exceeds the bound represented by size(). Failed growth leaves an
  // empty, reusable buffer.
  void Resize(std::size_t bytes);
  void Upload(std::span<const std::byte> bytes);
  void* data() noexcept { return data_; }
  const void* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return bytes_; }

private:
  void* data_ = nullptr;
  std::size_t bytes_ = 0;
};

void Check(hipError_t result, const char* operation);
void FloatToBf16(const float*, void*, std::size_t, hipStream_t);
void Bf16ToFloat(const void*, float*, std::size_t, hipStream_t);
void Add(const void*, const void*, void*, std::size_t, float, hipStream_t);
void RmsNorm(const void*, const void*, void*, std::size_t, std::size_t, float,
             hipStream_t, bool canonical_single_query = false);
void SwiGlu(const void*, const void*, void*, std::size_t, hipStream_t);
void PackedSwiGlu(const void*, void*, std::size_t rows, std::size_t width,
                  hipStream_t);
void Embedding(const void*, const std::uint32_t*, void*, std::size_t,
               std::size_t, float, hipStream_t);
DeviceBuffer RopeFrequencies(std::size_t, float);
void Rope(void*, void*, std::size_t, std::size_t, std::size_t, std::size_t,
          std::size_t, const float*, hipStream_t);
void WriteKv(const void*, const void*, void*, void*, std::size_t, std::size_t,
             std::size_t, hipStream_t);
void Argmax(const float*, std::uint32_t*, std::size_t, std::size_t,
            hipStream_t);

// Float32 sigmoid and correction-bias top-k. Bias selects experts only;
// normalized/scaled combination weights use the unmodified sigmoid scores.
void Route(const float* logits, const float* bias, std::uint32_t* experts,
           float* weights, std::size_t rows, std::size_t expert_count,
           std::size_t top_k, float scaling, hipStream_t stream);
void Gather(const void* input, const std::uint32_t* rows, void* output,
            std::size_t count, std::size_t width, hipStream_t stream);
// Published eager arithmetic rounds each weighted term and routed addition
// to BF16; the F32 storage contains those exactly rounded BF16 values.
void Accumulate(const void* values, const std::uint32_t* rows,
                const float* weights, float* accumulator, std::size_t count,
                std::size_t width, hipStream_t stream);

class Blas {
public:
  Blas();
  ~Blas();
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;
  void Linear(const void* input, const void* weight, void* output,
              std::size_t rows, std::size_t output_width,
              std::size_t input_width, hipStream_t stream);
  void LinearFloat(const float* input, const float* weight, float* output,
                   std::size_t rows, std::size_t output_width,
                   std::size_t input_width, hipStream_t stream);
  void Attention(
      const void* query, const void* key, const void* value, void* output,
      std::size_t queries, std::size_t keys, std::size_t query_heads,
      std::size_t key_heads, std::size_t head_dim, float scale, bool causal,
      std::size_t start_position, hipStream_t stream,
      const std::function<void(std::string_view, const void*, std::size_t,
                               std::size_t)>& observer = {},
      std::size_t value_capacity = 0);
  std::size_t ScratchBytes() const noexcept;
  static std::size_t ScratchBytesForAttention(std::size_t max_queries,
                                              std::size_t max_keys,
                                              std::size_t query_heads,
                                              std::size_t head_dim);
  static constexpr std::size_t kWorkspaceBytes = 80ULL << 20;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace hymemory::native
