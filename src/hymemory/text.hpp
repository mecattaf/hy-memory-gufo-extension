#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "tensor.hpp"

namespace hymemory {

struct TextConfig {
  std::size_t hidden = 2048;
  std::size_t intermediate = 6912;
  std::size_t expert_intermediate = 768;
  std::size_t layers = 48;
  std::size_t query_heads = 32;
  std::size_t key_heads = 4;
  std::size_t head_dim = 128;
  std::size_t vocabulary = 120832;
  std::size_t experts = 128;
  std::size_t experts_per_token = 8;
  std::size_t first_dense_layers = 1;
  float epsilon = 1e-5F;
  float rope_theta = 11158840.F;
  float router_scale = 2.826F;
  // Baseline follows corrected upstream Transformers eager arithmetic:
  // weighted routed terms and each routed addition round to BF16. The final
  // routed + shared addition is computed in FP32 before rounding to BF16.
  bool fp32_expert_combine = false;
  bool fp32_head = false;
  std::string tensor_prefix = "model";
};

struct LayerKv {
  void* key = nullptr;
  void* value = nullptr;
};
struct KvView {
  std::span<const LayerKv> layers;
  std::size_t capacity = 0;
};

struct TextOutput {
  const void* unnormalized_hidden = nullptr;
  const void* normalized_hidden = nullptr;
  const float* logits = nullptr;
  std::size_t rows = 0;
  std::size_t logit_rows = 0;
};
enum class ObservationDtype { kBf16, kFloat32, kUint32 };
using TextObserver = std::function<void(
    std::string_view stage, const void* values, std::size_t rows,
    std::size_t width, ObservationDtype dtype)>;

class TextDecoder {
public:
  // File-backed startup uses Gufo's bounded uploader. Empty regions preserve
  // the synchronous in-memory path used by small independent fixtures.
  TextDecoder(TensorLookup tensors, TextConfig config = {},
              std::span<const gufo::core::GgufMappedRegion> regions = {});
  ~TextDecoder();
  TextDecoder(const TextDecoder&) = delete;
  TextDecoder& operator=(const TextDecoder&) = delete;
  const TextConfig& config() const noexcept;
  std::size_t ResidentBytes() const noexcept;
  std::size_t ScratchBytes() const noexcept;
  std::size_t ScratchBytesForRows(
      std::size_t max_rows, std::size_t max_keys,
      std::size_t max_logit_rows = 1,
      std::optional<std::size_t> max_mask_rows = std::nullopt) const;
  const void* Embed(const std::uint32_t* device_tokens, std::size_t rows,
                    bool scale, hipStream_t stream);
  TextOutput Forward(const void* input_embeddings, std::size_t rows,
                     std::size_t start_position, KvView cache, bool all_logits,
                     hipStream_t stream,
                     const std::function<void(std::size_t)>& after_layer = {},
                     const TextObserver& observer = {});
  const float* Project(const void* normalized_hidden, std::size_t rows,
                       hipStream_t stream);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace hymemory
