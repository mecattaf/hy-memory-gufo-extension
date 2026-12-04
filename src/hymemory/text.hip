#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "native_ops.hpp"
#include "text.hpp"
#include "text_internal.hpp"

namespace hymemory {

namespace {
void FeedForward(const void* input, const void* gate, const void* up,
                 const void* down, void* output, std::size_t rows,
                 std::size_t intermediate, std::size_t hidden,
                 native::Blas& blas, detail::LayerScratch& scratch,
                 hipStream_t stream) {
  blas.Linear(input, gate, scratch.gate.data(), rows, intermediate, hidden,
              stream);
  blas.Linear(input, up, scratch.up.data(), rows, intermediate, hidden, stream);
  native::SwiGlu(scratch.gate.data(), scratch.up.data(), scratch.gate.data(),
                 rows * intermediate, stream);
  blas.Linear(scratch.gate.data(), down, output, rows, hidden, intermediate,
              stream);
}

void Moe(const TextConfig& c, const detail::LayerWeights& w,
         detail::LayerScratch& s, native::Blas& blas, std::size_t rows,
         hipStream_t stream, const TextObserver& observer,
         std::string_view prefix) {
  native::Bf16ToFloat(s.norm.data(), static_cast<float*>(s.float_input.data()),
                      rows * c.hidden, stream);
  blas.LinearFloat(static_cast<const float*>(s.float_input.data()),
                   static_cast<const float*>(w.router.data()),
                   static_cast<float*>(s.router_logits.data()), rows, c.experts,
                   c.hidden, stream);
  native::Route(static_cast<const float*>(s.router_logits.data()),
                static_cast<const float*>(w.expert_bias.data()),
                static_cast<std::uint32_t*>(s.selected.data()),
                static_cast<float*>(s.route_weights.data()), rows, c.experts,
                c.experts_per_token, c.router_scale, stream);
  if (observer) {
    observer(std::string(prefix) + ".router.logits", s.router_logits.data(),
             rows, c.experts, ObservationDtype::kFloat32);
    observer(std::string(prefix) + ".router.weights", s.route_weights.data(),
             rows, c.experts_per_token, ObservationDtype::kFloat32);
    observer(std::string(prefix) + ".router.ids", s.selected.data(), rows,
             c.experts_per_token, ObservationDtype::kUint32);
  }
  // Copy only routing metadata to the host. Projection and accumulation stay
  // on the GPU. Grouping by expert lets hipBLASLt use a matrix operation for
  // all selected rows and follows upstream eager's ascending expert order.
  native::Check(
      hipMemcpyAsync(s.host_selected.data(), s.selected.data(),
                     rows * c.experts_per_token * sizeof(std::uint32_t),
                     hipMemcpyDeviceToHost, stream),
      "read Hy-Memory selected experts");
  native::Check(hipMemcpyAsync(s.host_weights.data(), s.route_weights.data(),
                               rows * c.experts_per_token * sizeof(float),
                               hipMemcpyDeviceToHost, stream),
                "read Hy-Memory expert weights");
  native::Check(hipStreamSynchronize(stream), "group Hy-Memory expert rows");
  std::vector<std::size_t> counts(c.experts, 0), offsets(c.experts + 1, 0);
  for (auto expert : s.host_selected) {
    if (expert >= c.experts)
      throw std::runtime_error("invalid Hy-Memory expert index");
    ++counts[expert];
  }
  for (std::size_t e = 0; e < c.experts; ++e)
    offsets[e + 1] = offsets[e] + counts[e];
  auto next = offsets;
  // torch.where(expert_mask[e]) traverses [top-k rank, token], so preserve
  // that gathered row order as well as each vendor GEMM's exact dimensions.
  for (std::size_t k = 0; k < c.experts_per_token; ++k)
    for (std::size_t row = 0; row < rows; ++row) {
      const auto i = row * c.experts_per_token + k;
      const auto slot = next[s.host_selected[i]]++;
      s.host_indices[slot] = static_cast<std::uint32_t>(row);
      s.host_gather_weights[slot] = s.host_weights[i];
    }
  native::Check(hipMemcpyAsync(s.gather_indices.data(), s.host_indices.data(),
                               s.host_indices.size() * sizeof(std::uint32_t),
                               hipMemcpyHostToDevice, stream),
                "upload Hy-Memory grouped row indices");
  native::Check(
      hipMemcpyAsync(s.gather_weights.data(), s.host_gather_weights.data(),
                     s.host_gather_weights.size() * sizeof(float),
                     hipMemcpyHostToDevice, stream),
      "upload Hy-Memory grouped weights");
  native::Check(
      hipMemsetAsync(s.accumulator.data(), 0, rows * c.hidden * 4, stream),
      "clear Hy-Memory routed accumulator");
  const auto stride = c.expert_intermediate * c.hidden * 2;
  for (std::size_t expert = 0; expert < c.experts; ++expert) {
    const auto count = counts[expert];
    if (!count)
      continue;
    const auto* indices =
        static_cast<const std::uint32_t*>(s.gather_indices.data()) +
        offsets[expert];
    const auto* weights =
        static_cast<const float*>(s.gather_weights.data()) + offsets[expert];
    native::Gather(s.norm.data(), indices, s.gathered.data(), count, c.hidden,
                   stream);
    blas.Linear(s.gathered.data(),
                static_cast<const std::byte*>(w.expert_gate_up.data()) +
                    expert * stride * 2,
                s.gate.data(), count, c.expert_intermediate * 2, c.hidden,
                stream);
    // Distinct compact output avoids overwriting another row's packed input.
    native::PackedSwiGlu(s.gate.data(), s.up.data(), count,
                         c.expert_intermediate, stream);
    blas.Linear(
        s.up.data(),
        static_cast<const std::byte*>(w.expert_down.data()) + expert * stride,
        s.expert_output.data(), count, c.hidden, c.expert_intermediate, stream);
    native::Accumulate(s.expert_output.data(), indices, weights,
                       static_cast<float*>(s.accumulator.data()), count,
                       c.hidden, !c.fp32_expert_combine, stream);
  }
  native::FloatToBf16(static_cast<const float*>(s.accumulator.data()),
                      s.branch.data(), rows * c.hidden, stream);
  if (observer)
    observer(std::string(prefix) + ".mlp.routed", s.branch.data(), rows,
             c.hidden, ObservationDtype::kBf16);
  // Shared expert has no gate or scale. Addition takes place in float32 and
  // rounds once, matching enable_moe_fp32_combine in upstream HYV3MoE.
  FeedForward(s.norm.data(), w.gate.data(), w.up.data(), w.down.data(),
              s.expert_output.data(), rows, w.intermediate, c.hidden, blas, s,
              stream);
  if (observer)
    observer(std::string(prefix) + ".mlp.shared", s.expert_output.data(), rows,
             c.hidden, ObservationDtype::kBf16);
  native::Add(s.branch.data(), s.expert_output.data(), s.branch.data(),
              rows * c.hidden, 1.F, stream);
}
}  // namespace

struct TextDecoder::Impl {
  TextConfig config;
  native::DeviceBuffer embedding, head, final_norm, frequencies;
  std::vector<detail::LayerWeights> layers;
  native::Blas blas;
  detail::LayerScratch scratch;
  native::DeviceBuffer embedded, state, normalized, logits_bf16, logits_float,
      head_input_float;
  Impl(const TensorLookup& source, TextConfig settings,
       std::span<const gufo::core::GgufMappedRegion> regions)
      : config(std::move(settings)) {
    const auto& c = config;
    if (!c.layers || !c.hidden || !c.intermediate || !c.expert_intermediate ||
        !c.vocabulary || !c.key_heads || c.query_heads % c.key_heads ||
        !c.experts || !c.experts_per_token || c.experts_per_token > c.experts ||
        c.first_dense_layers > c.layers || c.head_dim % 2)
      throw std::invalid_argument("invalid Hy-Memory decoder configuration");
    // All layer owners exist before queuing uploads. Move assignment of the
    // completed layer cannot allocate, and failure paths drain its local
    // buffers before destruction. The native uploader's local lifetime also
    // drains before this constructor's member buffers unwind.
    static_assert(std::is_nothrow_move_constructible_v<detail::LayerWeights>);
    static_assert(std::is_nothrow_move_assignable_v<detail::LayerWeights>);
    layers.resize(c.layers);
    std::unique_ptr<gufo::hip::WeightUpload> upload;
    if (!regions.empty()) {
      std::string error;
      upload = gufo::hip::WeightUpload::Create(regions, &error);
      if (!upload)
        throw std::runtime_error("Hy-Memory weight upload: " + error);
    }
    embedding = detail::Load(source, c.tensor_prefix + ".embed_tokens.weight",
                             {c.vocabulary, c.hidden}, upload.get());
    head = c.fp32_head ? detail::LoadFloat(source, "lm_head.weight",
                                           {c.vocabulary, c.hidden})
                       : detail::Load(source, "lm_head.weight",
                                      {c.vocabulary, c.hidden}, upload.get());
    final_norm = detail::Load(source, c.tensor_prefix + ".norm.weight",
                              {c.hidden}, upload.get());
    frequencies = native::RopeFrequencies(c.head_dim, c.rope_theta);
    for (std::size_t i = 0; i < c.layers; ++i)
      layers[i] = detail::LoadLayer(
          source, c.tensor_prefix + ".layers." + std::to_string(i), c,
          i >= c.first_dense_layers, upload.get());
    if (upload) {
      std::string error;
      if (!upload->Finish(&error))
        throw std::runtime_error("Hy-Memory weight upload: " + error);
    }
  }
  std::size_t ResidentBytes() const noexcept {
    std::size_t total =
        embedding.size() + head.size() + final_norm.size() + frequencies.size();
    for (const auto& layer : layers)
      total += layer.Bytes();
    return total;
  }
  std::size_t ScratchBytes() const noexcept {
    return blas.ScratchBytes() + scratch.Bytes() + embedded.size() +
           state.size() + normalized.size() + logits_bf16.size() +
           logits_float.size() + head_input_float.size();
  }
  const float* Project(const void* input, std::size_t rows,
                       hipStream_t stream) {
    const auto count = rows * config.vocabulary;
    logits_float.Resize(count * sizeof(float));
    if (config.fp32_head) {
      head_input_float.Resize(rows * config.hidden * 4);
      native::Bf16ToFloat(input, static_cast<float*>(head_input_float.data()),
                          rows * config.hidden, stream);
      blas.LinearFloat(static_cast<const float*>(head_input_float.data()),
                       static_cast<const float*>(head.data()),
                       static_cast<float*>(logits_float.data()), rows,
                       config.vocabulary, config.hidden, stream);
    } else {
      logits_bf16.Resize(count * 2);
      blas.Linear(input, head.data(), logits_bf16.data(), rows,
                  config.vocabulary, config.hidden, stream);
      native::Bf16ToFloat(logits_bf16.data(),
                          static_cast<float*>(logits_float.data()), count,
                          stream);
    }
    return static_cast<const float*>(logits_float.data());
  }
};

TextDecoder::TextDecoder(TensorLookup source, TextConfig config,
                         std::span<const gufo::core::GgufMappedRegion> regions)
    : impl_(std::make_unique<Impl>(source, std::move(config), regions)) {}
TextDecoder::~TextDecoder() = default;
const TextConfig& TextDecoder::config() const noexcept {
  return impl_->config;
}
std::size_t TextDecoder::ResidentBytes() const noexcept {
  return impl_->ResidentBytes();
}
std::size_t TextDecoder::ScratchBytes() const noexcept {
  return impl_->ScratchBytes();
}
std::size_t TextDecoder::ScratchBytesForRows(std::size_t rows, std::size_t keys,
                                             std::size_t logit_rows,
                                             std::optional<std::size_t>) const {
  if (!rows || !keys || !logit_rows || rows > keys || logit_rows > rows)
    throw std::invalid_argument("invalid Hy-Memory scratch dimensions");
  const auto& c = impl_->config;
  auto bytes =
      native::Blas::ScratchBytesForAttention(rows, keys, c.query_heads);
  bytes =
      detail::ScratchAdd(bytes, detail::LayerScratch::BytesForRows(rows, c));
  bytes = detail::ScratchAdd(
      bytes, detail::ScratchMultiply(rows, c.hidden * (c.fp32_head ? 10 : 6)));
  return detail::ScratchAdd(
      bytes, detail::ScratchMultiply(logit_rows, c.vocabulary * 6));
}
const void* TextDecoder::Embed(const std::uint32_t* tokens, std::size_t rows,
                               bool, hipStream_t stream) {
  auto& s = *impl_;
  s.embedded.Resize(rows * s.config.hidden * 2);
  native::Embedding(s.embedding.data(), tokens, s.embedded.data(), rows,
                    s.config.hidden, 1.F, stream);
  return s.embedded.data();
}
const float* TextDecoder::Project(const void* hidden, std::size_t rows,
                                  hipStream_t stream) {
  return impl_->Project(hidden, rows, stream);
}
TextOutput TextDecoder::Forward(
    const void* embeddings, std::size_t rows, std::size_t start, KvView cache,
    bool all_logits, hipStream_t stream,
    const std::function<void(std::size_t)>& after_layer,
    const TextObserver& observer) {
  auto& s = *impl_;
  const auto& c = s.config;
  if (!rows || cache.layers.size() != c.layers || rows > cache.capacity ||
      start > cache.capacity - rows)
    throw std::invalid_argument("Hy-Memory forward exceeds caller KV capacity");
  for (const auto& layer : cache.layers)
    if (!layer.key || !layer.value)
      throw std::invalid_argument("Hy-Memory requires each KV pointer");
  s.state.Resize(rows * c.hidden * 2);
  s.normalized.Resize(rows * c.hidden * 2);
  s.scratch.Reserve(rows, c);
  native::Check(hipMemcpyAsync(s.state.data(), embeddings, rows * c.hidden * 2,
                               hipMemcpyDeviceToDevice, stream),
                "initialize Hy-Memory states");
  auto& t = s.scratch;
  for (std::size_t i = 0; i < c.layers; ++i) {
    const auto& w = s.layers[i];
    const auto prefix = "text.block." + std::to_string(i);
    const auto observe = [&](std::string_view stage, const void* values,
                             std::size_t width) {
      if (observer)
        observer(prefix + "." + std::string(stage), values, rows, width,
                 ObservationDtype::kBf16);
    };
    native::RmsNorm(s.state.data(), w.input_norm.data(), t.norm.data(), rows,
                    c.hidden, c.epsilon, stream);
    observe("norm1", t.norm.data(), c.hidden);
    s.blas.Linear(t.norm.data(), w.query.data(), t.query.data(), rows,
                  c.query_heads * c.head_dim, c.hidden, stream);
    s.blas.Linear(t.norm.data(), w.key.data(), t.key.data(), rows,
                  c.key_heads * c.head_dim, c.hidden, stream);
    s.blas.Linear(t.norm.data(), w.value.data(), t.value.data(), rows,
                  c.key_heads * c.head_dim, c.hidden, stream);
    observe("query", t.query.data(), c.query_heads * c.head_dim);
    observe("key", t.key.data(), c.key_heads * c.head_dim);
    observe("value", t.value.data(), c.key_heads * c.head_dim);
    native::RmsNorm(t.query.data(), w.query_norm.data(), t.query.data(),
                    rows * c.query_heads, c.head_dim, c.epsilon, stream);
    native::RmsNorm(t.key.data(), w.key_norm.data(), t.key.data(),
                    rows * c.key_heads, c.head_dim, c.epsilon, stream);
    observe("query.norm", t.query.data(), c.query_heads * c.head_dim);
    observe("key.norm", t.key.data(), c.key_heads * c.head_dim);
    native::Rope(t.query.data(), t.key.data(), rows, c.query_heads, c.key_heads,
                 c.head_dim, start,
                 static_cast<const float*>(s.frequencies.data()), stream);
    observe("query.rope", t.query.data(), c.query_heads * c.head_dim);
    observe("key.rope", t.key.data(), c.key_heads * c.head_dim);
    native::WriteKv(t.key.data(), t.value.data(), cache.layers[i].key,
                    cache.layers[i].value, rows, c.key_heads * c.head_dim,
                    start, stream);
    s.blas.Attention(
        t.query.data(), cache.layers[i].key, cache.layers[i].value,
        t.attention.data(), rows, start + rows, c.query_heads, c.key_heads,
        c.head_dim, 1.F / std::sqrt(float(c.head_dim)), true, start, stream,
        [&](std::string_view stage, const void* values,
            std::size_t observed_rows, std::size_t width) {
          if (observer)
            observer(prefix + "." + std::string(stage), values, observed_rows,
                     width, ObservationDtype::kBf16);
        });
    observe("attention", t.attention.data(), c.query_heads * c.head_dim);
    s.blas.Linear(t.attention.data(), w.attention_output.data(),
                  t.branch.data(), rows, c.hidden, c.query_heads * c.head_dim,
                  stream);
    observe("attention.out", t.branch.data(), c.hidden);
    native::Add(s.state.data(), t.branch.data(), s.state.data(),
                rows * c.hidden, 1.F, stream);
    observe("mid", s.state.data(), c.hidden);
    native::RmsNorm(s.state.data(), w.post_norm.data(), t.norm.data(), rows,
                    c.hidden, c.epsilon, stream);
    observe("norm2", t.norm.data(), c.hidden);
    if (w.sparse)
      Moe(c, w, t, s.blas, rows, stream, observer, prefix);
    else
      FeedForward(t.norm.data(), w.gate.data(), w.up.data(), w.down.data(),
                  t.branch.data(), rows, w.intermediate, c.hidden, s.blas, t,
                  stream);
    observe("mlp.out", t.branch.data(), c.hidden);
    native::Add(s.state.data(), t.branch.data(), s.state.data(),
                rows * c.hidden, 1.F, stream);
    if (observer)
      observer(prefix, s.state.data(), rows, c.hidden, ObservationDtype::kBf16);
    if (after_layer)
      after_layer(i);
  }
  native::RmsNorm(s.state.data(), s.final_norm.data(), s.normalized.data(),
                  rows, c.hidden, c.epsilon, stream);
  if (observer)
    observer("text.final", s.normalized.data(), rows, c.hidden,
             ObservationDtype::kBf16);
  const auto* projection =
      static_cast<const std::uint16_t*>(s.normalized.data());
  if (!all_logits)
    projection += (rows - 1) * c.hidden;
  const auto logit_rows = all_logits ? rows : 1;
  const auto* logits = s.Project(projection, logit_rows, stream);
  native::Check(hipGetLastError(), "launch Hy-Memory decoder");
  return {s.state.data(), s.normalized.data(), logits, rows, logit_rows};
}

}  // namespace hymemory
