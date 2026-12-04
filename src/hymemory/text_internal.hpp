#pragma once

#include <algorithm>
#include <bit>
#include <cstdio>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/host.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "native_ops.hpp"
#include "text.hpp"

namespace hymemory::detail {

inline std::size_t ScratchAdd(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::overflow_error("Hy-Memory scratch byte count overflow");
  return a + b;
}
inline std::size_t ScratchMultiply(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("Hy-Memory scratch byte count overflow");
  return a * b;
}

inline TensorView Require(const TensorLookup& source, const std::string& name,
                          std::initializer_list<std::uint64_t> shape,
                          gufo::safetensors::Dtype dtype) {
  auto tensor = source(name);
  std::size_t elements = 1;
  for (auto dimension : shape)
    elements = ScratchMultiply(elements, dimension);
  const auto bytes = ScratchMultiply(
      elements, dtype == gufo::safetensors::Dtype::kBF16 ? 2 : 4);
  if (tensor.dtype != dtype ||
      tensor.shape != std::vector<std::uint64_t>(shape) ||
      tensor.bytes.size() != bytes)
    throw std::invalid_argument(name + ": incompatible released tensor");
  return tensor;
}
inline void DrainUploads(gufo::hip::WeightUpload* upload) noexcept {
  if (upload) {
    try {
      std::string error;
      if (!upload->Finish(&error)) {
        try {
          gufo::ext::Host{}.Log(gufo::ext::LogLevel::kError,
                                "hymemory.weight-upload", error);
        } catch (...) {
          std::fprintf(stderr, "Hy-Memory upload drain failed: %s\n",
                       error.c_str());
        }
      }
    } catch (const std::exception& error) {
      std::fprintf(stderr, "Hy-Memory upload drain threw: %s\n", error.what());
    } catch (...) {
      std::fputs("Hy-Memory upload drain threw an unknown exception\n", stderr);
    }
  }
}
inline void CopyWeight(std::span<const std::byte> bytes, void* destination,
                       gufo::hip::WeightUpload* upload) {
  if (upload) {
    std::string error;
    if (!upload->CopyMapped(bytes.data(), bytes.size(), destination, &error))
      throw std::runtime_error("Hy-Memory weight upload: " + error);
  } else {
    native::Check(hipMemcpy(destination, bytes.data(), bytes.size(),
                            hipMemcpyHostToDevice),
                  "upload HyMemory tensor");
  }
}
inline native::DeviceBuffer Load(const TensorLookup& source,
                                 const std::string& name,
                                 std::initializer_list<std::uint64_t> shape,
                                 gufo::hip::WeightUpload* upload = nullptr) {
  auto tensor = Require(source, name, shape, gufo::safetensors::Dtype::kBF16);
  native::DeviceBuffer result;
  try {
    result.Resize(tensor.bytes.size());
    CopyWeight(tensor.bytes, result.data(), upload);
  } catch (...) {
    // CopyMapped can fail after queuing a partial tensor. Its destination
    // must stay alive until all native worker streams have drained.
    DrainUploads(upload);
    throw;
  }
  return result;
}
inline native::DeviceBuffer LoadFloat(
    const TensorLookup& source, const std::string& name,
    std::initializer_list<std::uint64_t> shape, bool original_fp32 = false) {
  auto tensor = Require(source, name, shape,
                        original_fp32 ? gufo::safetensors::Dtype::kF32
                                      : gufo::safetensors::Dtype::kBF16);
  native::DeviceBuffer result;
  if (original_fp32)
    result.Upload(tensor.bytes);
  else {
    // Conversion is exact: BF16 is the high 16 bits of IEEE float32.
    std::vector<float> converted(tensor.bytes.size() / 2);
    const auto* words =
        reinterpret_cast<const std::uint16_t*>(tensor.bytes.data());
    for (std::size_t i = 0; i < converted.size(); ++i)
      converted[i] = std::bit_cast<float>(std::uint32_t(words[i]) << 16);
    result.Upload(std::as_bytes(std::span(converted)));
  }
  return result;
}

struct LayerWeights {
  native::DeviceBuffer input_norm, post_norm;
  native::DeviceBuffer query, key, value, attention_output, query_norm,
      key_norm;
  native::DeviceBuffer gate, up, down;
  native::DeviceBuffer router, expert_bias, expert_gate_up, expert_down;
  std::size_t intermediate = 0;
  bool sparse = false;
  std::size_t Bytes() const noexcept {
    return input_norm.size() + post_norm.size() + query.size() + key.size() +
           value.size() + attention_output.size() + query_norm.size() +
           key_norm.size() + gate.size() + up.size() + down.size() +
           router.size() + expert_bias.size() + expert_gate_up.size() +
           expert_down.size();
  }
};
inline LayerWeights LoadLayer(const TensorLookup& source,
                              const std::string& prefix, const TextConfig& c,
                              bool sparse,
                              gufo::hip::WeightUpload* upload = nullptr) {
  LayerWeights w;
  try {
    const auto load = [&](const std::string& name,
                          std::initializer_list<std::uint64_t> shape) {
      return Load(source, name, shape, upload);
    };
    w.sparse = sparse;
    w.intermediate = sparse ? c.expert_intermediate : c.intermediate;
    w.input_norm = load(prefix + ".input_layernorm.weight", {c.hidden});
    w.post_norm = load(prefix + ".post_attention_layernorm.weight", {c.hidden});
    w.query = load(prefix + ".self_attn.q_proj.weight",
                   {c.query_heads * c.head_dim, c.hidden});
    w.key = load(prefix + ".self_attn.k_proj.weight",
                 {c.key_heads * c.head_dim, c.hidden});
    w.value = load(prefix + ".self_attn.v_proj.weight",
                   {c.key_heads * c.head_dim, c.hidden});
    w.attention_output = load(prefix + ".self_attn.o_proj.weight",
                              {c.hidden, c.query_heads * c.head_dim});
    w.query_norm = load(prefix + ".self_attn.q_norm.weight", {c.head_dim});
    w.key_norm = load(prefix + ".self_attn.k_norm.weight", {c.head_dim});
    const auto mlp = prefix + (sparse ? ".mlp.shared_mlp" : ".mlp");
    w.gate = load(mlp + ".gate_proj.weight", {w.intermediate, c.hidden});
    w.up = load(mlp + ".up_proj.weight", {w.intermediate, c.hidden});
    w.down = load(mlp + ".down_proj.weight", {c.hidden, w.intermediate});
    if (sparse) {
      w.router = LoadFloat(source, prefix + ".mlp.router.gate.weight",
                           {c.experts, c.hidden});
      w.expert_bias =
          LoadFloat(source, prefix + ".mlp.expert_bias", {c.experts}, true);
      const auto expert_bytes = c.expert_intermediate * c.hidden * 2;
      w.expert_gate_up.Resize(c.experts * expert_bytes * 2);
      w.expert_down.Resize(c.experts * expert_bytes);
      for (std::size_t expert = 0; expert < c.experts; ++expert) {
        const auto p = prefix + ".mlp.experts." + std::to_string(expert);
        for (auto [suffix, destination] :
             {std::pair{".gate_proj.weight",
                        static_cast<std::byte*>(w.expert_gate_up.data()) +
                            expert * expert_bytes * 2},
              std::pair{".up_proj.weight",
                        static_cast<std::byte*>(w.expert_gate_up.data()) +
                            (expert * 2 + 1) * expert_bytes},
              std::pair{".down_proj.weight",
                        static_cast<std::byte*>(w.expert_down.data()) +
                            expert * expert_bytes}}) {
          const auto tensor = suffix == std::string_view(".down_proj.weight")
                                  ? Require(source, p + suffix,
                                            {c.hidden, c.expert_intermediate},
                                            gufo::safetensors::Dtype::kBF16)
                                  : Require(source, p + suffix,
                                            {c.expert_intermediate, c.hidden},
                                            gufo::safetensors::Dtype::kBF16);
          CopyWeight(tensor.bytes, destination, upload);
        }
      }
    }
  } catch (...) {
    // w owns destinations from earlier queued tensors, including packed
    // expert slices. Drain before unwinding this local owner.
    DrainUploads(upload);
    throw;
  }
  return w;
}

struct LayerScratch {
  native::DeviceBuffer norm, query, key, value, attention, branch, gate, up;
  native::DeviceBuffer float_input, router_logits, selected, route_weights;
  native::DeviceBuffer gather_indices, gather_weights, gathered, expert_output;
  native::DeviceBuffer accumulator;
  std::vector<std::uint32_t> host_selected, host_indices;
  std::vector<float> host_weights, host_gather_weights;
  void Reserve(std::size_t rows, const TextConfig& c) {
    norm.Resize(rows * c.hidden * 2);
    query.Resize(rows * c.query_heads * c.head_dim * 2);
    key.Resize(rows * c.key_heads * c.head_dim * 2);
    value.Resize(rows * c.key_heads * c.head_dim * 2);
    attention.Resize(rows * c.query_heads * c.head_dim * 2);
    branch.Resize(rows * c.hidden * 2);
    gate.Resize(rows * std::max(c.intermediate, 2 * c.expert_intermediate) * 2);
    up.Resize(rows * std::max(c.intermediate, c.expert_intermediate) * 2);
    float_input.Resize(rows * c.hidden * 4);
    router_logits.Resize(rows * c.experts * 4);
    selected.Resize(rows * c.experts_per_token * 4);
    route_weights.Resize(rows * c.experts_per_token * 4);
    gather_indices.Resize(rows * c.experts_per_token * 4);
    gather_weights.Resize(rows * c.experts_per_token * 4);
    gathered.Resize(rows * c.hidden * 2);
    expert_output.Resize(rows * c.hidden * 2);
    accumulator.Resize(rows * c.hidden * 4);
    host_selected.resize(rows * c.experts_per_token);
    host_weights.resize(rows * c.experts_per_token);
    host_indices.resize(rows * c.experts_per_token);
    host_gather_weights.resize(rows * c.experts_per_token);
  }
  std::size_t Bytes() const noexcept {
    return norm.size() + query.size() + key.size() + value.size() +
           attention.size() + branch.size() + gate.size() + up.size() +
           float_input.size() + router_logits.size() + selected.size() +
           route_weights.size() + gather_indices.size() +
           gather_weights.size() + gathered.size() + expert_output.size() +
           accumulator.size();
  }
  static std::size_t BytesForRows(std::size_t rows, const TextConfig& c) {
    auto per_row = ScratchMultiply(c.hidden, 20);
    per_row =
        ScratchAdd(per_row, ScratchMultiply(c.query_heads * c.head_dim, 4));
    per_row = ScratchAdd(per_row, ScratchMultiply(c.key_heads * c.head_dim, 4));
    per_row = ScratchAdd(
        per_row,
        ScratchMultiply(std::max(c.intermediate, 2 * c.expert_intermediate) +
                            std::max(c.intermediate, c.expert_intermediate),
                        2));
    per_row = ScratchAdd(per_row, ScratchMultiply(c.experts, 4));
    per_row = ScratchAdd(per_row, ScratchMultiply(c.experts_per_token, 16));
    return ScratchMultiply(rows, per_row);
  }
};

}  // namespace hymemory::detail
