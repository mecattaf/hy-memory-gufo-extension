// Adapted and modified for Tencent HYV3 from the Apache-2.0 Granite extension.
// See UPSTREAM.md for provenance.
#include "model_files.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <gufo/ext/crypto.hpp>
#include <iterator>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>

namespace hymemory {
namespace {
void Number(const gufo::json::Value& config, const char* name,
            std::size_t value) {
  if (config.member_size(name) != value)
    throw std::invalid_argument(std::string("unsupported Hy-Memory ") + name);
}
void Value(const gufo::json::Value& config, const char* name,
           std::string_view value) {
  const auto* found = config.find(name);
  if (!found || found->dump() != value)
    throw std::invalid_argument(std::string("unsupported Hy-Memory ") + name);
}
}  // namespace

gufo::json::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  constexpr std::size_t limit = 32U << 20U;
  std::string text;
  std::array<char, 8192> block{};
  while (input.read(block.data(), block.size()) || input.gcount()) {
    if (text.size() + static_cast<std::size_t>(input.gcount()) > limit)
      throw std::invalid_argument("oversized model metadata " + path.string());
    text.append(block.data(), static_cast<std::size_t>(input.gcount()));
  }
  if (input.bad())
    throw std::runtime_error("cannot read " + path.string());
  return gufo::json::parse(text);
}

void ValidateConfig(const gufo::json::Value& config) {
  Value(config, "model_type", "\"hy_v3\"");
  Value(config, "hidden_act", "\"silu\"");
  Value(config, "attention_bias", "false");
  Value(config, "mlp_bias", "false");
  Value(config, "tie_word_embeddings", "false");
  Value(config, "qk_norm", "true");
  Value(config, "moe_router_enable_expert_bias", "true");
  Value(config, "moe_router_use_sigmoid", "true");
  Value(config, "route_norm", "true");
  Value(config, "enable_lm_head_fp32", "true");
  Value(config, "enable_moe_fp32_combine", "true");
  Number(config, "hidden_size", 2048);
  Number(config, "num_hidden_layers", 48);
  Number(config, "num_attention_heads", 32);
  Number(config, "num_key_value_heads", 4);
  Number(config, "head_dim", 128);
  Number(config, "vocab_size", 120832);
  Number(config, "intermediate_size", 6912);
  Number(config, "expert_hidden_dim", 768);
  Number(config, "moe_intermediate_size", 1536);
  Number(config, "num_experts", 128);
  Number(config, "num_experts_per_tok", 8);
  Number(config, "num_shared_experts", 1);
  Number(config, "first_k_dense_replace", 1);
  Number(config, "num_nextn_predict_layers", 0);
  Number(config, "bos_token_id", 120000);
  Number(config, "eos_token_id", 120025);
  Number(config, "eod_token_id", 120026);
  if (config.member_double("rms_norm_eps") != 1e-5 ||
      config.member_double("router_scaling_factor") != 2.826)
    throw std::invalid_argument("unsupported Hy-Memory arithmetic profile");
  const auto* rope = config.find("rope_parameters");
  if (!rope || !rope->is_object())
    throw std::invalid_argument("missing Hy-Memory RoPE");
  Value(*rope, "rope_type", "\"default\"");
  if (rope->member_double("rope_theta") != 11158840.0)
    throw std::invalid_argument("unsupported Hy-Memory RoPE theta");
  const auto* layers = config.find("mlp_layer_types");
  if (!layers || !layers->is_array() || layers->size() != 48)
    throw std::invalid_argument("invalid Hy-Memory layer types");
  for (std::size_t i = 0; i < 48; ++i)
    if (layers->items()[i].str() != (i ? "sparse" : "dense"))
      throw std::invalid_argument("unsupported Hy-Memory MLP layout");
  if (config.find("quantization_config"))
    throw std::invalid_argument(
        "Hy-Memory provider requires original unquantized weights");
}

bool ProbeModel(std::string_view directory) {
  try {
    ValidateConfig(ReadJson(std::filesystem::path(directory) / "config.json"));
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

ModelFiles::ModelFiles(std::filesystem::path directory)
    : directory_(std::move(directory)),
      config_(ReadJson(directory_ / "config.json")) {
  ValidateConfig(config_);
  std::set<std::string> files;
  const auto index_path = directory_ / "model.safetensors.index.json";
  if (std::filesystem::exists(index_path)) {
    const auto index = ReadJson(index_path);
    const auto* weights = index.find("weight_map");
    if (!weights || !weights->is_object())
      throw std::invalid_argument("safetensors index has no weight_map");
    for (const auto& [name, value] : weights->members()) {
      if (!value.is_string())
        throw std::invalid_argument("invalid safetensors shard for " + name);
      const auto file = value.str();
      const std::filesystem::path relative(file);
      if (relative.has_parent_path() || relative.extension() != ".safetensors")
        throw std::invalid_argument("invalid safetensors shard name " + file);
      files.insert(file);
    }
  } else {
    files.insert("model.safetensors");
  }
  if (files.empty())
    throw std::invalid_argument("empty safetensors index");
  for (const auto& name : files) {
    std::string error;
    Shard shard;
    shard.path = directory_ / name;
    shard.mapping =
        gufo::platform::ReadOnlyMappedFile::Open(shard.path, &error);
    if (!shard.mapping.valid())
      throw std::runtime_error("cannot map " + shard.path.string() + ": " +
                               error);
    shard.header = gufo::safetensors::Parse(
        std::as_bytes(std::span(shard.mapping.data(), shard.mapping.size())));
    const auto shard_index = shards_.size();
    for (std::size_t i = 0; i < shard.header.tensors.size(); ++i) {
      if (!tensors_
               .emplace(shard.header.tensors[i].name, Location{shard_index, i})
               .second)
        throw std::invalid_argument("duplicate tensor " +
                                    shard.header.tensors[i].name);
    }
    shards_.push_back(std::move(shard));
  }
}

TensorView ModelFiles::Find(std::string_view name) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end())
    throw std::invalid_argument("missing model tensor " + std::string(name));
  const auto& shard = shards_.at(found->second.shard);
  const auto& tensor = shard.header.tensors.at(found->second.tensor);
  const auto* data =
      shard.mapping.data() + shard.header.payload_offset + tensor.begin;
  return {tensor.dtype, tensor.shape,
          std::as_bytes(std::span(
              data, static_cast<std::size_t>(tensor.end - tensor.begin)))};
}

bool ModelFiles::Contains(std::string_view name) const {
  return tensors_.contains(name);
}

TensorLookup ModelFiles::Lookup() const {
  return [this](std::string_view name) { return Find(name); };
}

std::vector<gufo::core::GgufMappedRegion> ModelFiles::WeightUploadRegions()
    const {
  std::vector<gufo::core::GgufMappedRegion> result;
  result.reserve(shards_.size());
  for (const auto& shard : shards_)
    result.push_back({.data = shard.mapping.data(),
                      .size = shard.mapping.size(),
                      .file_descriptor = shard.mapping.PlatformHandle(),
                      .source_path = shard.path});
  return result;
}

const std::string& ModelFiles::Identity() const {
  std::call_once(identity_once_, [&] {
    std::vector<std::filesystem::path> paths;
    for (const auto& shard : shards_)
      paths.push_back(shard.path);
    for (const char* name :
         {"config.json", "tokenizer.json", "tokenizer_config.json",
          "chat_template.jinja", "generation_config.json"}) {
      const auto path = directory_ / name;
      if (std::filesystem::exists(path))
        paths.push_back(path);
    }
    std::sort(paths.begin(), paths.end());
    gufo::crypto::Sha256Hasher hasher;
    for (const auto& path : paths) {
      const auto record = path.filename().string() + ":" +
                          gufo::crypto::Sha256FileHex(path) + "\n";
      hasher.Update(std::span(
          reinterpret_cast<const std::uint8_t*>(record.data()), record.size()));
    }
    identity_ = hasher.FinishHex();
  });
  return identity_;
}

}  // namespace hymemory
