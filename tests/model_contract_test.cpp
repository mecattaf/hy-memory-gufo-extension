#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <gufo/ext/platform/fs.hpp>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hymemory/model_files.hpp"

namespace {
namespace j = gufo::json;
struct Mutation {
  std::vector<std::string> path;
  std::string replacement;
};

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
struct TemporaryDirectory {
  std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("hymemory-loader-test-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  TemporaryDirectory() {
    if (!std::filesystem::create_directory(path))
      throw std::runtime_error("cannot create private loader fixture");
  }
  ~TemporaryDirectory() { std::filesystem::remove_all(path); }
};
void WriteJson(const std::filesystem::path& path, const j::Value& value) {
  std::ofstream output(path, std::ios::binary);
  output << value.dump();
  if (!output)
    throw std::runtime_error("cannot write loader metadata fixture");
}
void WriteShard(const std::filesystem::path& path, std::string header,
                std::span<const unsigned char> payload) {
  while (header.size() % 8)
    header.push_back(' ');
  std::ofstream output(path, std::ios::binary);
  std::array<char, 8> length{};
  for (std::size_t i = 0; i < length.size(); ++i)
    length[i] =
        static_cast<char>((std::uint64_t(header.size()) >> (8 * i)) & 255U);
  output.write(length.data(), length.size());
  output.write(header.data(), header.size());
  output.write(reinterpret_cast<const char*>(payload.data()), payload.size());
  if (!output)
    throw std::runtime_error("cannot write safetensors fixture");
}
std::size_t LoaderChecks(const j::Value& config) {
  TemporaryDirectory temporary;
  WriteJson(temporary.path / "config.json", config);
  WriteJson(
      temporary.path / "model.safetensors.index.json",
      j::parse(
          R"({"weight_map":{"a.weight":"first.safetensors","b.weight":"second.safetensors"}})"));
  const std::array<unsigned char, 4> bf16{0x80, 0x3f, 0x00, 0xc0};
  const std::array<unsigned char, 4> fp32{0x00, 0x00, 0x80, 0x3f};
  const std::string first =
      R"({"a.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
  const std::string second =
      R"({"b.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
  WriteShard(temporary.path / "first.safetensors", first, bf16);
  WriteShard(temporary.path / "second.safetensors", second, fp32);
  {
    hymemory::ModelFiles files(temporary.path);
    const auto a = files.Find("a.weight");
    const auto b = files.Lookup()("b.weight");
    Require(
        a.dtype == gufo::safetensors::Dtype::kBF16 &&
            a.shape == std::vector<std::uint64_t>{2} &&
            std::equal(
                a.bytes.begin(), a.bytes.end(), bf16.begin(), bf16.end(),
                [](std::byte x, unsigned char y) { return x == std::byte(y); }),
        "BF16 shard payload or layout changed");
    Require(
        b.dtype == gufo::safetensors::Dtype::kF32 &&
            b.shape == std::vector<std::uint64_t>{1} &&
            std::equal(
                b.bytes.begin(), b.bytes.end(), fp32.begin(), fp32.end(),
                [](std::byte x, unsigned char y) { return x == std::byte(y); }),
        "FP32 shard payload or layout changed");
    Require(files.Contains("a.weight") && !files.Contains("missing.weight"),
            "tensor inventory did not match real shard names");
    bool missing_refused = false;
    try {
      (void)files.Find("missing.weight");
    } catch (const std::invalid_argument&) {
      missing_refused = true;
    }
    Require(missing_refused, "missing tensor lookup was accepted");
    const auto regions = files.WeightUploadRegions();
    Require(regions.size() == 2, "native upload regions lost a shard");
    for (std::size_t i = 0; i < regions.size(); ++i) {
      const auto& region = regions[i];
      const auto& tensor = i ? b : a;
      Require(region.size == std::filesystem::file_size(region.source_path) &&
                  gufo::platform::FileValid(region.file_descriptor),
              "native upload region has no readable mapped-file handle");
      const auto offset =
          reinterpret_cast<std::uintptr_t>(tensor.bytes.data()) -
          reinterpret_cast<std::uintptr_t>(region.data);
      Require(
          offset <= region.size && tensor.bytes.size() <= region.size - offset,
          "native upload tensor does not belong to its mapped region");
      std::array<std::byte, 4> disk{};
      std::error_code error;
      Require(
          gufo::platform::ReadAt(region.file_descriptor, offset, disk.data(),
                                 disk.size(), error) == disk.size() &&
              !error &&
              std::equal(disk.begin(), disk.end(), tensor.bytes.begin()),
          "native uploader's file range differs from mapped tensor bytes");
    }
  }
  std::size_t checks = 5;
  WriteShard(temporary.path / "second.safetensors", first, bf16);
  bool duplicate_refused = false;
  try {
    hymemory::ModelFiles files(temporary.path);
  } catch (const std::invalid_argument&) {
    duplicate_refused = true;
  }
  Require(duplicate_refused, "duplicate tensor across shards was accepted");
  ++checks;

  WriteJson(temporary.path / "model.safetensors.index.json",
            j::parse(R"({"weight_map":{"escape":"../escape.safetensors"}})"));
  bool traversal_refused = false;
  try {
    hymemory::ModelFiles files(temporary.path);
  } catch (const std::invalid_argument&) {
    traversal_refused = true;
  }
  Require(traversal_refused, "shard path traversal was accepted");
  ++checks;

  WriteJson(temporary.path / "model.safetensors.index.json",
            j::parse(R"({"weight_map":{"a.weight":"first.safetensors"}})"));
  WriteShard(
      temporary.path / "first.safetensors",
      R"({"a.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,8]}})",
      bf16);
  bool extent_refused = false;
  try {
    hymemory::ModelFiles files(temporary.path);
  } catch (const gufo::safetensors::Error&) {
    extent_refused = true;
  }
  Require(extent_refused, "out-of-bounds tensor payload was accepted");
  ++checks;
  return checks;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("expected original Hy-Memory config fixture");
    const auto original = hymemory::ReadJson(argv[1]);
    hymemory::ValidateConfig(original);
    const auto loader_checks = LoaderChecks(original);
    const std::vector<Mutation> changes{
        {{"model_type"}, "\"hy_v4_flash\""},
        {{"hidden_act"}, "\"gelu\""},
        {{"attention_bias"}, "true"},
        {{"mlp_bias"}, "true"},
        {{"tie_word_embeddings"}, "true"},
        {{"qk_norm"}, "false"},
        {{"moe_router_enable_expert_bias"}, "false"},
        {{"moe_router_use_sigmoid"}, "false"},
        {{"route_norm"}, "false"},
        {{"enable_lm_head_fp32"}, "false"},
        {{"enable_moe_fp32_combine"}, "false"},
        {{"hidden_size"}, "4096"},
        {{"hidden_size"}, "2048.5"},
        {{"hidden_size"}, "\"2048\""},
        {{"hidden_size"}, "null"},
        {{"num_hidden_layers"}, "47"},
        {{"num_attention_heads"}, "16"},
        {{"num_key_value_heads"}, "8"},
        {{"head_dim"}, "64"},
        {{"vocab_size"}, "120833"},
        {{"intermediate_size"}, "8192"},
        {{"expert_hidden_dim"}, "1536"},
        {{"moe_intermediate_size"}, "768"},
        {{"num_experts"}, "256"},
        {{"num_experts_per_tok"}, "4"},
        {{"num_shared_experts"}, "2"},
        {{"first_k_dense_replace"}, "0"},
        {{"num_nextn_predict_layers"}, "1"},
        {{"bos_token_id"}, "120001"},
        {{"eos_token_id"}, "120026"},
        {{"eod_token_id"}, "120025"},
        {{"rms_norm_eps"}, "0.000001"},
        {{"router_scaling_factor"}, "1.0"},
        {{"rope_parameters", "rope_type"}, "\"linear\""},
        {{"rope_parameters", "rope_theta"}, "10000000"},
        {{"rope_parameters"}, "null"},
        {{"mlp_layer_types"}, "[]"},
        {{"mlp_layer_types"}, "null"},
        {{"quantization_config"}, "{\"quant_method\":\"awq\"}"}};
    std::size_t rejected = 0;
    for (const auto& mutation : changes) {
      auto changed = original;
      auto* member = &changed;
      for (const auto& key : mutation.path)
        member = &(*member)[key];
      *member = j::parse(mutation.replacement);
      bool refused = false;
      try {
        hymemory::ValidateConfig(changed);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      if (!refused)
        throw std::runtime_error(
            "unsupported graph metadata accepted: " + mutation.path.back() +
            " = " + mutation.replacement);
      ++rejected;
    }
    auto changed = original;
    auto types = j::Value::array();
    for (unsigned i = 0; i < 48; ++i)
      types.push_back(i < 2 ? "dense" : "sparse");
    changed["mlp_layer_types"] = std::move(types);
    bool refused = false;
    try {
      hymemory::ValidateConfig(changed);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    if (!refused)
      throw std::runtime_error("wrong dense/sparse layer layout accepted");
    ++rejected;
    std::cout << "{\"status\":\"pass\",\"original_profiles\":1,"
                 "\"unsupported_profiles_rejected\":"
              << rejected << ",\"loader_checks\":" << loader_checks << "}\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
