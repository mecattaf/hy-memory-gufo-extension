// Raw native forward capture for an independently produced input-ID vector.
// Every output directory is immutable: an existing directory is refused.
#include <hip/hip_runtime.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "hymemory/model_files.hpp"
#include "hymemory/native_ops.hpp"
#include "hymemory/text.hpp"

namespace {
namespace j = gufo::json;
namespace n = hymemory::native;
double Seconds(std::chrono::steady_clock::time_point begin) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
      .count();
}
void Dump(const std::filesystem::path& path, const void* values,
          std::size_t count, std::size_t element_size, hipStream_t stream) {
  std::vector<std::byte> bytes(count * element_size);
  n::Check(hipMemcpyAsync(bytes.data(), values, bytes.size(),
                          hipMemcpyDeviceToHost, stream),
           "read native reference stage");
  n::Check(hipStreamSynchronize(stream), "complete native reference stage");
  std::ofstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot create native stage file");
  file.write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  if (!file)
    throw std::runtime_error("cannot finish native stage file");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr
        << "usage: hymemory_eval_probe MODEL_DIR INPUT_IDS_JSON OUTPUT_DIR\n"
        << "Input: array of IDs or object {input_ids, layer_limit?, "
           "capture_stages?}.\n";
    return 2;
  }
  const std::filesystem::path directory(argv[3]);
  auto report = j::Value::object();
  report["schema"] = "hymemory.native-forward.v1";
  report["status"] = "running";
  bool created = false;
  const auto save = [&] {
    std::ofstream file(directory / "report.json");
    if (!file)
      throw std::runtime_error("cannot create native forward report");
    file << report.dump() << '\n';
  };
  try {
    if (std::filesystem::exists(directory))
      throw std::invalid_argument("refusing existing native output directory");
    const auto request = hymemory::ReadJson(argv[2]);
    const auto* ids = request.is_array() ? &request : request.find("input_ids");
    if (!ids || !ids->is_array() || ids->items().empty())
      throw std::invalid_argument("input_ids must be a nonempty array");
    hymemory::TextConfig config;
    if (request.is_object())
      config.layers = request.member_size("layer_limit", config.layers);
    const bool capture_stages = request.find("capture_stages") &&
                                request.find("capture_stages")->as_bool();
    const bool all_logits =
        !request.find("all_logits") || request.find("all_logits")->as_bool();
    if (!config.layers || config.layers > 48 || ids->items().size() > 16384)
      throw std::invalid_argument("probe dimensions exceed released model");
    std::vector<std::uint32_t> tokens;
    for (const auto& id : ids->items()) {
      const auto value = id.as_size(std::numeric_limits<std::size_t>::max());
      if (!id.is_number() || id.as_double() != static_cast<double>(value) ||
          value >= config.vocabulary)
        throw std::invalid_argument("invalid probe token ID");
      tokens.push_back(static_cast<std::uint32_t>(value));
    }
    std::filesystem::create_directories(directory);
    created = true;
    report["input_ids"] = *ids;
    report["layers"] = static_cast<unsigned long long>(config.layers);
    report["weights_dtype"] = "BF16; expert selection bias FP32";
    report["arithmetic"] =
        "corrected Transformers eager BF16; FP32 router and softmax";
    report["capture_stages"] = capture_stages;
    report["all_logits"] = all_logits;
    save();
    const auto load_begin = std::chrono::steady_clock::now();
    hymemory::ModelFiles files(argv[1]);
    hymemory::TextDecoder decoder(files.Lookup(), config);
    report["seconds_load"] = Seconds(load_begin);
    report["resident_bytes"] =
        static_cast<unsigned long long>(decoder.ResidentBytes());
    n::DeviceBuffer device_tokens;
    device_tokens.Upload(std::as_bytes(std::span(tokens)));
    const auto capacity = tokens.size();
    const auto kv_bytes = capacity * config.key_heads * config.head_dim * 2;
    std::vector<n::DeviceBuffer> keys, values;
    std::vector<hymemory::LayerKv> cache;
    keys.reserve(config.layers);
    values.reserve(config.layers);
    for (std::size_t i = 0; i < config.layers; ++i) {
      keys.emplace_back(kv_bytes);
      values.emplace_back(kv_bytes);
      cache.push_back({keys.back().data(), values.back().data()});
    }
    const auto begin = std::chrono::steady_clock::now();
    const auto* embeddings =
        decoder.Embed(static_cast<const std::uint32_t*>(device_tokens.data()),
                      capacity, false, nullptr);
    Dump(directory / "text.embedding.bf16", embeddings,
         capacity * config.hidden, 2, nullptr);
    auto stages = j::Value::array();
    const auto observer = [&](std::string_view stage, const void* data,
                              std::size_t rows, std::size_t width,
                              hymemory::ObservationDtype dtype) {
      const std::string name(stage);
      if (!capture_stages && name != "text.final" &&
          (name.starts_with("text.block.") &&
           name.find('.', 11) != std::string::npos))
        return;
      auto item = j::Value::object();
      item["name"] = name;
      const auto suffix = dtype == hymemory::ObservationDtype::kBf16 ? ".bf16"
                          : dtype == hymemory::ObservationDtype::kFloat32
                              ? ".f32"
                              : ".u32";
      item["dtype"] = dtype == hymemory::ObservationDtype::kBf16      ? "BF16"
                      : dtype == hymemory::ObservationDtype::kFloat32 ? "F32"
                                                                      : "U32";
      item["file"] = name + suffix;
      if (name.ends_with(".attention.scores") ||
          name.ends_with(".attention.probabilities")) {
        const auto key_rows = width / config.query_heads;
        std::vector<std::uint16_t> token_major(rows * width),
            head_major(rows * width);
        n::Check(hipMemcpy(token_major.data(), data, token_major.size() * 2,
                           hipMemcpyDeviceToHost),
                 "read attention diagnostic");
        for (std::size_t row = 0; row < rows; ++row)
          for (std::size_t head = 0; head < config.query_heads; ++head)
            for (std::size_t key = 0; key < key_rows; ++key)
              head_major[(head * rows + row) * key_rows + key] =
                  token_major[(row * config.query_heads + head) * key_rows +
                              key];
        std::ofstream file(directory / (name + ".bf16"), std::ios::binary);
        file.write(reinterpret_cast<const char*>(head_major.data()),
                   static_cast<std::streamsize>(head_major.size() * 2));
        if (!file)
          throw std::runtime_error("cannot write attention diagnostic");
        item["rows"] =
            static_cast<unsigned long long>(rows * config.query_heads);
        item["width"] = static_cast<unsigned long long>(key_rows);
        item["layout"] =
            "head-major H,Q,K; lossless permutation from native Q,H,K";
      } else {
        item["rows"] = static_cast<unsigned long long>(rows);
        item["width"] = static_cast<unsigned long long>(width);
        Dump(directory / (name + suffix), data, rows * width,
             dtype == hymemory::ObservationDtype::kBf16 ? 2 : 4, nullptr);
      }
      stages.push_back(std::move(item));
    };
    const auto result =
        decoder.Forward(embeddings, capacity, 0, {cache, capacity}, all_logits,
                        nullptr, {}, observer);
    Dump(directory / "text.logits.f32", result.logits,
         result.logit_rows * config.vocabulary, 4, nullptr);
    report["seconds_forward_with_capture"] = Seconds(begin);
    report["scratch_bytes"] =
        static_cast<unsigned long long>(decoder.ScratchBytes());
    report["stages"] = std::move(stages);
    report["logits_rows"] = static_cast<unsigned long long>(result.logit_rows);
    report["logits_width"] = static_cast<unsigned long long>(config.vocabulary);
    report["status"] = "passed";
    save();
    std::cout << (directory / "report.json") << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    if (created) {
      report["status"] = "failed";
      report["error"] = error.what();
      save();
    }
    return 1;
  }
}
