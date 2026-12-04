// Raw native forward capture for an independently produced input-ID vector.
// Every output directory is immutable: an existing directory is refused.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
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
           "capture_stages?, all_logits?, capture_query_rows?, "
           "capture_full_stages?, decode_prefix_ids?}.\n";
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
    std::vector<std::uint32_t> decode_prefix;
    if (const auto* prefix = request.find("decode_prefix_ids")) {
      if (!prefix->is_array() || prefix->items().empty())
        throw std::invalid_argument(
            "decode_prefix_ids must be a nonempty array");
      for (const auto& entry : prefix->items()) {
        const auto token =
            entry.as_size(std::numeric_limits<std::size_t>::max());
        if (!entry.is_number() ||
            entry.as_double() != static_cast<double>(token) ||
            token >= config.vocabulary)
          throw std::invalid_argument("invalid forced decode token ID");
        decode_prefix.push_back(static_cast<std::uint32_t>(token));
      }
      if (tokens.size() + decode_prefix.size() > 16384)
        throw std::invalid_argument("forced context exceeds probe capacity");
    }
    const auto capture_rows = decode_prefix.empty() ? tokens.size() : 1;
    std::vector<std::size_t> capture_query_rows;
    if (const auto* selected_rows = request.find("capture_query_rows")) {
      if (!selected_rows->is_array())
        throw std::invalid_argument("capture_query_rows must be an array");
      for (const auto& entry : selected_rows->items()) {
        const auto row = entry.as_size(std::numeric_limits<std::size_t>::max());
        if (row >= capture_rows ||
            entry.as_double() != static_cast<double>(row) ||
            std::find(capture_query_rows.begin(), capture_query_rows.end(),
                      row) != capture_query_rows.end())
          throw std::invalid_argument("invalid or duplicate capture query row");
        capture_query_rows.push_back(row);
      }
      report["capture_query_rows"] = *selected_rows;
    }
    std::vector<std::string> capture_full_stages;
    if (const auto* full_stages = request.find("capture_full_stages")) {
      if (!full_stages->is_array())
        throw std::invalid_argument("capture_full_stages must be an array");
      for (const auto& entry : full_stages->items()) {
        if (!entry.is_string() || entry.str().empty() ||
            std::find(capture_full_stages.begin(), capture_full_stages.end(),
                      entry.str()) != capture_full_stages.end())
          throw std::invalid_argument("invalid or duplicate full stage name");
        capture_full_stages.push_back(entry.str());
      }
      report["capture_full_stages"] = *full_stages;
    }
    std::filesystem::create_directories(directory);
    created = true;
    report["input_ids"] = *ids;
    if (!decode_prefix.empty()) {
      report["prompt_input_ids"] = *ids;
      report["decode_prefix_ids"] = *request.find("decode_prefix_ids");
      auto captured_ids = j::Value::array();
      captured_ids.push_back(
          static_cast<unsigned long long>(decode_prefix.back()));
      report["input_ids"] = std::move(captured_ids);
      report["start_position"] = static_cast<unsigned long long>(
          tokens.size() + decode_prefix.size() - 1);
      report["forced_warm_forward_count"] =
          static_cast<unsigned long long>(decode_prefix.size());
    }
    report["layers"] = static_cast<unsigned long long>(config.layers);
    report["weights_dtype"] = "BF16; expert selection bias FP32";
    report["arithmetic"] =
        "corrected Transformers eager BF16; FP32 router and softmax";
    report["capture_stages"] = capture_stages;
    report["all_logits"] = all_logits;
    save();
    const auto load_begin = std::chrono::steady_clock::now();
    hymemory::ModelFiles files(argv[1]);
    hymemory::TextDecoder decoder(files.Lookup(), config,
                                  files.WeightUploadRegions());
    report["seconds_load"] = Seconds(load_begin);
    report["resident_bytes"] =
        static_cast<unsigned long long>(decoder.ResidentBytes());
    n::DeviceBuffer device_tokens;
    device_tokens.Upload(std::as_bytes(std::span(tokens)));
    const auto capacity = tokens.size() + decode_prefix.size();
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
    const void* embeddings =
        decoder.Embed(static_cast<const std::uint32_t*>(device_tokens.data()),
                      tokens.size(), false, nullptr);
    std::size_t start = 0;
    if (!decode_prefix.empty()) {
      (void)decoder.Forward(embeddings, tokens.size(), 0, {cache, capacity},
                            false, nullptr);
      for (std::size_t i = 0; i < decode_prefix.size(); ++i) {
        device_tokens.Upload(std::as_bytes(std::span(&decode_prefix[i], 1)));
        embeddings = decoder.Embed(
            static_cast<const std::uint32_t*>(device_tokens.data()), 1, false,
            nullptr);
        start = tokens.size() + i;
        if (i + 1 < decode_prefix.size())
          (void)decoder.Forward(embeddings, 1, start, {cache, capacity}, false,
                                nullptr);
      }
    }
    Dump(directory / "text.embedding.bf16", embeddings,
         capture_rows * config.hidden, 2, nullptr);
    auto stages = j::Value::array();
    const auto observer = [&](std::string_view stage, const void* data,
                              std::size_t rows, std::size_t width,
                              hymemory::ObservationDtype dtype) {
      const std::string name(stage);
      const bool inner = name.starts_with("text.block.") &&
                         name.find('.', 11) != std::string::npos;
      if (!capture_stages && inner)
        return;
      const bool attention = name.ends_with(".attention.scores") ||
                             name.ends_with(".attention.probabilities");
      const bool cached =
          name.ends_with(".key.cached") || name.ends_with(".value.cached");
      const bool selected =
          inner && !cached && !capture_query_rows.empty() &&
          std::find(capture_full_stages.begin(), capture_full_stages.end(),
                    name) == capture_full_stages.end();
      if (selected && rows != capture_rows)
        throw std::runtime_error(
            "query-row selection requires token-major observations");
      const auto element_bytes =
          dtype == hymemory::ObservationDtype::kBf16 ? 2 : 4;
      const auto saved_rows = selected ? capture_query_rows.size() : rows;
      std::vector<std::byte> bytes(saved_rows * width * element_bytes);
      if (selected) {
        for (std::size_t i = 0; i < saved_rows; ++i)
          n::Check(hipMemcpyAsync(
                       bytes.data() + i * width * element_bytes,
                       static_cast<const std::byte*>(data) +
                           capture_query_rows[i] * width * element_bytes,
                       width * element_bytes, hipMemcpyDeviceToHost, nullptr),
                   "read selected native stage row");
      } else {
        n::Check(hipMemcpyAsync(bytes.data(), data, bytes.size(),
                                hipMemcpyDeviceToHost, nullptr),
                 "read native stage");
      }
      n::Check(hipStreamSynchronize(nullptr), "complete native stage read");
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
      if (selected) {
        item["original_query_rows"] = static_cast<unsigned long long>(rows);
        item["selected_query_rows"] = *request.find("capture_query_rows");
      }
      if (attention) {
        if (dtype != hymemory::ObservationDtype::kBf16 ||
            width % config.query_heads)
          throw std::runtime_error("invalid attention observation geometry");
        const auto keys = width / config.query_heads;
        std::vector<std::byte> head_major(bytes.size());
        for (std::size_t row = 0; row < saved_rows; ++row)
          for (std::size_t head = 0; head < config.query_heads; ++head)
            std::memcpy(head_major.data() +
                            (head * saved_rows + row) * keys * element_bytes,
                        bytes.data() + (row * config.query_heads + head) *
                                           keys * element_bytes,
                        keys * element_bytes);
        bytes.swap(head_major);
        item["rows"] =
            static_cast<unsigned long long>(saved_rows * config.query_heads);
        item["width"] = static_cast<unsigned long long>(keys);
        item["layout"] =
            "head-major H,Q,K; lossless permutation from native Q,H,K";
      } else {
        item["rows"] = static_cast<unsigned long long>(saved_rows);
        item["width"] = static_cast<unsigned long long>(width);
      }
      std::ofstream file(directory / (name + suffix), std::ios::binary);
      file.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
      if (!file)
        throw std::runtime_error("cannot write native diagnostic stage");
      stages.push_back(std::move(item));
    };
    const auto result =
        decoder.Forward(embeddings, capture_rows, start, {cache, capacity},
                        all_logits, nullptr, {}, observer);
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
