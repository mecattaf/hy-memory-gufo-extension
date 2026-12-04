// Adapted and modified for Tencent HYV3 from the Apache-2.0 Granite extension.
// See UPSTREAM.md for provenance.
#pragma once

#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "tensor.hpp"

namespace hymemory {

// Metadata discovery never opens a GPU or reads tensor payloads.
gufo::json::Value ReadJson(const std::filesystem::path& path);
void ValidateConfig(const gufo::json::Value& config);
bool ProbeModel(std::string_view directory);

class ModelFiles {
public:
  explicit ModelFiles(std::filesystem::path directory);
  ModelFiles(const ModelFiles&) = delete;
  ModelFiles& operator=(const ModelFiles&) = delete;

  TensorView Find(std::string_view name) const;
  bool Contains(std::string_view name) const;
  TensorLookup Lookup() const;
  // Borrowed mapped-file regions for Gufo's native bounded weight uploader.
  // ModelFiles must outlive the upload; tensor bytes are not touched here.
  std::vector<gufo::core::GgufMappedRegion> WeightUploadRegions() const;
  // Content identity includes all weights, processor/tokenizer and templates.
  // It is computed on the inference host, never in the cheap discovery probe.
  const std::string& Identity() const;
  const gufo::json::Value& config() const { return config_; }
  const std::filesystem::path& directory() const { return directory_; }

private:
  struct Shard {
    std::filesystem::path path;
    gufo::platform::ReadOnlyMappedFile mapping;
    gufo::safetensors::Header header;
  };
  struct Location {
    std::size_t shard;
    std::size_t tensor;
  };
  std::filesystem::path directory_;
  gufo::json::Value config_;
  std::vector<Shard> shards_;
  std::map<std::string, Location, std::less<>> tensors_;
  mutable std::once_flag identity_once_;
  mutable std::string identity_;
};

}  // namespace hymemory
