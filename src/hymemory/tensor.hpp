#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/safetensors.hpp>
#include <span>
#include <string_view>
#include <vector>

namespace hymemory {

// Borrowed immutable payload. The model's TensorSource owns its mappings for
// longer than every consumer of this view, including asynchronous uploads.
struct TensorView {
  gufo::safetensors::Dtype dtype{};
  std::vector<std::uint64_t> shape;
  std::span<const std::byte> bytes;
};

// A missing name throws; dimensions and types are checked by each consumer.
using TensorLookup = std::function<TensorView(std::string_view)>;

}  // namespace hymemory
