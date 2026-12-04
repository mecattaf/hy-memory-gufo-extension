#include "hymemory/native_ops.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using hymemory::native::DeviceBuffer;
using Bf16 = std::uint16_t;
float Read(Bf16 value) {
  return std::bit_cast<float>(std::uint32_t(value) << 16);
}
Bf16 Round(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
template<typename T>
DeviceBuffer Upload(const std::vector<T>& values) {
  DeviceBuffer result;
  result.Upload(std::as_bytes(std::span(values)));
  return result;
}
template<typename T>
std::vector<T> Readback(const DeviceBuffer& buffer, std::size_t count) {
  std::vector<T> result(count);
  hymemory::native::Check(hipMemcpy(result.data(), buffer.data(),
                                    count * sizeof(T), hipMemcpyDeviceToHost),
                          "read numerical test output");
  return result;
}
void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
void Routing() {
  constexpr std::size_t experts = 128, top_k = 8;
  std::vector<float> logits(experts), bias(experts);
  for (std::size_t i = 0; i < experts; ++i) {
    logits[i] = float(i) / 64.F - 1.F;
    bias[i] = i < 8 ? 2.F : 0.F;
  }
  const auto input = Upload(logits), correction = Upload(bias);
  DeviceBuffer ids(top_k * 4), weights(top_k * 4);
  hymemory::native::Route(static_cast<const float*>(input.data()),
                          static_cast<const float*>(correction.data()),
                          static_cast<std::uint32_t*>(ids.data()),
                          static_cast<float*>(weights.data()), 1, experts,
                          top_k, 2.826F, nullptr);
  const auto actual_ids = Readback<std::uint32_t>(ids, top_k);
  const auto actual_weights = Readback<float>(weights, top_k);
  float sum = 0.F;
  for (std::size_t i = 0; i < top_k; ++i)
    sum += 1.F / (1.F + std::exp(-logits[top_k - 1 - i]));
  for (std::size_t i = 0; i < top_k; ++i) {
    Require(actual_ids[i] == top_k - 1 - i,
            "bias failed to affect expert selection");
    const auto expected =
        (1.F / (1.F + std::exp(-logits[actual_ids[i]]))) / sum * 2.826F;
    Require(std::abs(actual_weights[i] - expected) < 2e-6F,
            "routing used corrected score as combination weight");
  }
  Require(std::abs(std::accumulate(actual_weights.begin(), actual_weights.end(),
                                   0.F) -
                   2.826F) < 2e-6F,
          "router scaling factor lost");
}
void ExpertAccumulation() {
  const auto terms = Upload(std::vector<Bf16>{Round(0.101F), Round(-0.02F),
                                              Round(0.3F), Round(0.04F)});
  const auto indices = Upload(std::vector<std::uint32_t>{1, 0});
  const auto weights = Upload(std::vector<float>{0.812345F, 0.456789F});
  auto accumulator =
      Upload(std::vector<float>{Read(Round(0.5F)), Read(Round(0.6F)),
                                Read(Round(0.7F)), Read(Round(0.8F))});
  hymemory::native::Accumulate(
      terms.data(), static_cast<const std::uint32_t*>(indices.data()),
      static_cast<const float*>(weights.data()),
      static_cast<float*>(accumulator.data()), 2, 2, true, nullptr);
  const auto actual = Readback<float>(accumulator, 4);
  const std::vector<float> source{0.101F, -0.02F, 0.3F, 0.04F};
  const std::vector<float> old{0.5F, 0.6F, 0.7F, 0.8F};
  for (std::size_t i = 0; i < 4; ++i) {
    const auto row = i / 2, target = (1 - row) * 2 + i % 2;
    const auto term =
        Read(Round(Read(Round(source[i])) * (row ? 0.456789F : 0.812345F)));
    const auto expected = Read(Round(Read(Round(old[target])) + term));
    Require(actual[target] == expected,
            "expert weighted BF16 accumulation mismatch");
  }
}
void EagerAttention(std::span<const Bf16> golden = {}) {
  constexpr std::size_t rows = 3, heads = 4, kv_heads = 2, dim = 128;
  std::vector<Bf16> q(rows * heads * dim), k(rows * kv_heads * dim),
      v(k.size());
  for (std::size_t i = 0; i < q.size(); ++i)
    q[i] = Round(float(int(i % 23) - 11) / 16.F);
  for (std::size_t i = 0; i < k.size(); ++i) {
    k[i] =
        Round(float(int((golden.empty() ? i % (kv_heads * dim) : i) % 19) - 9) /
              16.F);
    // The analytic case avoids exact cancellation in vendor BMM; the frozen
    // original Torch case below includes signed values and cancellation.
    v[i] = golden.empty() ? Round(float(1 + (i / (kv_heads * dim)) * 4 +
                                        (i / dim) % kv_heads + (i % dim) % 3))
                          : Round(float(int(i % 17) - 8) / 16.F);
  }
  const auto qgpu = Upload(q), kgpu = Upload(k), vgpu = Upload(v);
  DeviceBuffer output(q.size() * sizeof(Bf16));
  hymemory::native::Blas blas;
  const float scale = 1.F / std::sqrt(float(dim));
  blas.Attention(qgpu.data(), kgpu.data(), vgpu.data(), output.data(), rows,
                 rows, heads, kv_heads, dim, scale, true, 0, nullptr);
  const auto actual = Readback<Bf16>(output, q.size());
  if (!golden.empty()) {
    Require(golden.size() == actual.size(),
            "incorrect frozen attention dimensions");
    Require(std::equal(actual.begin(), actual.end(), golden.begin()),
            "native attention differs from the frozen original Torch bytes");
    return;
  }
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t head = 0; head < heads; ++head) {
      std::vector<float> scores(row + 1);
      for (std::size_t key = 0; key <= row; ++key) {
        float dot = 0.F;
        for (std::size_t d = 0; d < dim; ++d)
          dot +=
              Read(q[(row * heads + head) * dim + d]) *
              Read(k[(key * kv_heads + head / (heads / kv_heads)) * dim + d]);
        scores[key] = Read(Round(Read(Round(dot)) * scale));
      }
      const auto maximum = *std::max_element(scores.begin(), scores.end());
      float denominator = 0.F;
      for (auto score : scores)
        denominator += std::exp(score - maximum);
      for (auto& score : scores)
        score = Read(Round(std::exp(score - maximum) / denominator));
      for (std::size_t d = 0; d < dim; ++d) {
        float expected = 0.F;
        for (std::size_t key = 0; key <= row; ++key)
          expected +=
              scores[key] *
              Read(v[(key * kv_heads + head / (heads / kv_heads)) * dim + d]);
        // The analytic oracle checks numerical values exactly; vendor BLAS
        // may choose a different sign for an exactly cancelled zero. Frozen
        // Transformers captures separately check the complete output bytes.
        if (Read(actual[(row * heads + head) * dim + d]) !=
            Read(Round(expected)))
          throw std::runtime_error(
              "eager BF16 causal GQA attention mismatch at row=" +
              std::to_string(row) + " head=" + std::to_string(head) +
              " dimension=" + std::to_string(d) + " actual=" +
              std::to_string(Read(actual[(row * heads + head) * dim + d])) +
              " expected=" + std::to_string(Read(Round(expected))) +
              " actual_bf16_word=" +
              std::to_string(actual[(row * heads + head) * dim + d]) +
              " expected_bf16_word=" + std::to_string(Round(expected)));
      }
    }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument(
          "expected pinned Torch attention fixture path");
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != 3 * 4 * 128 * 2)
      throw std::runtime_error("invalid pinned Torch attention fixture");
    file.seekg(0);
    std::vector<Bf16> golden(3 * 4 * 128);
    file.read(reinterpret_cast<char*>(golden.data()),
              static_cast<std::streamsize>(golden.size() * sizeof(Bf16)));
    if (!file)
      throw std::runtime_error("cannot read pinned Torch attention fixture");
    Routing();
    ExpertAccumulation();
    EagerAttention(golden);
    std::cout << "frozen original Torch attention matches exactly\n";
    EagerAttention();
    std::cout << "routing, weighted BF16 accumulation, analytic causal GQA, "
                 "and frozen Torch attention passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
