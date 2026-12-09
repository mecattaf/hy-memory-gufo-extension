// BF16 primitives adapted from mecattaf/granite-gufo-extension.
// PyTorch reduction ordering adaptations retain their upstream BSD license.
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "launch_geometry.hpp"
#include "native_ops.hpp"
#include "released_rope.hpp"

namespace hymemory::native {
namespace {
constexpr unsigned kThreads = 256;
constexpr unsigned kWave = 32;
using Bf16 = std::uint16_t;

__device__ float Read(Bf16 value) {
  return __uint_as_float(static_cast<unsigned>(value) << 16);
}
__device__ Bf16 Round(float value) {
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<Bf16>((bits >> 16) | 0x40U);
  return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
__device__ float Rounded(float value) {
  return Read(Round(value));
}

__device__ float Reduce(float value, float* shared, bool maximum = false) {
  for (unsigned offset = kWave / 2; offset; offset /= 2) {
    const float other = __shfl_xor(value, offset, kWave);
    value = maximum ? fmaxf(value, other) : value + other;
  }
  __syncthreads();
  if (threadIdx.x % kWave == 0)
    shared[threadIdx.x / kWave] = value;
  __syncthreads();
  float result = maximum ? -INFINITY : 0.F;
  for (unsigned i = 0; i < blockDim.x / kWave; ++i)
    result = maximum ? fmaxf(result, shared[i]) : result + shared[i];
  return result;
}

__global__ void ConvertKernel(const float* input, Bf16* output,
                              std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = Round(input[i]);
}
__global__ void ConvertKernel(const Bf16* input, float* output,
                              std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = Read(input[i]);
}
__global__ void ScaleKernel(const Bf16* input, Bf16* output, std::size_t count,
                            float scale) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = Round(Read(input[i]) * scale);
}
__global__ void AddKernel(const Bf16* left, const Bf16* right, Bf16* output,
                          std::size_t count, float scale) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = Round(Read(left[i]) + Rounded(Read(right[i]) * scale));
}
__global__ void BiasKernel(Bf16* values, const Bf16* bias, std::size_t count,
                           std::size_t width) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    values[i] = Round(Read(values[i]) + Read(bias[i % width]));
}
__global__ void NormKernel(const Bf16* input, const Bf16* weight,
                           const Bf16* bias, Bf16* output, std::size_t width,
                           float epsilon, bool rms) {
  __shared__ float shared[kThreads / kWave];
  const std::size_t offset = std::size_t(blockIdx.x) * width;
  float sum = 0.F;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    sum += Read(input[offset + i]);
  const float mean = rms ? 0.F : Reduce(sum, shared) / float(width);
  float squares = 0.F;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float centered = Read(input[offset + i]) - mean;
    squares = fmaf(centered, centered, squares);
  }
  const float inverse =
      rsqrtf(Reduce(squares, shared) / float(width) + epsilon);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    float normalized = (Read(input[offset + i]) - mean) * inverse;
    if (rms)
      normalized = Rounded(normalized);
    const float value = normalized * Read(weight[i]);
    output[offset + i] = Round(bias ? value + Read(bias[i]) : value);
  }
}

// Match Torch a8ec1f47c5b233927bf23f5cd8f68db3475af226 FP32
// pow(2).mean(-1), as used by HyMemory.
// Reduce.cuh vectorizes four contiguous FP32 squares into independent
// accumulators, then combines shared halves and ROCm shuffle-down lanes.
// Its block width depends on the number of output rows. The square of a
// normal BF16 value is exactly representable in FP32, so no square buffer
// is needed. The PyTorch BSD notice is retained in third_party/.
__global__ void HyMemoryRmsKernel(const Bf16* input, const Bf16* weight,
                                  Bf16* output, std::size_t rows,
                                  std::size_t width, float factor,
                                  float epsilon) {
  __shared__ float shared[512];
  const auto x = threadIdx.x;
  const auto row = std::size_t(blockIdx.x) * blockDim.y + threadIdx.y;
  const auto base = threadIdx.y * blockDim.x;
  float values[4] = {0.F, 0.F, 0.F, 0.F};
  if (row < rows) {
    for (std::size_t vector = x; vector < width / 4; vector += blockDim.x) {
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const float value = Read(input[row * width + vector * 4 + j]);
        const float square = value * value;
        values[j] += square;
      }
    }
  }
  float sum = values[0];
#pragma unroll
  for (unsigned j = 1; j < 4; ++j)
    sum += values[j];
  shared[base + x] = sum;
  for (unsigned offset = blockDim.x / 2; offset >= kWave; offset /= 2) {
    __syncthreads();
    if (x < offset) {
      sum += shared[base + x + offset];
      shared[base + x] = sum;
    }
  }
  __syncthreads();
  for (unsigned offset = 1; offset < kWave; offset *= 2)
    sum += __shfl_down(sum, offset, kWave);
  if (x == 0) {
    // Torch stores mean and epsilon addition as separate FP32 tensors.
    const volatile float variance = sum * factor;
    const volatile float stabilized = variance + epsilon;
    // UnaryOpsKernel uses global ::rsqrt(v): on the pinned HIP toolchain
    // this promotes float to the FP64 overload, then rounds back to FP32.
    // rsqrtf differs by one FP32 ULP on real document residuals.
    shared[base] = static_cast<float>(::rsqrt(static_cast<double>(stabilized)));
  }
  __syncthreads();
  const float inverse = shared[base];
  if (row < rows)
    for (std::size_t i = x; i < width; i += blockDim.x)
      output[row * width + i] = Round(
          Rounded(Read(input[row * width + i]) * inverse) * Read(weight[i]));
}

// Match the teacher's vectorized Welford reduction, including its vector and
// warp ordering. Adapted from PyTorch's layer_norm_kernel.cu at a8ec1f47;
// its BSD license is retained under third_party/pytorch-LICENSE.
struct Moments {
  float mean = 0.F;
  float variance_sum = 0.F;
  float count = 0.F;
};
__device__ Moments Combine(Moments b, Moments a) {
  const float delta = b.mean - a.mean;
  const float count = a.count + b.count;
  if (count == 0.F)
    return {};
  // The pinned ROCm teacher enables USE_LAYERNORM_FAST_RECIPROCAL; on
  // gfx1151 that is the hardware reciprocal, not correctly rounded fdiv.
  const float reciprocal = __builtin_amdgcn_rcpf(count);
  const float na = a.count * reciprocal;
  const float nb = b.count * reciprocal;
  return {na * a.mean + nb * b.mean,
          a.variance_sum + b.variance_sum + delta * delta * a.count * nb,
          count};
}
__global__ void VectorNormKernel(const Bf16* input, const Bf16* weight,
                                 const Bf16* bias, Bf16* output,
                                 std::size_t width, float epsilon) {
  __shared__ float shared[12];
  const auto row = std::size_t(blockIdx.x) * width;
  const unsigned thread = threadIdx.x + threadIdx.y * blockDim.x;
  Moments statistics;
  for (std::size_t vector = thread; vector < width / 4;
       vector += blockDim.x * blockDim.y) {
    for (unsigned element = 0; element < 4; ++element) {
      const float value = Read(input[row + vector * 4 + element]);
      const float delta = value - statistics.mean;
      const float count = statistics.count + 1.F;
      const float mean = statistics.mean + delta * __builtin_amdgcn_rcpf(count);
      statistics = {mean, statistics.variance_sum + delta * (value - mean),
                    count};
    }
  }
  for (unsigned offset = kWave / 2; offset; offset /= 2) {
    const Moments other{__shfl_down(statistics.mean, offset, kWave),
                        __shfl_down(statistics.variance_sum, offset, kWave),
                        __shfl_down(statistics.count, offset, kWave)};
    statistics = Combine(statistics, other);
  }
  for (unsigned offset = blockDim.y / 2; offset; offset /= 2) {
    if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2 * offset) {
      const auto y = threadIdx.y - offset;
      shared[2 * y] = statistics.mean;
      shared[2 * y + 1] = statistics.variance_sum;
      shared[blockDim.y + y] = statistics.count;
    }
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y < offset)
      statistics = Combine(
          statistics, {shared[2 * threadIdx.y], shared[2 * threadIdx.y + 1],
                       shared[blockDim.y + threadIdx.y]});
    __syncthreads();
  }
  if (thread == 0) {
    shared[0] = statistics.mean;
    shared[1] = statistics.variance_sum / float(width);
  }
  __syncthreads();
  const float inverse = rsqrtf(shared[1] + epsilon);
  for (std::size_t vector = thread; vector < width / 4;
       vector += blockDim.x * blockDim.y)
    for (unsigned element = 0; element < 4; ++element) {
      const auto i = vector * 4 + element;
      output[row + i] = Round(
          Read(weight[i]) * (inverse * (Read(input[row + i]) - shared[0])) +
          (bias ? Read(bias[i]) : 0.F));
    }
}
__global__ void GeluKernel(const Bf16* input, Bf16* output, std::size_t count,
                           bool approximation) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float x = Read(input[i]);
  const float value =
      approximation
          ? .5F * x *
                (1.F + tanhf(.7978845608028654F * (x + .044715F * x * x * x)))
          : .5F * x * (1.F + erff(x * .7071067811865475F));
  output[i] = Round(value);
}
__global__ void SwiGluKernel(const Bf16* gate, const Bf16* up, Bf16* output,
                             std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float x = Read(gate[i]);
    output[i] = Round(Rounded(x / (1.F + expf(-x))) * Read(up[i]));
  }
}
__global__ void EmbeddingKernel(const Bf16* table, const std::uint32_t* tokens,
                                Bf16* output, std::size_t width, float scale) {
  const std::size_t row = blockIdx.x;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    output[row * width + i] =
        Round(Read(table[std::size_t(tokens[row]) * width + i]) * scale);
}
__global__ void PackedSwiGluKernel(const Bf16* packed, Bf16* output,
                                   std::size_t count, std::size_t width) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto offset = (i / width) * width * 2 + i % width;
    const float x = Read(packed[offset]);
    output[i] =
        Round(Rounded(x / (1.F + expf(-x))) * Read(packed[offset + width]));
  }
}
__global__ void RopeKernel(Bf16* query, Bf16* key, std::size_t query_heads,
                           std::size_t key_heads, std::size_t dimension,
                           std::size_t start,
                           const float* inverse_frequencies) {
  const std::size_t row = blockIdx.x;
  const std::size_t head = blockIdx.y;
  const std::size_t i = threadIdx.x;
  if (i >= dimension / 2)
    return;
  const float angle = float(start + row) * inverse_frequencies[i];
  const float cosine = Rounded(cosf(angle));
  const float sine = Rounded(sinf(angle));
  Bf16* values = head < query_heads
                     ? query + (row * query_heads + head) * dimension
                     : key + (row * key_heads + head - query_heads) * dimension;
  const float x = Read(values[i]);
  const float y = Read(values[i + dimension / 2]);
  values[i] = Round(Rounded(x * cosine) + Rounded(-y * sine));
  values[i + dimension / 2] = Round(Rounded(y * cosine) + Rounded(x * sine));
}
__global__ void ArgmaxKernel(const float* logits, std::uint32_t* output,
                             std::size_t vocabulary) {
  __shared__ float maxima[kThreads];
  __shared__ std::uint32_t indices[kThreads];
  const float* row = logits + std::size_t(blockIdx.x) * vocabulary;
  float best = -INFINITY;
  std::uint32_t index = UINT32_MAX;
  for (std::size_t i = threadIdx.x; i < vocabulary; i += blockDim.x) {
    const float value = row[i];
    if (isfinite(value) && (value > best || (value == best && i < index))) {
      best = value;
      index = static_cast<std::uint32_t>(i);
    }
  }
  maxima[threadIdx.x] = best;
  indices[threadIdx.x] = index;
  __syncthreads();
  for (unsigned width = blockDim.x / 2; width; width /= 2) {
    if (threadIdx.x < width) {
      const auto other = threadIdx.x + width;
      if (maxima[other] > maxima[threadIdx.x] ||
          (maxima[other] == maxima[threadIdx.x] &&
           indices[other] < indices[threadIdx.x])) {
        maxima[threadIdx.x] = maxima[other];
        indices[threadIdx.x] = indices[other];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0)
    output[blockIdx.x] = indices[0];
}

__global__ void EagerScaleMaskKernel(Bf16* scores, std::size_t count,
                                     std::size_t keys, std::size_t heads,
                                     float scale, bool causal,
                                     std::size_t start) {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const auto i = block * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto query_row = i / keys / heads;
    const auto key_row = i % keys;
    scores[i] = causal && key_row > start + query_row
                    ? static_cast<Bf16>(0xff7fU)
                    : Round(Read(scores[i]) * scale);
  }
}

// For one-query PV, match the pinned Torch repeat_kv().contiguous() layout.
// Probability and output rows already have the same head-major byte order.
__global__ void RepeatValueHeadsKernel(const Bf16* input, Bf16* output,
                                       std::size_t count, std::size_t keys,
                                       std::size_t heads, std::size_t key_heads,
                                       std::size_t dimension) {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const auto i = block * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto d = i % dimension;
    const auto key = (i / dimension) % keys;
    const auto head = i / dimension / keys;
    const auto kv_head = head / (heads / key_heads);
    output[i] = input[(key * key_heads + kv_head) * dimension + d];
  }
}

// Match the pinned Torch ROCm SoftMax.cu fast kernels for K > 2048.
// They use 512 threads, ILP=4, __expf, shuffle-down block reductions,
// and an inverse-sum multiplication epilogue. The BSD notice is retained.
template<bool Maximum>
__device__ float TorchSoftmaxBlockReduce(float value, float* shared) {
  constexpr float lowest = -3.4028234663852886e38F;
  for (unsigned offset = kWave / 2; offset; offset /= 2) {
    const float other = __shfl_down(value, offset, kWave);
    if constexpr (Maximum)
      value = value > other ? value : other;
    else
      value += other;
  }
  __syncthreads();
  const auto lane = threadIdx.x % kWave;
  const auto warp = threadIdx.x / kWave;
  if (lane == 0)
    shared[warp] = value;
  __syncthreads();
  value = threadIdx.x < blockDim.x / kWave ? shared[lane]
                                           : (Maximum ? lowest : 0.F);
  if (warp == 0) {
    for (unsigned offset = kWave / 2; offset; offset /= 2) {
      const float other = __shfl_down(value, offset, kWave);
      if constexpr (Maximum)
        value = value > other ? value : other;
      else
        value += other;
    }
  }
  if (threadIdx.x == 0)
    shared[0] = value;
  __syncthreads();
  return shared[0];
}

template<bool Exponentiate>
__device__ float TorchSoftmaxCombine(float accumulator, Bf16 raw,
                                     float maximum) {
  const float value = Read(raw);
  if constexpr (Exponentiate)
    return accumulator + __expf(value - maximum);
  else
    return accumulator > value ? accumulator : value;
}

template<bool Exponentiate>
__device__ float TorchSoftmaxIlpReduce(const Bf16* row, std::size_t keys,
                                       std::size_t shift, float maximum) {
  float accumulator = Exponentiate ? 0.F : -3.4028234663852886e38F;
  if (keys % 4 == 0) {
    // Pinned ROCm dispatches aligned widths to ForwardGmem, which keeps
    // the final partial block in four-element vectors. ForwardFast instead
    // assigns its tail one scalar per thread; those reduction orders differ.
    for (std::size_t vector = threadIdx.x; vector * 4 < keys;
         vector += blockDim.x) {
#pragma unroll
      for (unsigned i = 0; i < 4; ++i)
        accumulator = TorchSoftmaxCombine<Exponentiate>(
            accumulator, row[vector * 4 + i], maximum);
    }
    return accumulator;
  }
  std::size_t size = keys, base = 0;
  if (shift) {
    if (threadIdx.x >= shift)
      accumulator = TorchSoftmaxCombine<Exponentiate>(
          accumulator, row[threadIdx.x - shift], maximum);
    base = blockDim.x - shift;
    size = keys + shift - blockDim.x;
  }
  const auto tail = size % (4 * blockDim.x);
  for (std::size_t vector = threadIdx.x; vector * 4 < size - tail;
       vector += blockDim.x) {
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      accumulator = TorchSoftmaxCombine<Exponentiate>(
          accumulator, row[base + vector * 4 + i], maximum);
  }
  for (std::size_t i = size - tail + threadIdx.x; i < size; i += blockDim.x)
    accumulator =
        TorchSoftmaxCombine<Exponentiate>(accumulator, row[base + i], maximum);
  return accumulator;
}

__global__ void EagerLargeSoftmaxKernel(Bf16* scores, std::size_t keys,
                                        std::size_t queries,
                                        std::size_t heads) {
  __shared__ float shared[512 / kWave];
  const auto token_major_row = std::size_t(blockIdx.x);
  auto* row = scores + token_major_row * keys;
  // Torch's converted FP32 scores are contiguous H,Q,K. Match their
  // 16-byte alignment prefix even though native scores remain Q,H,K BF16.
  const auto query = token_major_row / heads;
  const auto head = token_major_row % heads;
  const auto torch_row = head * queries + query;
  const auto shift = (torch_row * keys) % 4;
  const auto local_maximum =
      TorchSoftmaxIlpReduce<false>(row, keys, shift, 0.F);
  const auto maximum = TorchSoftmaxBlockReduce<true>(local_maximum, shared);
  const auto local_sum = TorchSoftmaxIlpReduce<true>(row, keys, shift, maximum);
  const auto sum = TorchSoftmaxBlockReduce<false>(local_sum, shared);
  const float inverse = 1.F / sum;
  for (std::size_t i = threadIdx.x; i < keys; i += blockDim.x)
    row[i] = Round(__expf(Read(row[i]) - maximum) * inverse);
}

// Reduction/element traversal follows PyTorch a8ec1f47 PersistentSoftmax.cuh.
// Its BSD-3-Clause notice is retained under third_party. A warp accumulates
// strided elements before the XOR reduction; a block-wide row reduction has
// different FP32 rounding on real Hy-Memory scores.
template<unsigned Log2>
__global__ void EagerWarpSoftmaxKernel(Bf16* scores, std::size_t keys,
                                       std::size_t rows) {
  constexpr unsigned power = 1U << Log2;
  constexpr unsigned warp = power < kWave ? power : kWave;
  constexpr unsigned iterations = power / warp;
  const auto row = std::size_t(blockIdx.x) * blockDim.y + threadIdx.y;
  if (row >= rows)
    return;
  const auto lane = threadIdx.x;
  auto* values_pointer = scores + row * keys;
  float values[iterations];
  float maximum = -INFINITY;
#pragma unroll
  for (unsigned i = 0; i < iterations; ++i) {
    const auto column = lane + i * warp;
    values[i] = column < keys ? Read(values_pointer[column]) : -INFINITY;
    maximum = maximum > values[i] ? maximum : values[i];
  }
#pragma unroll
  for (unsigned offset = warp / 2; offset; offset /= 2) {
    const float other = __shfl_xor(maximum, offset, warp);
    maximum = maximum > other ? maximum : other;
  }
  float sum = 0.F;
#pragma unroll
  for (unsigned i = 0; i < iterations; ++i) {
    values[i] = expf(values[i] - maximum);
    sum += values[i];
  }
#pragma unroll
  for (unsigned offset = warp / 2; offset; offset /= 2)
    sum += __shfl_xor(sum, offset, warp);
#pragma unroll
  for (unsigned i = 0; i < iterations; ++i) {
    const auto column = lane + i * warp;
    if (column < keys)
      values_pointer[column] = Round(values[i] / sum);
  }
}

__global__ void RouteKernel(const float* logits, const float* bias,
                            std::uint32_t* experts, float* weights,
                            std::size_t count, std::size_t top_k,
                            float scaling) {
  __shared__ float scores[256];
  __shared__ float unmodified[256];
  __shared__ float selected[32];
  const auto row = std::size_t(blockIdx.x);
  const auto lane = threadIdx.x;
  if (lane < count) {
    const float score = 1.F / (1.F + expf(-logits[row * count + lane]));
    unmodified[lane] = score;
    scores[lane] = score + bias[lane];
  }
  __syncthreads();
  // The model has 128 experts and selects eight. This bounded serial choice
  // is negligible beside projection work and provides deterministic ties.
  if (lane == 0) {
    for (std::size_t k = 0; k < top_k; ++k) {
      std::uint32_t best = 0;
      for (std::uint32_t e = 1; e < count; ++e)
        if (scores[e] > scores[best])
          best = e;
      experts[row * top_k + k] = best;
      selected[k] = unmodified[best];
      scores[best] = -INFINITY;
    }
    // Pinned Torch Reduce.cuh uses ascending shuffle-down offsets for this
    // contiguous eight-value FP32 sum: adjacent pairs, then groups of four,
    // then eight. A serial sum changes real router combination weights.
    float partial[32];
    for (std::size_t k = 0; k < top_k; ++k)
      partial[k] = selected[k];
    for (std::size_t offset = 1; offset < top_k; offset *= 2)
      for (std::size_t k = 0; k + offset < top_k; k += 2 * offset)
        partial[k] += partial[k + offset];
    const float sum = partial[0];
    for (std::size_t k = 0; k < top_k; ++k)
      weights[row * top_k + k] = selected[k] / (sum + 1e-20F) * scaling;
  }
}

__global__ void GatherKernel(const Bf16* input, const std::uint32_t* rows,
                             Bf16* output, std::size_t width) {
  const auto row = std::size_t(blockIdx.x);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    output[row * width + i] = input[std::size_t(rows[row]) * width + i];
}
__global__ void AccumulateKernel(const Bf16* values, const std::uint32_t* rows,
                                 const float* weights, float* accumulator,
                                 std::size_t width) {
  const auto row = std::size_t(blockIdx.x);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const auto offset = std::size_t(rows[row]) * width + i;
    const float term = Rounded(Read(values[row * width + i]) * weights[row]);
    const float combined = accumulator[offset] + term;
    accumulator[offset] = Rounded(combined);
  }
}

unsigned Blocks(std::size_t count) {
  const auto grid = PointwiseLaunchGrid(count, kThreads);
  if (grid.y != 1)
    throw std::overflow_error(
        "HIP operation exceeds a one-dimensional global axis");
  return grid.x;
}
int Int(std::size_t size) {
  if (size > std::size_t(std::numeric_limits<int>::max()))
    throw std::overflow_error("rocBLAS dimension exceeds int");
  return static_cast<int>(size);
}
void LtCheck(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": hipBLASLt status " +
                             std::to_string(int(status)));
}
// Cleanup must not throw while another GPU failure unwinds; same output as
// Gufo's experimental hip_utils helper.
void LogCleanupError(hipError_t error) noexcept {
  if (error != hipSuccess)
    std::fprintf(stderr, "HIP cleanup failed: %s\n", hipGetErrorString(error));
}
void LogCleanupError(hipblasStatus_t error) noexcept {
  if (error != HIPBLAS_STATUS_SUCCESS)
    std::fprintf(stderr, "hipBLAS cleanup failed: %d\n",
                 static_cast<int>(error));
}
}  // namespace

void Check(hipError_t result, const char* operation) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(result));
}
DeviceBuffer::DeviceBuffer(std::size_t bytes) {
  Resize(bytes);
}
DeviceBuffer::~DeviceBuffer() {
  if (data_)
    LogCleanupError(hipFree(data_));
}
DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)) {}
DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    if (data_)
      LogCleanupError(hipFree(data_));
    data_ = std::exchange(other.data_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
  }
  return *this;
}
void DeviceBuffer::Resize(std::size_t bytes) {
  if (bytes <= bytes_)
    return;
  if (data_) {
    Check(hipFree(data_), "release HyMemory device buffer");
    data_ = nullptr;
    bytes_ = 0;
  }
  void* replacement = nullptr;
  Check(hipMalloc(&replacement, bytes), "allocate HyMemory device buffer");
  data_ = replacement;
  bytes_ = bytes;
}
void DeviceBuffer::Upload(std::span<const std::byte> bytes) {
  Resize(bytes.size());
  Check(hipMemcpy(data_, bytes.data(), bytes.size(), hipMemcpyHostToDevice),
        "upload HyMemory tensor");
}
void FloatToBf16(const float* input, void* output, std::size_t count,
                 hipStream_t stream) {
  if (count) {
    ConvertKernel<<<Blocks(count), kThreads, 0, stream>>>(
        input, static_cast<Bf16*>(output), count);
    Check(hipGetLastError(), "launch Hy-Memory F32 to BF16 conversion");
  }
}
void Bf16ToFloat(const void* input, float* output, std::size_t count,
                 hipStream_t stream) {
  if (count) {
    ConvertKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), output, count);
    Check(hipGetLastError(), "launch Hy-Memory BF16 to F32 conversion");
  }
}
void Scale(const void* input, void* output, std::size_t count, float scale,
           hipStream_t stream) {
  if (count) {
    ScaleKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<Bf16*>(output), count,
        scale);
    Check(hipGetLastError(), "launch Hy-Memory scaling");
  }
}
void Add(const void* left, const void* right, void* output, std::size_t count,
         float scale, hipStream_t stream) {
  if (count) {
    AddKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(left), static_cast<const Bf16*>(right),
        static_cast<Bf16*>(output), count, scale);
    Check(hipGetLastError(), "launch Hy-Memory residual addition");
  }
}
void Bias(void* values, const void* bias, std::size_t rows, std::size_t width,
          hipStream_t stream) {
  if (rows && width) {
    BiasKernel<<<Blocks(rows * width), kThreads, 0, stream>>>(
        static_cast<Bf16*>(values), static_cast<const Bf16*>(bias),
        rows * width, width);
    Check(hipGetLastError(), "launch Hy-Memory bias");
  }
}
void LayerNorm(const void* input, const void* weight, const void* bias,
               void* output, std::size_t rows, std::size_t width, float epsilon,
               hipStream_t stream) {
  if (!rows)
    return;
  if (width % 4 == 0)
    VectorNormKernel<<<Int(rows), dim3(kWave, kThreads / kWave), 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
        static_cast<const Bf16*>(bias), static_cast<Bf16*>(output), width,
        epsilon);
  else
    NormKernel<<<Int(rows), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
        static_cast<const Bf16*>(bias), static_cast<Bf16*>(output), width,
        epsilon, false);
  Check(hipGetLastError(), "launch Hy-Memory layer normalization");
}
void RmsNorm(const void* input, const void* weight, void* output,
             std::size_t rows, std::size_t width, float epsilon,
             hipStream_t stream, bool canonical_single_query) {
  if (rows && (width % 4 == 0)) {
    const auto dispatch_rows = canonical_single_query ? 1 : rows;
    const auto dim0 = std::min<std::size_t>(std::bit_floor(width / 4), 512);
    const auto dim1 = std::min<std::size_t>(std::bit_floor(dispatch_rows), 512);
    const auto initial_width = std::min<std::size_t>(dim0, kWave);
    const auto height = std::min<std::size_t>(dim1, 512 / initial_width);
    const auto block_width = std::min<std::size_t>(dim0, 512 / height);
    const float factor = float(dispatch_rows) / float(dispatch_rows * width);
    HyMemoryRmsKernel<<<dim3(Int((rows + height - 1) / height)),
                        dim3(Int(block_width), Int(height)), 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
        static_cast<Bf16*>(output), rows, width, factor, epsilon);
  } else if (rows)
    NormKernel<<<Int(rows), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
        nullptr, static_cast<Bf16*>(output), width, epsilon, true);
  if (rows)
    Check(hipGetLastError(), "launch Hy-Memory RMS normalization");
}
void Gelu(const void* input, void* output, std::size_t count,
          bool approximation, hipStream_t stream) {
  if (count) {
    GeluKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<Bf16*>(output), count,
        approximation);
    Check(hipGetLastError(), "launch Hy-Memory GELU");
  }
}
void SwiGlu(const void* gate, const void* up, void* output, std::size_t count,
            hipStream_t stream) {
  if (count) {
    SwiGluKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(gate), static_cast<const Bf16*>(up),
        static_cast<Bf16*>(output), count);
    Check(hipGetLastError(), "launch Hy-Memory SwiGLU");
  }
}
void Embedding(const void* table, const std::uint32_t* tokens, void* output,
               std::size_t rows, std::size_t width, float scale,
               hipStream_t stream) {
  if (rows) {
    EmbeddingKernel<<<Int(rows), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(table), tokens, static_cast<Bf16*>(output),
        width, scale);
    Check(hipGetLastError(), "launch Hy-Memory embedding");
  }
}
void PackedSwiGlu(const void* packed, void* output, std::size_t rows,
                  std::size_t width, hipStream_t stream) {
  if (rows && width) {
    PackedSwiGluKernel<<<Blocks(rows * width), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(packed), static_cast<Bf16*>(output),
        rows * width, width);
    Check(hipGetLastError(), "launch Hy-Memory packed SwiGLU");
  }
}
DeviceBuffer RopeFrequencies(std::size_t dimension, float theta) {
  if (!dimension || dimension % 2 || !std::isfinite(theta) || theta <= 0.F)
    throw std::invalid_argument(
        "invalid HyMemory rotary frequency configuration");
  // The pinned teacher constructs inv_freq with a CPU vector power before
  // transferring its nonpersistent buffer. Its released profile differs
  // from scalar powf; preserve those independently captured F32 bits.
  std::vector<float> frequencies(dimension / 2);
  if (dimension == 128 && theta == 11158840.F) {
    for (std::size_t i = 0; i < frequencies.size(); ++i)
      frequencies[i] =
          std::bit_cast<float>(detail::kReleasedRopeFrequencyBits[i]);
  } else {
    // Explicit in-memory toy profiles use the generic CPU formula. Released
    // checkpoint validation requires the exact theta/head-width profile above.
    for (std::size_t i = 0; i < frequencies.size(); ++i)
      frequencies[i] = 1.F / std::pow(theta, 2.F * float(i) / float(dimension));
  }
  DeviceBuffer result;
  result.Upload(std::as_bytes(std::span(frequencies)));
  return result;
}
void Rope(void* query, void* key, std::size_t rows, std::size_t query_heads,
          std::size_t key_heads, std::size_t dimension, std::size_t start,
          const float* frequencies, hipStream_t stream) {
  if (dimension > 512 || dimension % 2)
    throw std::invalid_argument("HyMemory RoPE requires even head width <=512");
  if (rows) {
    RopeKernel<<<dim3(Int(rows), Int(query_heads + key_heads)), kThreads, 0,
                 stream>>>(static_cast<Bf16*>(query), static_cast<Bf16*>(key),
                           query_heads, key_heads, dimension, start,
                           frequencies);
    Check(hipGetLastError(), "launch Hy-Memory rotary embedding");
  }
}
void WriteKv(const void* keys, const void* values, void* cache_keys,
             void* cache_values, std::size_t rows, std::size_t width,
             std::size_t start, hipStream_t stream) {
  Check(hipMemcpyAsync(static_cast<Bf16*>(cache_keys) + start * width, keys,
                       rows * width * 2, hipMemcpyDeviceToDevice, stream),
        "append HyMemory keys");
  Check(hipMemcpyAsync(static_cast<Bf16*>(cache_values) + start * width, values,
                       rows * width * 2, hipMemcpyDeviceToDevice, stream),
        "append HyMemory values");
}
void Argmax(const float* logits, std::uint32_t* tokens, std::size_t rows,
            std::size_t vocabulary, hipStream_t stream) {
  if (rows) {
    ArgmaxKernel<<<Int(rows), kThreads, 0, stream>>>(logits, tokens,
                                                     vocabulary);
    Check(hipGetLastError(), "launch Hy-Memory argmax");
  }
}

void Route(const float* logits, const float* bias, std::uint32_t* experts,
           float* weights, std::size_t rows, std::size_t count,
           std::size_t top_k, float scaling, hipStream_t stream) {
  if (count > 256 || !top_k || top_k > 32 || top_k > count)
    throw std::invalid_argument("invalid Hy-Memory routing geometry");
  if (rows) {
    RouteKernel<<<Int(rows), kThreads, 0, stream>>>(
        logits, bias, experts, weights, count, top_k, scaling);
    Check(hipGetLastError(), "launch Hy-Memory expert routing");
  }
}
void Gather(const void* input, const std::uint32_t* rows, void* output,
            std::size_t count, std::size_t width, hipStream_t stream) {
  if (count) {
    GatherKernel<<<Int(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), rows, static_cast<Bf16*>(output),
        width);
    Check(hipGetLastError(), "launch Hy-Memory expert gather");
  }
}
void Accumulate(const void* values, const std::uint32_t* rows,
                const float* weights, float* accumulator, std::size_t count,
                std::size_t width, hipStream_t stream) {
  if (count) {
    AccumulateKernel<<<Int(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(values), rows, weights, accumulator, width);
    Check(hipGetLastError(), "launch Hy-Memory BF16 expert accumulation");
  }
}

struct Blas::Impl {
  struct Plan {
    hipblasLtMatmulDesc_t operation = nullptr;
    hipblasLtMatrixLayout_t weight = nullptr, input = nullptr, output = nullptr;
    hipblasLtMatmulAlgo_t algorithm{};
    ~Plan() {
      if (operation)
        LogCleanupError(hipblasLtMatmulDescDestroy(operation));
      if (weight)
        LogCleanupError(hipblasLtMatrixLayoutDestroy(weight));
      if (input)
        LogCleanupError(hipblasLtMatrixLayoutDestroy(input));
      if (output)
        LogCleanupError(hipblasLtMatrixLayoutDestroy(output));
    }
  };
  hipblasLtHandle_t handle = nullptr;
  DeviceBuffer workspace{kWorkspaceBytes}, scores, repeated_values;
  std::map<std::tuple<std::size_t, std::size_t, std::size_t, bool>,
           std::unique_ptr<Plan>>
      plans;
  std::map<std::tuple<bool, std::size_t, std::size_t, std::size_t, std::size_t,
                      std::size_t>,
           std::unique_ptr<Plan>>
      attention_plans;
  Impl() {
    try {
      LtCheck(hipblasLtCreate(&handle), "create Hy-Memory hipBLASLt handle");
    } catch (...) {
      if (handle)
        LogCleanupError(hipblasLtDestroy(handle));
      throw;
    }
  }
  ~Impl() {
    attention_plans.clear();
    plans.clear();
    if (handle)
      LogCleanupError(hipblasLtDestroy(handle));
  }
  Plan& Resolve(std::size_t rows, std::size_t out, std::size_t in, bool fp32) {
    const auto key = std::make_tuple(rows, out, in, fp32);
    if (auto found = plans.find(key); found != plans.end())
      return *found->second;
    auto plan = std::make_unique<Plan>();
    LtCheck(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F),
            "create Hy-Memory matmul descriptor");
    const hipblasOperation_t transposed = HIPBLAS_OP_T, ordinary = HIPBLAS_OP_N;
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &transposed, sizeof(transposed)),
            "set Hy-Memory weight transpose");
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &ordinary, sizeof(ordinary)),
            "set Hy-Memory input layout");
    const auto dtype = fp32 ? HIP_R_32F : HIP_R_16BF;
    LtCheck(hipblasLtMatrixLayoutCreate(&plan->weight, dtype, in, out, Int(in)),
            "create Hy-Memory weight layout");
    LtCheck(hipblasLtMatrixLayoutCreate(&plan->input, dtype, in, rows, Int(in)),
            "create Hy-Memory input layout");
    LtCheck(
        hipblasLtMatrixLayoutCreate(&plan->output, dtype, out, rows, Int(out)),
        "create Hy-Memory output layout");
    hipblasLtMatmulPreference_t preference = nullptr;
    LtCheck(hipblasLtMatmulPreferenceCreate(&preference),
            "create Hy-Memory matmul preference");
    constexpr auto bytes = kWorkspaceBytes;
    const auto status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
        sizeof(bytes));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
      LtCheck(status, "set Hy-Memory matmul workspace");
    }
    hipblasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const auto heuristic = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->weight, plan->input, plan->output,
        plan->output, preference, 1, &result, &returned);
    LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
    LtCheck(heuristic, "select Hy-Memory matmul algorithm");
    if (returned != 1 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error(
          "hipBLASLt has no Hy-Memory algorithm for this shape");
    plan->algorithm = result.algo;
    return *plans.emplace(key, std::move(plan)).first->second;
  }
  Plan& ResolveAttention(bool query_key, std::size_t queries, std::size_t keys,
                         std::size_t heads, std::size_t key_heads,
                         std::size_t dimension) {
    const auto key =
        std::make_tuple(query_key, queries, keys, heads, key_heads, dimension);
    if (auto found = attention_plans.find(key); found != attention_plans.end())
      return *found->second;
    const auto inner = query_key ? dimension : keys;
    const auto out_width = query_key ? keys : dimension;
    const bool repeated_pv = !query_key && queries == 1;
    auto plan = std::make_unique<Plan>();
    LtCheck(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F),
            "create Hy-Memory attention descriptor");
    const auto transpose_a = query_key ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto ordinary = HIPBLAS_OP_N;
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &transpose_a, sizeof(transpose_a)),
            "set Hy-Memory attention operationA");
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &ordinary, sizeof(ordinary)),
            "set Hy-Memory attention operationB");
    LtCheck(hipblasLtMatrixLayoutCreate(
                &plan->weight, HIP_R_16BF, dimension, keys,
                Int(repeated_pv ? dimension : key_heads * dimension)),
            "create Hy-Memory attention value layout");
    LtCheck(
        hipblasLtMatrixLayoutCreate(&plan->input, HIP_R_16BF, inner, queries,
                                    Int(repeated_pv ? inner : heads * inner)),
        "create Hy-Memory attention probability layout");
    LtCheck(hipblasLtMatrixLayoutCreate(
                &plan->output, HIP_R_16BF, out_width, queries,
                Int(repeated_pv ? out_width : heads * out_width)),
            "create Hy-Memory attention output layout");
    const int batch = Int(repeated_pv ? heads : heads / key_heads);
    for (const auto [layout, stride] :
         {std::pair{plan->weight,
                    repeated_pv ? static_cast<std::int64_t>(keys * dimension)
                                : std::int64_t{0}},
          std::pair{plan->input, static_cast<std::int64_t>(inner)},
          std::pair{plan->output, static_cast<std::int64_t>(out_width)}}) {
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch,
                  sizeof(batch)),
              "set Hy-Memory attention batch count");
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                  sizeof(stride)),
              "set Hy-Memory attention batch stride");
    }
    hipblasLtMatmulPreference_t preference = nullptr;
    LtCheck(hipblasLtMatmulPreferenceCreate(&preference),
            "create Hy-Memory attention preference");
    constexpr auto bytes = kWorkspaceBytes;
    const auto status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
        sizeof(bytes));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
      LtCheck(status, "set Hy-Memory attention workspace");
    }
    // Pinned Torch ROCm bgemm requests one Lt heuristic with an 80 MiB
    // workspace limit and leaves alignment/reduction preferences at defaults.
    hipblasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const auto heuristic = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->weight, plan->input, plan->output,
        plan->output, preference, 1, &result, &returned);
    LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
    LtCheck(heuristic, "select Hy-Memory attention algorithm");
    if (returned != 1 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error(
          "hipBLASLt has no Hy-Memory attention algorithm for this shape");
    plan->algorithm = result.algo;
    return *attention_plans.emplace(key, std::move(plan)).first->second;
  }
  void Linear(const void* input, const void* weight, void* output,
              std::size_t rows, std::size_t out, std::size_t in, bool fp32,
              hipStream_t stream) {
    if (!rows || !out || !in)
      throw std::invalid_argument("empty Hy-Memory affine");
    auto& plan = Resolve(rows, out, in, fp32);
    constexpr float alpha = 1.F, beta = 0.F;
    LtCheck(hipblasLtMatmul(handle, plan.operation, &alpha, weight, plan.weight,
                            input, plan.input, &beta, output, plan.output,
                            output, plan.output, &plan.algorithm,
                            workspace.data(), workspace.size(), stream),
            "Hy-Memory native affine");
  }
};

Blas::Blas() : impl_(std::make_unique<Impl>()) {}
Blas::~Blas() = default;
std::size_t Blas::ScratchBytes() const noexcept {
  return impl_->workspace.size() + impl_->scores.size() +
         impl_->repeated_values.size();
}
std::size_t Blas::ScratchBytesForAttention(std::size_t queries,
                                           std::size_t keys, std::size_t heads,
                                           std::size_t dimension) {
  const auto limit = std::numeric_limits<std::size_t>::max();
  if (heads && keys > (limit - kWorkspaceBytes) / 2 / heads)
    throw std::overflow_error("Hy-Memory attention dimensions overflow");
  const auto row_bytes = keys * heads * 2;
  if (row_bytes && dimension > (limit - kWorkspaceBytes) / row_bytes)
    throw std::overflow_error("Hy-Memory repeated value scratch overflow");
  // Both grow-only buffers remain allocated after prefill and cached decode.
  // Reserve the one-query value expansion even when max_queries is larger.
  const auto repeated_bytes = row_bytes * dimension;
  if (row_bytes &&
      queries > (limit - kWorkspaceBytes - repeated_bytes) / row_bytes)
    throw std::overflow_error("Hy-Memory attention scratch overflow");
  return kWorkspaceBytes + queries * row_bytes + repeated_bytes;
}
void Blas::Linear(const void* input, const void* weight, void* output,
                  std::size_t rows, std::size_t out, std::size_t in,
                  hipStream_t stream) {
  impl_->Linear(input, weight, output, rows, out, in, false, stream);
}
void Blas::LinearFloat(const float* input, const float* weight, float* output,
                       std::size_t rows, std::size_t out, std::size_t in,
                       hipStream_t stream) {
  impl_->Linear(input, weight, output, rows, out, in, true, stream);
}
void Blas::Attention(
    const void* query, const void* key, const void* value, void* output,
    std::size_t queries, std::size_t keys, std::size_t heads,
    std::size_t key_heads, std::size_t dimension, float scale, bool causal,
    std::size_t start, hipStream_t stream,
    const std::function<void(std::string_view, const void*, std::size_t,
                             std::size_t)>& observer,
    std::size_t value_capacity) {
  if (!queries || !keys || !key_heads || !heads || heads % key_heads ||
      !dimension || (causal && (start > keys || queries > keys - start)))
    throw std::invalid_argument("invalid Hy-Memory attention geometry");
  const auto reserve_keys = value_capacity ? value_capacity : keys;
  if (reserve_keys < keys)
    throw std::invalid_argument("Hy-Memory value capacity is smaller than KV");
  (void)ScratchBytesForAttention(queries, reserve_keys, heads, dimension);
  impl_->scores.Resize(queries * heads * keys * sizeof(Bf16));
  auto* scores = static_cast<Bf16*>(impl_->scores.data());
  // QK, PV and affine Lt matmuls use this same stream and explicit bounded
  // workspace. No additional BLAS handle or hidden handle workspace is needed.
  constexpr float alpha = 1.F, beta = 0.F;
  const auto group_heads = heads / key_heads;
  auto& qk =
      impl_->ResolveAttention(true, queries, keys, heads, key_heads, dimension);
  for (std::size_t kv_head = 0; kv_head < key_heads; ++kv_head) {
    const auto head = kv_head * group_heads;
    auto* destination = scores + head * keys;
    LtCheck(
        hipblasLtMatmul(
            impl_->handle, qk.operation, &alpha,
            static_cast<const Bf16*>(key) + kv_head * dimension, qk.weight,
            static_cast<const Bf16*>(query) + head * dimension, qk.input, &beta,
            destination, qk.output, destination, qk.output, &qk.algorithm,
            impl_->workspace.data(), impl_->workspace.size(), stream),
        "Hy-Memory eager QK bmm");
  }
  const auto mask_grid = PointwiseLaunchGrid(queries * heads * keys, kThreads);
  EagerScaleMaskKernel<<<dim3(mask_grid.x, mask_grid.y), kThreads, 0, stream>>>(
      scores, queries * heads * keys, keys, heads, scale, causal, start);
  Check(hipGetLastError(), "launch Hy-Memory attention scale/mask");
  if (observer)
    observer("attention.scores", scores, queries, heads * keys);
  if (keys <= 2048) {
    const auto logarithm = std::bit_width(keys - 1);
    const auto warp = std::min<std::size_t>(std::size_t{1} << logarithm, kWave);
    const auto warps_per_block = 128 / warp;
    const auto blocks =
        (queries * heads + warps_per_block - 1) / warps_per_block;
#define HYMEMORY_SOFTMAX_CASE(L)                                             \
  case L:                                                                    \
    EagerWarpSoftmaxKernel<L>                                                \
        <<<Int(blocks), dim3(Int(warp), Int(warps_per_block)), 0, stream>>>( \
            scores, keys, queries * heads);                                  \
    break
    switch (logarithm) {
      HYMEMORY_SOFTMAX_CASE(0);
      HYMEMORY_SOFTMAX_CASE(1);
      HYMEMORY_SOFTMAX_CASE(2);
      HYMEMORY_SOFTMAX_CASE(3);
      HYMEMORY_SOFTMAX_CASE(4);
      HYMEMORY_SOFTMAX_CASE(5);
      HYMEMORY_SOFTMAX_CASE(6);
      HYMEMORY_SOFTMAX_CASE(7);
      HYMEMORY_SOFTMAX_CASE(8);
      HYMEMORY_SOFTMAX_CASE(9);
      HYMEMORY_SOFTMAX_CASE(10);
      HYMEMORY_SOFTMAX_CASE(11);
    }
#undef HYMEMORY_SOFTMAX_CASE
  } else {
    EagerLargeSoftmaxKernel<<<Int(queries * heads), 512, 0, stream>>>(
        scores, keys, queries, heads);
  }
  Check(hipGetLastError(), "launch Hy-Memory attention softmax");
  if (observer)
    observer("attention.probabilities", scores, queries, heads * keys);
  auto& pv = impl_->ResolveAttention(false, queries, keys, heads, key_heads,
                                     dimension);
  if (queries == 1) {
    const auto count = keys * heads * dimension;
    // The production decoder supplies its admitted KV capacity, so this
    // allocation is reused throughout decode rather than growing per token.
    impl_->repeated_values.Resize(reserve_keys * heads * dimension *
                                  sizeof(Bf16));
    const auto grid = PointwiseLaunchGrid(count, kThreads);
    RepeatValueHeadsKernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(value),
        static_cast<Bf16*>(impl_->repeated_values.data()), count, keys, heads,
        key_heads, dimension);
    Check(hipGetLastError(), "launch Hy-Memory repeated value heads");
    LtCheck(hipblasLtMatmul(impl_->handle, pv.operation, &alpha,
                            impl_->repeated_values.data(), pv.weight, scores,
                            pv.input, &beta, output, pv.output, output,
                            pv.output, &pv.algorithm, impl_->workspace.data(),
                            impl_->workspace.size(), stream),
            "Hy-Memory eager one-query PV bmm");
    return;
  }
  for (std::size_t kv_head = 0; kv_head < key_heads; ++kv_head) {
    const auto head = kv_head * group_heads;
    // Column-major Y[D,Q] = V[D,K] P[K,Q]. Token-major cache/output
    // leading dimensions retain Gufo's ordinary KV representation, and
    // strideA=0 shares one KV head across its query-head group.
    auto* destination = static_cast<Bf16*>(output) + head * dimension;
    LtCheck(hipblasLtMatmul(
                impl_->handle, pv.operation, &alpha,
                static_cast<const Bf16*>(value) + kv_head * dimension,
                pv.weight, scores + head * keys, pv.input, &beta, destination,
                pv.output, destination, pv.output, &pv.algorithm,
                impl_->workspace.data(), impl_->workspace.size(), stream),
            "Hy-Memory eager PV bmm");
  }
}

}  // namespace hymemory::native
