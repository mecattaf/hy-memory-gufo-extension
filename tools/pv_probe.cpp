// Fixed-input PV diagnostic. Reads untouched teacher BF16 values serialized
// as F32; unobserved query rows are zero, while original GEMM dimensions stay
// unchanged. This separates vendor backend/layout from model arithmetic.
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "hymemory/model_files.hpp"
#include "hymemory/native_ops.hpp"

namespace {
namespace j = gufo::json;
namespace n = hymemory::native;
using Word = std::uint16_t;
constexpr std::size_t kHeads = 32, kKvHeads = 4, kDimension = 128;
void Check(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": status " +
                             std::to_string(int(status)));
}
// Cleanup must not throw; same output as Gufo's experimental hip_utils helper.
void LogCleanupError(hipblasStatus_t status) noexcept {
  if (status != HIPBLAS_STATUS_SUCCESS)
    std::fprintf(stderr, "hipBLAS cleanup failed: %d\n",
                 static_cast<int>(status));
}
std::vector<Word> ReadTeacher(const std::filesystem::path& path,
                              std::size_t count) {
  if (std::filesystem::file_size(path) != count * sizeof(float))
    throw std::runtime_error("unexpected teacher file size: " + path.string());
  std::vector<float> raw(count);
  std::ifstream input(path, std::ios::binary);
  input.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(float));
  if (!input)
    throw std::runtime_error("cannot read teacher file");
  std::vector<Word> words(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(raw[i]);
    if ((bits & 0xffffU) || !std::isfinite(raw[i]))
      throw std::runtime_error("teacher value is not an exact finite BF16");
    words[i] = static_cast<Word>(bits >> 16);
  }
  return words;
}
struct Handles {
  hipblasHandle_t blas = nullptr;
  hipblasLtHandle_t lt = nullptr;
  ~Handles() {
    if (lt)
      LogCleanupError(hipblasLtDestroy(lt));
    if (blas)
      LogCleanupError(hipblasDestroy(blas));
  }
};
struct LtPlan {
  hipblasLtMatmulDesc_t operation = nullptr;
  hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  hipblasLtMatmulPreference_t preference = nullptr;
  ~LtPlan() {
    if (preference)
      LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
    if (c)
      LogCleanupError(hipblasLtMatrixLayoutDestroy(c));
    if (b)
      LogCleanupError(hipblasLtMatrixLayoutDestroy(b));
    if (a)
      LogCleanupError(hipblasLtMatrixLayoutDestroy(a));
    if (operation)
      LogCleanupError(hipblasLtMatmulDescDestroy(operation));
  }
};
void Layout(hipblasLtMatrixLayout_t* layout, std::size_t rows,
            std::size_t columns, std::size_t leading, std::int64_t stride,
            int batch) {
  Check(hipblasLtMatrixLayoutCreate(layout, HIP_R_16BF, rows, columns, leading),
        "create PV layout");
  Check(
      hipblasLtMatrixLayoutSetAttribute(
          *layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)),
      "set PV batch count");
  Check(hipblasLtMatrixLayoutSetAttribute(
            *layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
            sizeof(stride)),
        "set PV batch stride");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) {
    std::cerr << "usage: hymemory_pv_probe TEACHER_DIR OUTPUT_DIR "
                 "WORKSPACE_BYTES [qk]\n";
    return 2;
  }
  try {
    const bool qk = argc == 5;
    if (qk && std::string(argv[4]) != "qk")
      throw std::invalid_argument("unknown attention diagnostic phase");
    const std::filesystem::path source(argv[1]), output(argv[2]);
    if (std::filesystem::exists(output))
      throw std::invalid_argument("refusing existing PV output directory");
    const auto metadata = hymemory::ReadJson(source / "report.json");
    const auto queries = metadata.find("input_ids")->items().size();
    if (!queries || queries > 4097)
      throw std::invalid_argument("PV diagnostic permits at most 4097 queries");
    const auto start = metadata.member_size("start_position", 0);
    const auto keys = start + queries;
    const auto inner = qk ? kDimension : keys;
    const auto out_width = qk ? keys : kDimension;
    if (keys > 16384)
      throw std::invalid_argument(
          "PV diagnostic exceeds released context capacity");
    std::vector<std::size_t> selected;
    if (const auto* rows = metadata.find("detail_query_rows");
        rows && rows->is_array() && !rows->items().empty()) {
      for (const auto& value : rows->items()) {
        const auto row = value.as_size(queries);
        if (row >= queries)
          throw std::invalid_argument("invalid selected teacher row");
        selected.push_back(row);
      }
    } else {
      for (std::size_t row = 0; row < queries; ++row)
        selected.push_back(row);
    }
    if (selected.empty())
      throw std::invalid_argument("PV diagnostic requires selected query rows");
    const auto workspace_bytes = std::stoull(argv[3]);
    if (!workspace_bytes || workspace_bytes > (256ULL << 20))
      throw std::invalid_argument(
          "PV workspace must be between 1 byte and 256 MiB");
    const auto v =
        ReadTeacher(source / (qk      ? "text.block.0.key.cached.f32"
                              : start ? "text.block.0.value.cached.f32"
                                      : "text.block.0.value.f32"),
                    keys * kKvHeads * kDimension);
    const auto p =
        ReadTeacher(source / (qk ? "text.block.0.query.rope.f32"
                                 : "text.block.0.attention.probabilities.f32"),
                    kHeads * selected.size() * inner);
    const auto expected =
        ReadTeacher(source / (qk ? "text.block.0.attention.scores.f32"
                                 : "text.block.0.attention.f32"),
                    selected.size() * kHeads * out_width);
    std::filesystem::create_directories(output);
    auto report = j::Value::object();
    report["schema"] = "hymemory.pv-layout-probe.v1";
    report["phase"] = qk ? "qk" : "pv";
    report["queries"] = static_cast<unsigned long long>(queries);
    report["keys"] = static_cast<unsigned long long>(keys);
    report["heads"] = static_cast<unsigned long long>(kHeads);
    report["workspace_bytes"] = workspace_bytes;
    report["unobserved_probability_rows"] =
        "zero; original GEMM dimensions retained";
    report["source"] = source.string();
    auto variants = j::Value::array();
    Handles handles;
    Check(hipblasCreate(&handles.blas), "create PV hipBLAS handle");
    Check(hipblasLtCreate(&handles.lt), "create PV hipBLASLt handle");
    n::DeviceBuffer workspace(workspace_bytes);
    Check(hipblasSetWorkspace(handles.blas, workspace.data(), workspace.size()),
          "set bounded PV workspace");
    constexpr float alpha = 1.F, beta = 0.F;
    for (const std::string mode :
         {"hipblas.token-major", "hipblas.head-major", "hipblaslt.head-major",
          "hipblaslt.token-major", "hipblaslt.token-major-adjusted"}) {
      auto item = j::Value::object();
      item["name"] = mode;
      const bool head_major = mode.ends_with(".head-major");
      const bool adjusted = mode.ends_with("-adjusted") && queries == 1;
      try {
        std::vector<Word> probabilities(queries * kHeads * inner, 0);
        std::vector<Word> values(head_major ? kHeads * keys * kDimension
                                            : v.size());
        if (head_major) {
          for (std::size_t head = 0; head < kHeads; ++head)
            for (std::size_t row = 0; row < keys; ++row)
              for (std::size_t d = 0; d < kDimension; ++d)
                values[(head * keys + row) * kDimension + d] =
                    v[(row * kKvHeads + head / (kHeads / kKvHeads)) *
                          kDimension +
                      d];
        } else
          values = v;
        for (std::size_t head = 0; head < kHeads; ++head)
          for (std::size_t row = 0; row < selected.size(); ++row)
            for (std::size_t key = 0; key < inner; ++key) {
              const auto destination =
                  head_major ? (head * queries + selected[row]) * inner + key
                             : (selected[row] * kHeads + head) * inner + key;
              probabilities[destination] =
                  p[qk ? (row * kHeads + head) * inner + key
                       : (head * selected.size() + row) * inner + key];
            }
        n::DeviceBuffer device_p, device_v,
            device_out(queries * kHeads * out_width * 2);
        device_p.Upload(std::as_bytes(std::span(probabilities)));
        device_v.Upload(std::as_bytes(std::span(values)));
        if (mode.starts_with("hipblaslt.")) {
          LtPlan plan;
          Check(hipblasLtMatmulDescCreate(&plan.operation, HIPBLAS_COMPUTE_32F,
                                          HIP_R_32F),
                "create PV operation");
          const auto ordinary = HIPBLAS_OP_N;
          const auto transpose_a = qk ? HIPBLAS_OP_T : HIPBLAS_OP_N;
          Check(hipblasLtMatmulDescSetAttribute(
                    plan.operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose_a,
                    sizeof(transpose_a)),
                "set PV transposeA");
          Check(hipblasLtMatmulDescSetAttribute(plan.operation,
                                                HIPBLASLT_MATMUL_DESC_TRANSB,
                                                &ordinary, sizeof(ordinary)),
                "set PV transposeB");
          const auto batches = head_major ? kHeads : kHeads / kKvHeads;
          Layout(&plan.a, kDimension, keys,
                 head_major ? kDimension : kKvHeads * kDimension,
                 head_major ? keys * kDimension : 0, batches);
          Layout(&plan.b, inner, queries,
                 (head_major || adjusted) ? inner : kHeads * inner,
                 head_major ? queries * inner : inner, batches);
          Layout(&plan.c, out_width, queries,
                 (head_major || adjusted) ? out_width : kHeads * out_width,
                 head_major ? queries * out_width : out_width, batches);
          Check(hipblasLtMatmulPreferenceCreate(&plan.preference),
                "create PV preference");
          const std::size_t bytes = workspace_bytes;
          Check(hipblasLtMatmulPreferenceSetAttribute(
                    plan.preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &bytes, sizeof(bytes)),
                "set PV Lt workspace limit");
          // Pinned Torch's USE_ROCM bgemm path does not override alignment
          // preference attributes. Preserve the native descriptor defaults.
          hipblasLtMatmulHeuristicResult_t heuristic{};
          int returned = 0;
          Check(hipblasLtMatmulAlgoGetHeuristic(
                    handles.lt, plan.operation, plan.a, plan.b, plan.c, plan.c,
                    plan.preference, 1, &heuristic, &returned),
                "select PV Lt algorithm");
          if (returned != 1 || heuristic.state != HIPBLAS_STATUS_SUCCESS)
            throw std::runtime_error(
                "no PV Lt heuristic; no fallback in diagnostic");
          item["heuristic_workspace_bytes"] =
              static_cast<unsigned long long>(heuristic.workspaceSize);
          for (std::size_t group = 0; group < (head_major ? 1 : kKvHeads);
               ++group) {
            const auto head = group * batches;
            auto* destination = static_cast<Word*>(device_out.data()) +
                                (head_major ? 0 : head * out_width);
            Check(hipblasLtMatmul(handles.lt, plan.operation, &alpha,
                                  static_cast<const Word*>(device_v.data()) +
                                      (head_major ? 0 : group * kDimension),
                                  plan.a,
                                  static_cast<const Word*>(device_p.data()) +
                                      (head_major ? 0 : head * inner),
                                  plan.b, &beta, destination, plan.c,
                                  destination, plan.c, &heuristic.algo,
                                  workspace.data(), bytes, nullptr),
                  "run PV hipBLASLt");
          }
        } else {
          const auto batches = head_major ? kHeads : kHeads / kKvHeads;
          const auto calls = head_major ? 1 : kKvHeads;
          for (std::size_t group = 0; group < calls; ++group) {
            const auto head = group * batches;
            Check(
                hipblasGemmStridedBatchedEx(
                    handles.blas, qk ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                    HIPBLAS_OP_N, out_width, queries, inner, &alpha,
                    static_cast<const Word*>(device_v.data()) +
                        (head_major ? 0 : group * kDimension),
                    HIP_R_16BF, head_major ? kDimension : kKvHeads * kDimension,
                    head_major ? keys * kDimension : 0,
                    static_cast<const Word*>(device_p.data()) +
                        (head_major ? 0 : head * inner),
                    HIP_R_16BF, head_major ? inner : kHeads * inner,
                    head_major ? queries * inner : inner, &beta,
                    static_cast<Word*>(device_out.data()) +
                        (head_major ? 0 : head * out_width),
                    HIP_R_16BF, head_major ? out_width : kHeads * out_width,
                    head_major ? queries * out_width : out_width, batches,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                "run PV hipBLAS");
          }
        }
        std::vector<Word> result(queries * kHeads * out_width),
            saved(expected.size());
        n::Check(hipMemcpy(result.data(), device_out.data(), device_out.size(),
                           hipMemcpyDeviceToHost),
                 "read PV result");
        std::size_t mismatches = 0;
        float max_abs = 0.F;
        for (std::size_t row = 0; row < selected.size(); ++row)
          for (std::size_t head = 0; head < kHeads; ++head)
            for (std::size_t d = 0; d < out_width; ++d) {
              const auto src =
                  head_major ? (head * queries + selected[row]) * out_width + d
                             : (selected[row] * kHeads + head) * out_width + d;
              const auto dst = (row * kHeads + head) * out_width + d;
              saved[dst] = result[src];
              if (qk) {
                const float value =
                    std::bit_cast<float>(std::uint32_t(saved[dst]) << 16);
                const auto scaled = std::bit_cast<std::uint32_t>(
                    value * (1.F / std::sqrt(float(kDimension))));
                saved[dst] =
                    d > start + selected[row]
                        ? Word{0xff7fU}
                        : static_cast<Word>(
                              (scaled + 0x7fffU + ((scaled >> 16) & 1U)) >> 16);
              }
              const auto expected_index =
                  qk ? (head * selected.size() + row) * out_width + d : dst;
              if (saved[dst] != expected[expected_index]) {
                ++mismatches;
                const auto a =
                    std::bit_cast<float>(std::uint32_t(saved[dst]) << 16);
                const auto b = std::bit_cast<float>(
                    std::uint32_t(expected[expected_index]) << 16);
                max_abs = std::max(max_abs, std::abs(a - b));
              }
            }
        std::ofstream file(output / (mode + ".bf16"), std::ios::binary);
        file.write(reinterpret_cast<const char*>(saved.data()),
                   saved.size() * 2);
        if (!file)
          throw std::runtime_error("cannot save PV output");
        item["status"] = "measured";
        item["bf16_word_mismatches"] =
            static_cast<unsigned long long>(mismatches);
        item["elements"] = static_cast<unsigned long long>(expected.size());
        item["max_abs"] = max_abs;
      } catch (const std::exception& error) {
        item["status"] = "failed";
        item["error"] = error.what();
      }
      variants.push_back(std::move(item));
    }
    report["variants"] = std::move(variants);
    std::ofstream file(output / "report.json");
    file << report.dump() << '\n';
    if (!file)
      throw std::runtime_error("cannot save PV report");
    std::cout << report.dump() << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
