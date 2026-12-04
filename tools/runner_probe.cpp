// Production-runner correctness probe; logprobs retain the actual EOS ID.
// It is not the performance harness.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/ledger.hpp>
#include <gufo/ext/sampling.hpp>
#include <iostream>
#include <stdexcept>

#include "hymemory/model_files.hpp"
#include "hymemory/runner.hpp"

namespace {
namespace e = gufo::ext;
namespace j = gufo::json;
namespace c = gufo::cache;
struct Guard final : c::MutationGuard {
  void BeforeOverwrite(c::ComponentId, c::Rows, c::Rows) override {}
  void BeforeRelease(c::ComponentId, c::Rows, c::Rows) noexcept override {}
};
template<typename T>
j::Value Array(const std::vector<T>& values) {
  auto result = j::Value::array();
  for (const auto value : values)
    result.push_back(j::Value(static_cast<unsigned long long>(value)));
  return result;
}
double Seconds(std::chrono::steady_clock::time_point begin) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
      .count();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: hymemory_runner_probe MODEL_DIR REQUEST_JSON "
                 "MAX_TOKENS OUTPUT_JSON\n";
    return 2;
  }
  const std::filesystem::path output(argv[4]);
  if (std::filesystem::exists(output)) {
    std::cerr << "refusing existing output\n";
    return 2;
  }
  auto report = j::Value::object();
  report["schema"] = "hymemory.runner-reference.v1";
  report["status"] = "running";
  report["logprobs_enabled_for_actual_eos_id"] = true;
  const auto save = [&] {
    if (!output.parent_path().empty())
      std::filesystem::create_directories(output.parent_path());
    std::ofstream file(output);
    if (!file)
      throw std::runtime_error("cannot create correctness evidence");
    file << report.dump() << '\n';
  };
  try {
    const auto maximum = std::stoull(argv[3]);
    if (!maximum || maximum > 16384)
      throw std::invalid_argument("invalid output limit");
    const auto input = hymemory::ReadJson(argv[2]);
    const auto* messages = input.find("messages");
    if (!messages || !messages->is_array())
      throw std::invalid_argument("request requires messages");
    e::ChatRequest request;
    for (const auto& message : messages->items()) {
      const auto role = message.member_str("role");
      e::ChatRole kind;
      if (role == "system")
        kind = e::ChatRole::kSystem;
      else if (role == "user")
        kind = e::ChatRole::kUser;
      else if (role == "assistant")
        kind = e::ChatRole::kAssistant;
      else
        throw std::invalid_argument("unsupported request role");
      request.messages.emplace_back(kind, message.member_str("content"));
    }
    e::TextRunnerOptions options;
    options.model_path = argv[1];
    options.max_context = 16384;
    options.session_count = 1;
    options.speculative.backend = e::TextSpeculativeBackend::kDisabled;
    report["model"] = "hy-memory-30b-a3b";
    report["max_new_tokens"] = static_cast<unsigned long long>(maximum);
    const auto load_begin = std::chrono::steady_clock::now();
    std::string error;
    auto runner = hymemory::CreateRunner(options, &error);
    if (!runner)
      throw std::runtime_error(error);
    report["seconds_load"] = Seconds(load_begin);
    auto prepared = runner->PreparePrompt(request);
    if (!prepared)
      throw std::runtime_error("runner refused prompt");
    report["input_ids"] = Array(prepared->tokens);
    report["rendered_prompt"] = *runner->RenderPrompt(request);
    if (prepared->tokens.size() + maximum > options.max_context)
      throw std::invalid_argument("context does not fit requested generation");
    const std::size_t gib = std::size_t{1} << 30U;
    c::ResourceLedger ledger({8 * gib, 8 * gib, gib, 8 * gib});
    auto resources = runner->CreateComponentCacheResources(ledger, 0);
    Guard guard;
    auto slot = resources->adapter->CreateSlot(guard);
    auto state = runner->BindComponentState(*resources->adapter, *slot);
    state->SetPrefillPromptEnd(prepared->tokens.size());
    const auto prefill_begin = std::chrono::steady_clock::now();
    const auto prefill =
        runner->Prefill(*state, prepared->tokens, 0,
                        runner->Descriptor().scheduling.pass_tokens);
    if (prefill.consumed_tokens != prepared->tokens.size() ||
        !prefill.decode_ready)
      throw std::runtime_error("prefill did not complete");
    report["seconds_prefill"] = Seconds(prefill_begin);
    gufo::sampling::SamplingConfig sampling;
    sampling.temperature = 0;
    sampling.seed = 0;
    sampling.logprobs = 1;
    gufo::sampling::SamplerState sampler(sampling, prepared->tokens);
    std::vector<e::TextRunnerToken> generated;
    bool eos = false;
    const auto decode_begin = std::chrono::steady_clock::now();
    while (generated.size() < maximum) {
      const auto step =
          runner->DecodeStep(*state, maximum - generated.size(), sampler);
      for (const auto& selection : step.selections) {
        generated.push_back(selection.token);
        sampler.Accept(selection.token);
      }
      if (step.stop) {
        if (!step.terminal_logprobs)
          throw std::runtime_error("terminal selection omitted EOS ID");
        generated.push_back(step.terminal_logprobs->selected.token);
        eos = true;
        break;
      }
      if (step.selections.empty())
        throw std::runtime_error("decode made no progress");
    }
    report["seconds_decode"] = Seconds(decode_begin);
    report["generated_ids"] = Array(generated);
    report["decoded_with_special_tokens"] = runner->Decode(generated);
    report["finish"] = eos ? "eos" : "length";
    report["status"] = "complete";
    save();
    return 0;
  } catch (const std::exception& failure) {
    report["status"] = "failed";
    report["error"] = failure.what();
    save();
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
