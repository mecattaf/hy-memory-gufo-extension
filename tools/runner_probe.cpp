// Production-runner correctness probe; logprobs retain the actual EOS ID.
// It is not the performance harness.
#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/ledger.hpp>
#include <gufo/ext/sampling.hpp>
#include <iostream>
#include <stdexcept>
#include <utility>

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
struct ProbeCase {
  e::ChatRequest request;
  std::size_t maximum;
  std::string name;
};
ProbeCase ParseCase(const j::Value& input, std::size_t maximum,
                    bool case_limit) {
  const auto* messages = input.find("messages");
  if (!messages || !messages->is_array())
    throw std::invalid_argument("request requires messages");
  ProbeCase result{{}, maximum, input.member_str("name")};
  if (case_limit) {
    if (const auto* limit = input.find("max_new_tokens")) {
      const auto count = limit->as_size();
      if (!limit->is_number() || !count || count > 16384)
        throw std::invalid_argument("invalid case output limit");
      result.maximum = std::min(maximum, count);
    }
  }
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
    result.request.messages.emplace_back(kind, message.member_str("content"));
  }
  return result;
}
j::Value Logprobs(const gufo::sampling::TokenLogprobs& value, bool terminal) {
  auto result = j::Value::object();
  result["token_id"] = static_cast<unsigned long long>(value.selected.token);
  result["logprob"] = value.selected.logprob;
  result["terminal"] = terminal;
  auto top = j::Value::array();
  for (const auto& candidate : value.top) {
    auto item = j::Value::object();
    item["token_id"] = static_cast<unsigned long long>(candidate.token);
    item["logprob"] = candidate.logprob;
    top.push_back(std::move(item));
  }
  result["top"] = std::move(top);
  return result;
}
void RunCase(e::TextModelRunner& runner, const ProbeCase& input,
              std::size_t context, j::Value& report) {
  const auto& request = input.request;
  auto prepared = runner.PreparePrompt(request);
  if (!prepared)
    throw std::runtime_error("runner refused prompt");
  report["input_ids"] = Array(prepared->tokens);
  report["rendered_prompt"] = *runner.RenderPrompt(request);
  if (prepared->tokens.size() + input.maximum > context)
    throw std::invalid_argument("context does not fit requested generation");
  // Every call owns a fresh ledger, adapter, slot, state and sampler. Only
  // the production runner's immutable weights and reusable scratch persist.
  const std::size_t gib = std::size_t{1} << 30U;
  c::ResourceLedger ledger({8 * gib, 8 * gib, gib, 8 * gib});
  auto resources = runner.CreateComponentCacheResources(ledger, 0);
  Guard guard;
  auto slot = resources->adapter->CreateSlot(guard);
  auto state = runner.BindComponentState(*resources->adapter, *slot);
  state->SetPrefillPromptEnd(prepared->tokens.size());
  const auto prefill_begin = std::chrono::steady_clock::now();
  const auto prefill =
      runner.Prefill(*state, prepared->tokens, 0,
                     runner.Descriptor().scheduling.pass_tokens);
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
  auto token_logprobs = j::Value::array();
  bool eos = false;
  const auto decode_begin = std::chrono::steady_clock::now();
  while (generated.size() < input.maximum) {
    const auto step = runner.DecodeStep(*state, input.maximum - generated.size(),
                                        sampler);
    if (step.failure)
      std::rethrow_exception(step.failure);
    for (const auto& selection : step.selections) {
      if (!selection.logprobs ||
          selection.logprobs->selected.token != selection.token)
        throw std::runtime_error("selection omitted its actual token logprob");
      generated.push_back(selection.token);
      token_logprobs.push_back(Logprobs(*selection.logprobs, false));
      sampler.Accept(selection.token);
    }
    if (step.stop) {
      if (!step.terminal_logprobs)
        throw std::runtime_error("terminal selection omitted EOS ID");
      generated.push_back(step.terminal_logprobs->selected.token);
      token_logprobs.push_back(Logprobs(*step.terminal_logprobs, true));
      eos = true;
      break;
    }
    if (step.selections.empty())
      throw std::runtime_error("decode made no progress");
  }
  report["seconds_decode"] = Seconds(decode_begin);
  report["generated_ids"] = Array(generated);
  report["token_logprobs"] = std::move(token_logprobs);
  report["decoded_with_special_tokens"] = runner.Decode(generated);
  report["finish"] = eos ? "eos" : "length";
  report["status"] = "complete";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: hymemory_runner_probe MODEL_DIR REQUEST_JSON "
                 "MAX_TOKENS OUTPUT_JSON\n"
              << "REQUEST_JSON is one request or a nonempty array of cases. "
                 "Array cases may lower MAX_TOKENS with max_new_tokens.\n";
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
    if (!file)
      throw std::runtime_error("cannot finish correctness evidence");
  };
  try {
    const auto maximum = std::stoull(argv[3]);
    if (!maximum || maximum > 16384)
      throw std::invalid_argument("invalid output limit");
    const auto input = hymemory::ReadJson(argv[2]);
    const bool batch = input.is_array();
    std::vector<ProbeCase> cases;
    if (batch) {
      if (input.items().empty())
        throw std::invalid_argument("request case array must be nonempty");
      report["schema"] = "hymemory.runner-batch-reference.v1";
      report["cases"] = j::Value::array();
      for (const auto& item : input.items())
        cases.push_back(ParseCase(item, maximum, true));
      report["case_count"] = static_cast<unsigned long long>(cases.size());
      report["completed_cases"] = 0;
    } else {
      cases.push_back(ParseCase(input, maximum, false));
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
    if (batch) {
      for (std::size_t index = 0; index < cases.size(); ++index) {
        auto current = j::Value::object();
        current["status"] = "running";
        current["case_index"] = static_cast<unsigned long long>(index);
        if (!cases[index].name.empty())
          current["name"] = cases[index].name;
        current["max_new_tokens"] =
            static_cast<unsigned long long>(cases[index].maximum);
        try {
          RunCase(*runner, cases[index], options.max_context, current);
        } catch (const std::exception& failure) {
          current["status"] = "failed";
          current["error"] = failure.what();
          report["cases"].push_back(std::move(current));
          throw;
        }
        report["cases"].push_back(std::move(current));
        report["completed_cases"] = static_cast<unsigned long long>(index + 1);
        save();
      }
    } else {
      RunCase(*runner, cases.front(), options.max_context, report);
    }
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
