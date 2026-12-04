// Adapted and modified for Tencent HYV3 from the Apache-2.0 Granite extension.
// See UPSTREAM.md for provenance.
#include "runner.hpp"

#include <algorithm>
#include <cstdio>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/experimental/admission_query.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/sampling.hpp>
#include <mutex>
#include <stdexcept>

#include "model_files.hpp"
#include "native_ops.hpp"
#include "session.hpp"
#include "tokenizer.hpp"

namespace hymemory {
namespace e = gufo::ext;
namespace s = gufo::sampling;
namespace {
using Token = e::TextRunnerToken;

std::vector<Token> CheckedTokens(const std::vector<std::int32_t>& ids) {
  std::vector<Token> result;
  result.reserve(ids.size());
  for (const auto id : ids) {
    if (id < 0 || id >= 120832)
      throw std::invalid_argument("invalid Hy-Memory token ID");
    result.push_back(static_cast<Token>(id));
  }
  return result;
}

struct RunnerState final : e::TextRunnerState {
  RunnerState(HyMemorySlot& value, HyMemoryAdapter& owner)
      : slot(value), adapter(owner) {}
  void Invalidate() noexcept override {
    if (!adapter.Invalidate(slot))
      std::fprintf(
          stderr,
          "Hy-Memory state invalidation failed: device work did not settle\n");
  }
  std::shared_ptr<gufo::mem::StateAccount> state_account() const override {
    return slot.Account();
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  e::TextRunnerMeasuredResources MeasuredResources() const noexcept override {
    return {.per_request_state_bytes = slot.memory->allocated_bytes(),
            .temporary_scratch_bytes = std::nullopt};
  }
  HyMemorySlot& slot;
  HyMemoryAdapter& adapter;
  CancellationCheck cancelled;
};
RunnerState& State(e::TextRunnerState& state) {
  return dynamic_cast<RunnerState&>(state);
}
const RunnerState& State(const e::TextRunnerState& state) {
  return dynamic_cast<const RunnerState&>(state);
}

class Runner final : public e::HipTextModelRunner {
public:
  Runner(const e::TextRunnerOptions& options, std::shared_ptr<ModelFiles> files)
      : files_(std::move(files)),
        tokenizer_(options.model_path),
        text_(files_->Lookup(), TextConfig{}, files_->WeightUploadRegions()) {
    context_ = options.max_context ? options.max_context : 16384;
    if (tokenizer_.VocabularySize() > text_.config().vocabulary)
      throw std::invalid_argument(
          "Hy-Memory tokenizer exceeds checkpoint vocabulary");
    layout_ = std::make_shared<SessionLayout>(text_.config(), context_);
    // The byte layout stays v1, but pre-fix PV frontiers are not numerically
    // compatible with the head-major one-query PV profile.
    const auto material = std::string("hymemory-bf16-v2\n") +
                          files_->Identity() +
                          "\ncontext=" + std::to_string(context_) + "\n";
    identity_.assign(material.begin(), material.end());
    device_argmax_.Resize(sizeof(Token));
    host_logits_.resize(text_.config().vocabulary);
  }

  e::TextRunnerDescriptor Descriptor() const override {
    s::TextSamplingValues greedy;
    greedy.temperature = 0.F;
    return {
        .model_id = "hy-memory-30b-a3b",
        .state_abi = "hymemory-bf16-v1",
        .max_context = static_cast<std::uint32_t>(context_),
        .capabilities = {.incremental_prefill = false,
                         .final_token_advance_required = true,
                         .incremental_text_is_exact = true,
                         .prefill_alignment = context_},
        .sampling_defaults = s::TextSamplingDefaults{greedy, greedy, greedy},
        .scheduling = {context_, 1, 1}};
  }
  e::TextRunnerResourceClaim ResourceClaim() const override {
    const auto state =
        layout_->declaration.Bytes(gufo::mem::StateBytes::kPages);
    const auto demand =
        gufo::mem::DemandMapped()
            ? layout_->declaration.ContextBytes(gufo::mem::StateBytes::kPages)
            : 0;
    const auto scratch = text_.ScratchBytesForRows(context_, context_ + 8, 1) +
                         context_ * sizeof(Token) + sizeof(Token) +
                         host_logits_.size() * sizeof(float);
    const auto memory = gufo::hip::QueryAdmissionMemory();
    return {.resident_weights_bytes = text_.ResidentBytes(),
            .state_capacity_bytes =
                memory ? std::optional<std::size_t>(memory->free_bytes)
                       : std::nullopt,
            .per_request_state_bytes = state,
            .temporary_scratch_bytes = scratch,
            .retained_snapshot_capacity_bytes = std::size_t{1} << 30U,
            .retained_snapshot_ceiling_bytes = std::size_t{8} << 30U,
            .requires_device_runtime_lock = true,
            .prompt_state_bytes_per_token =
                layout_->RowBytes() * 2 * text_.config().layers,
            .prompt_admission_budget_bytes = std::nullopt,
            .prompt_admission_available_bytes = {},
            .demand_mapped_state_bytes = demand};
  }
  std::vector<e::TextExecutionPlan> SupportedPlans() const override {
    return {{e::TextExecutionPlanKind::kSerial, 1}};
  }
  std::shared_ptr<const s::ConstraintVocabulary> BuildConstraintVocabulary()
      const override {
    return std::make_shared<s::ConstraintVocabulary>(
        tokenizer_.VocabularySize(), [&](std::uint32_t id) {
          return s::ConstraintVocabulary::Piece{tokenizer_.Pieces().at(id),
                                                tokenizer_.IsStop(id)};
        });
  }
  std::uint32_t VocabularySize() const override {
    return tokenizer_.VocabularySize();
  }
  std::vector<Token> Tokenize(std::string_view text) const override {
    return CheckedTokens(tokenizer_.Encode(text, false));
  }
  std::optional<std::vector<Token>> RenderAndTokenize(
      const e::ChatRequest& request) const override {
    if (!request.tools.empty())
      throw std::invalid_argument("Hy-Memory does not support tool calling");
    for (const auto& message : request.messages)
      if (!message.images.empty() || !message.tool_calls.empty() ||
          message.role == e::ChatRole::kTool)
        throw std::invalid_argument(
            "Hy-Memory supports text conversation input only");
    auto result =
        CheckedTokens(tokenizer_.Encode(tokenizer_.RenderChat(request), false));
    if (result.empty() || result.size() > context_)
      throw std::invalid_argument(
          "Hy-Memory prompt does not fit configured context");
    return result;
  }
  std::optional<std::string> RenderPrompt(
      const e::ChatRequest& request) const override {
    return tokenizer_.RenderChat(request);
  }
  e::InitialOutputState InitialOutputState(
      const e::ChatRequest& request) const override {
    const bool thinking = request.reasoning.enabled.value_or(
        request.reasoning.effort.has_value());
    return thinking ? e::InitialOutputState::kThought
                    : e::InitialOutputState::kTextAfterThought;
  }
  std::string Decode(std::span<const Token> tokens) const override {
    return tokenizer_.Decode(
        std::vector<std::int32_t>(tokens.begin(), tokens.end()), false);
  }

  std::unique_ptr<e::ComponentCacheResources> CreateComponentCacheResources(
      gufo::cache::ResourceLedger& ledger, std::size_t) const override {
    return Resources(ledger, 1);
  }
  std::unique_ptr<e::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      gufo::cache::ResourceLedger& ledger, std::size_t,
      std::size_t sessions) const override {
    return Resources(ledger, sessions);
  }
  std::unique_ptr<e::TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    return std::make_unique<RunnerState>(
        dynamic_cast<HyMemorySlot&>(slot),
        dynamic_cast<HyMemoryAdapter&>(adapter));
  }
  void ReconcileComponentState(e::TextRunnerState& value,
                               std::size_t position) const override {
    if (State(value).slot.position != position)
      throw std::logic_error("Hy-Memory restored checkpoint frontier mismatch");
  }
  bool HasDecodeFrontier(const e::TextRunnerState& value) const override {
    return State(value).slot.logits_ready;
  }
  bool CanContinue(const e::TextRunnerState& value,
                   std::size_t prompt_tokens) const override {
    const auto& slot = State(value).slot;
    return slot.logits_ready && slot.position == slot.prompt_tokens &&
           prompt_tokens == slot.prompt_tokens;
  }
  std::size_t CheckpointPosition(
      const e::TextRunnerState& value) const override {
    return State(value).slot.position;
  }
  e::TextPrefillStep Prefill(e::TextRunnerState& value,
                             std::span<const Token> prompt, std::size_t offset,
                             std::size_t budget) const override {
    auto& state = State(value);
    auto& slot = state.slot;
    if (offset != slot.position || offset || prompt.empty() ||
        budget < prompt.size() || prompt.size() > context_)
      throw std::invalid_argument(
          "Hy-Memory requires whole-prompt prefill within configured context");
    if (state.cancelled && state.cancelled())
      throw std::runtime_error("generation cancelled");
    std::lock_guard lock(execution_mutex_);
    slot.GuardExecution(0, prompt.size());
    UploadTokens(prompt, slot.stream);
    const auto* embeddings =
        text_.Embed(static_cast<const Token*>(device_tokens_.data()),
                    prompt.size(), false, slot.stream);
    const auto output =
        text_.Forward(embeddings, prompt.size(), 0, slot.TargetKv(), false,
                      slot.stream, [&](std::size_t) {
                        if (state.cancelled && state.cancelled())
                          throw std::runtime_error("generation cancelled");
                      });
    SaveFrontier(slot, output, prompt.size() - 1);
    native::Check(hipStreamSynchronize(slot.stream),
                  "finish Hy-Memory prefill");
    slot.position = slot.prompt_tokens = prompt.size();
    slot.logits_ready = true;
    return {prompt.size(), true};
  }
  e::TextDecodeSelection SelectNext(e::TextRunnerState& value,
                                    s::SamplerState& sampler) const override {
    std::lock_guard lock(execution_mutex_);
    auto& state = State(value);
    if (!state.slot.logits_ready)
      throw std::logic_error("Hy-Memory decode without logits");
    return Select(state.slot, sampler, value.stop_at_eos());
  }
  void Advance(e::TextRunnerState& value, Token token) const override {
    auto& state = State(value);
    auto& slot = state.slot;
    std::lock_guard lock(execution_mutex_);
    if (slot.position >= context_ || token >= text_.config().vocabulary)
      throw std::invalid_argument(
          "Hy-Memory decode exceeds context or vocabulary");
    if (state.cancelled && state.cancelled())
      throw std::runtime_error("generation cancelled");
    slot.GuardExecution(slot.position, slot.position + 1);
    UploadTokens(std::span(&token, 1), slot.stream);
    const auto* embeddings =
        text_.Embed(static_cast<const Token*>(device_tokens_.data()), 1, false,
                    slot.stream);
    const auto output = text_.Forward(embeddings, 1, slot.position,
                                      slot.TargetKv(), false, slot.stream);
    SaveFrontier(slot, output, 0);
    native::Check(hipStreamSynchronize(slot.stream), "finish Hy-Memory decode");
    ++slot.position;
    slot.logits_ready = true;
  }

private:
  std::unique_ptr<e::ComponentCacheResources> Resources(
      gufo::cache::ResourceLedger& ledger, std::size_t sessions) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return e::HostSnapshotCeilingBytes(); };
    const auto transfers = gufo::hip::PlanComponentTransfers(sessions);
    hooks.transfer_streams = transfers.native_streams;
    hooks.transfer_leases = transfers.leases;
    hooks.warn = [](std::string_view message) {
      std::fprintf(stderr, "[hymemory cache] %.*s\n", int(message.size()),
                   message.data());
    };
    hooks.info = hooks.warn;
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<HyMemoryAdapter>(layout_, identity_), ledger,
        std::move(hooks));
  }
  void UploadTokens(std::span<const Token> tokens, hipStream_t stream) const {
    device_tokens_.Resize(tokens.size_bytes());
    native::Check(
        hipMemcpyAsync(device_tokens_.data(), tokens.data(),
                       tokens.size_bytes(), hipMemcpyHostToDevice, stream),
        "upload Hy-Memory input tokens");
  }
  void SaveFrontier(HyMemorySlot& slot, const TextOutput& output,
                    std::size_t row) const {
    const auto* hidden =
        static_cast<const std::uint16_t*>(output.normalized_hidden) +
        row * text_.config().hidden;
    const auto* logits =
        output.logits +
        (output.logit_rows == 1 ? 0 : row * text_.config().vocabulary);
    native::Check(
        hipMemcpyAsync(slot.Hidden(), hidden, text_.config().hidden * 2,
                       hipMemcpyDeviceToDevice, slot.stream),
        "save Hy-Memory hidden frontier");
    native::Check(hipMemcpyAsync(slot.Logits(), logits,
                                 host_logits_.size() * sizeof(float),
                                 hipMemcpyDeviceToDevice, slot.stream),
                  "save Hy-Memory logit frontier");
  }
  e::TextDecodeSelection Select(const HyMemorySlot& slot,
                                s::SamplerState& sampler,
                                bool stop_at_eos) const {
    if (!sampler.config().logprobs &&
        sampler.config().can_use_unmodified_argmax()) {
      native::Argmax(slot.Logits(), static_cast<Token*>(device_argmax_.data()),
                     1, tokenizer_.VocabularySize(), slot.stream);
      Token token = 0;
      native::Check(hipMemcpyAsync(&token, device_argmax_.data(), sizeof(token),
                                   hipMemcpyDeviceToHost, slot.stream),
                    "read Hy-Memory argmax");
      native::Check(hipStreamSynchronize(slot.stream),
                    "finish Hy-Memory argmax");
      if (token < tokenizer_.VocabularySize() &&
          sampler.CanSelectArgmax(token)) {
        const auto stop = stop_at_eos && tokenizer_.IsStop(token);
        return {.stop = stop,
                .token = token,
                .piece = stop ? std::string{} : tokenizer_.Pieces().at(token),
                .logprobs = std::nullopt};
      }
    }
    native::Check(hipMemcpyAsync(host_logits_.data(), slot.Logits(),
                                 host_logits_.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, slot.stream),
                  "read Hy-Memory logits");
    native::Check(hipStreamSynchronize(slot.stream),
                  "finish Hy-Memory logit read");
    const auto valid_logits =
        std::span<const float>(host_logits_).first(tokenizer_.VocabularySize());
    const auto token = sampler.Sample(valid_logits);
    const auto stop = stop_at_eos && tokenizer_.IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : tokenizer_.Pieces().at(token),
            .logprobs = s::CollectLogprobs(valid_logits, token,
                                           sampler.config().logprobs)};
  }
  std::shared_ptr<ModelFiles> files_;
  Tokenizer tokenizer_;
  mutable TextDecoder text_;
  std::shared_ptr<const SessionLayout> layout_;
  std::size_t context_{};
  gufo::cache::Identity identity_;
  mutable std::mutex execution_mutex_;
  mutable native::DeviceBuffer device_tokens_, device_argmax_;
  mutable std::vector<float> host_logits_;
};
}  // namespace

std::shared_ptr<e::TextModelRunner> CreateRunner(
    const e::TextRunnerOptions& options, std::string* error) {
  try {
    // Reject unsupported controls before constructing the GPU runner or
    // uploading the complete checkpoint.
    if (options.enable_yarn)
      throw std::invalid_argument("Hy-Memory does not implement YaRN");
    if (options.speculative.backend != e::TextSpeculativeBackend::kDisabled)
      throw std::invalid_argument(
          "Hy-Memory checkpoint has no trained speculative head");
    auto files = std::make_shared<ModelFiles>(options.model_path);
    const auto context = options.max_context ? options.max_context : 16384;
    if (context > files->config().member_size("max_position_embeddings"))
      throw std::invalid_argument(
          "Hy-Memory context exceeds model configuration");
    return std::make_shared<Runner>(options, std::move(files));
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}
}  // namespace hymemory
