#include "tokenizer.hpp"

#include <algorithm>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "tokenizer_bridge.h"

namespace hymemory {
namespace {
using Json = gufo::json::Value;

std::string Take(HyMemoryBytes bytes) {
  std::string result;
  if (bytes.len)
    result.assign(reinterpret_cast<const char*>(bytes.data), bytes.len);
  hymemory_bytes_free(bytes);
  return result;
}
void Check(int code, HyMemoryBytes error) {
  auto message = Take(error);
  if (code != 0)
    throw std::runtime_error("HyMemory tokenizer: " + message);
}
const std::uint8_t* Bytes(std::string_view value) {
  return reinterpret_cast<const std::uint8_t*>(value.data());
}
std::string Role(gufo::ext::ChatRole role) {
  switch (role) {
    case gufo::ext::ChatRole::kSystem:
      return "system";
    case gufo::ext::ChatRole::kDeveloper:
      return "developer";
    case gufo::ext::ChatRole::kUser:
      return "user";
    case gufo::ext::ChatRole::kAssistant:
      return "assistant";
    case gufo::ext::ChatRole::kTool:
      return "tool";
  }
  throw std::invalid_argument("HyMemory: invalid chat role");
}
Json Context(const gufo::ext::ChatRequest& request, bool generation) {
  if (request.messages.empty())
    throw std::invalid_argument("Hy-Memory chat has no messages");
  if (!request.tools.empty() || !request.forced_tool_name.empty() ||
      request.tool_choice == gufo::ext::ChatRequest::ToolChoice::kRequired)
    throw std::invalid_argument("Hy-Memory does not provide tool calling");
  if (request.reasoning.preserve_thinking.value_or(false))
    throw std::invalid_argument(
        "Hy-Memory does not preserve previous reasoning");
  Json context = Json::object();
  context["add_generation_prompt"] = generation;
  std::string effort = "no_think";
  if (request.reasoning.effort) {
    switch (*request.reasoning.effort) {
      case gufo::ReasoningEffort::kMinimal:
      case gufo::ReasoningEffort::kLow:
        effort = "low";
        break;
      default:
        effort = "high";
    }
  } else if (request.reasoning.enabled.value_or(false)) {
    effort = "high";
  }
  if (request.reasoning.enabled == false)
    effort = "no_think";
  context["reasoning_effort"] = effort;
  Json messages = Json::array();
  for (const auto& message : request.messages) {
    if (!message.images.empty())
      throw std::invalid_argument("Hy-Memory accepts text only");
    if (message.role == gufo::ext::ChatRole::kTool ||
        !message.tool_calls.empty() || !message.tool_call_id.empty())
      throw std::invalid_argument("Hy-Memory does not provide tool calling");
    if (message.role == gufo::ext::ChatRole::kDeveloper)
      throw std::invalid_argument("Hy-Memory's template has no developer role");
    Json item = Json::object();
    item["role"] = Role(message.role);
    item["content"] = message.content + message.framing_suffix;
    if (!message.thought.empty())
      item["reasoning_content"] = message.thought;
    messages.push_back(std::move(item));
  }
  context["messages"] = std::move(messages);
  return context;
}
}  // namespace

struct Tokenizer::Impl {
  HyMemoryTokenizerHandle* handle = nullptr;
  mutable std::once_flag pieces_once;
  mutable std::vector<std::string> pieces;
  ~Impl() { hymemory_tokenizer_close(handle); }
};
Tokenizer::Tokenizer(const std::filesystem::path& model_dir)
    : impl_(std::make_unique<Impl>()) {
  HyMemoryBytes error{};
  const auto path = model_dir.string();
  impl_->handle = hymemory_tokenizer_open(Bytes(path), path.size(), &error);
  Check(impl_->handle ? 0 : -1, error);
}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
std::vector<std::int32_t> Tokenizer::Encode(std::string_view text,
                                            bool special) const {
  HyMemoryIds ids{};
  HyMemoryBytes error{};
  const auto code = hymemory_tokenizer_encode(
      impl_->handle, Bytes(text), text.size(), special, &ids, &error);
  Check(code, error);
  std::vector<std::int32_t> result;
  if (ids.len)
    result.assign(ids.data, ids.data + ids.len);
  hymemory_ids_free(ids);
  return result;
}
std::string Tokenizer::Decode(std::span<const std::int32_t> ids,
                              bool skip_special) const {
  HyMemoryBytes out{}, error{};
  const auto code = hymemory_tokenizer_decode(
      impl_->handle, ids.data(), ids.size(), skip_special, &out, &error);
  Check(code, error);
  return Take(out);
}
std::uint32_t Tokenizer::VocabularySize() const {
  return hymemory_tokenizer_vocab_size(impl_->handle);
}
std::int32_t Tokenizer::TokenId(std::string_view spelling) const {
  return hymemory_tokenizer_token_id(impl_->handle, Bytes(spelling),
                                     spelling.size());
}
bool Tokenizer::IsStop(std::int32_t id) const {
  return hymemory_tokenizer_is_stop(impl_->handle, id) != 0;
}
const std::vector<std::string>& Tokenizer::Pieces() const {
  std::call_once(impl_->pieces_once, [&] {
    std::vector<std::string> pieces;
    pieces.reserve(VocabularySize());
    for (std::uint32_t id = 0; id < VocabularySize(); ++id) {
      HyMemoryBytes out{}, error{};
      const auto code =
          hymemory_tokenizer_piece(impl_->handle, id, &out, &error);
      Check(code, error);
      pieces.push_back(Take(out));
    }
    impl_->pieces = std::move(pieces);
  });
  return impl_->pieces;
}
std::string Tokenizer::RenderChatJson(std::string_view json) const {
  HyMemoryBytes out{}, error{};
  const auto code = hymemory_tokenizer_render(impl_->handle, Bytes(json),
                                              json.size(), &out, &error);
  Check(code, error);
  return Take(out);
}
std::string Tokenizer::RenderChat(const gufo::ext::ChatRequest& request,
                                  bool generation) const {
  return RenderChatJson(
      Context(request, generation).dump(Json::Numbers::kAsParsed));
}
}  // namespace hymemory
