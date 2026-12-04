#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::ext {
struct ChatRequest;
}

namespace hymemory {

// CPU-only Hugging Face tokenizers 0.23.1. No Python, network or GPU at
// runtime.
class Tokenizer {
public:
  explicit Tokenizer(const std::filesystem::path& model_dir);
  ~Tokenizer();
  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  // `special` is HF's add_special_tokens, not permission to recognize a
  // special-token spelling. Recognition always follows tokenizer.json.
  [[nodiscard]] std::vector<std::int32_t> Encode(std::string_view text,
                                                 bool special = true) const;
  // Keep special tokens by default, including EOS and reasoning markup.
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> ids,
                                   bool skip_special = false) const;
  [[nodiscard]] std::uint32_t VocabularySize() const;
  [[nodiscard]] std::int32_t TokenId(std::string_view spelling) const;
  [[nodiscard]] bool IsStop(std::int32_t id) const;
  // Raw decoder bytes, including incomplete UTF-8 fragments. Do not use
  // Decode({id}) for constraint vocabulary pieces: HF replaces those fragments.
  [[nodiscard]] const std::vector<std::string>& Pieces() const;

  // Execute the model directory's unmodified chat_template.jinja. The JSON
  // variant accepts HF template variables (messages, tools, controls, etc.)
  // and is also used by the independent template conformance fixtures.
  [[nodiscard]] std::string RenderChatJson(std::string_view context_json) const;
  [[nodiscard]] std::string RenderChat(const gufo::ext::ChatRequest& request,
                                       bool add_generation_prompt = true) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace hymemory
