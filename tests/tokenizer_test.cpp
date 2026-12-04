#include "hymemory/tokenizer.hpp"

#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <iostream>
#include <iterator>
#include <stdexcept>

using Json = gufo::json::Value;
namespace {
const Json& Get(const Json& value, const char* key) {
  const auto* found = value.find(key);
  if (!found)
    throw std::runtime_error(std::string("fixture missing ") + key);
  return *found;
}
std::vector<std::int32_t> Ids(const Json& value) {
  std::vector<std::int32_t> out;
  for (const auto& id : value.items())
    out.push_back(static_cast<std::int32_t>(id.as_size()));
  return out;
}
void Require(bool pass, const std::string& message) {
  if (!pass)
    throw std::runtime_error(message);
}
}  // namespace
// CPU-only integration: MODEL_DIR independent-oracle.json [more fixtures...]
int main(int argc, char** argv) {
  try {
    if (argc < 3)
      throw std::runtime_error(
          "usage: hymemory_tokenizer_test MODEL_DIR FIXTURE...");
    const char* model = argv[1];
    int first_fixture = 2;
    if (argc == 4 && std::string(argv[1]) == "--from-env") {
      model = std::getenv(argv[2]);
      if (!model || !*model) {
        std::cout << "Set " << argv[2]
                  << " to the original BF16 model directory\n";
        return 77;
      }
      first_fixture = 3;
    }
    hymemory::Tokenizer tokenizer(model);
    std::size_t cases = 0;
    for (int file = first_fixture; file < argc; ++file) {
      std::ifstream in(argv[file]);
      if (!in)
        throw std::runtime_error("cannot read fixture");
      const auto root = gufo::json::parse(
          std::string(std::istreambuf_iterator<char>(in), {}));
      for (const auto& test : Get(root, "encode").items()) {
        const auto text = Get(test, "text").str();
        const auto ids = tokenizer.Encode(text, Get(test, "special").as_bool());
        Require(ids == Ids(Get(test, "ids")), "encoding mismatch: " + text);
        const auto decoded = Get(test, "decoded").str();
        Require(tokenizer.Decode(ids) == decoded, "decode mismatch: " + text);
        Require(tokenizer.Decode(ids, true) ==
                    Get(test, "decoded_skip_special").str(),
                "skip-special decode mismatch");
        if (decoded == text) {
          std::string pieces;
          for (auto id : ids)
            pieces += tokenizer.Pieces().at(id);
          Require(pieces == text,
                  "raw constraint bytes differ from UTF-8 input");
        }
        ++cases;
      }
      for (const auto& test : Get(root, "chat").items()) {
        const auto rendered = tokenizer.RenderChatJson(
            Get(test, "context").dump(Json::Numbers::kAsParsed));
        Require(rendered == Get(test, "rendered").str(),
                "template mismatch: " + Get(test, "name").str());
        if (const auto* ids = test.find("ids"))
          Require(tokenizer.Encode(rendered, false) == Ids(*ids),
                  "chat encoding mismatch");
        ++cases;
      }
    }
    const auto eos = tokenizer.TokenId("<eos:6124c78e>");
    Require(eos >= 0 && tokenizer.IsStop(eos), "missing EOS stop");
    Require(
        tokenizer.Decode(std::vector<std::int32_t>{eos}) == "<eos:6124c78e>",
        "EOS was stripped");
    Require(!tokenizer.IsStop(120026), "eod placeholder was confused with EOS");
    Require(tokenizer.VocabularySize() == 120818,
            "padded model rows became tokenizer tokens");
    gufo::ext::ChatMessage message(gufo::ext::ChatRole::kUser,
                                   "Extract facts: Alice lives in ");
    message.framing_suffix = "Paris.";
    gufo::ext::ChatRequest request({message});
    const auto context = gufo::json::parse(
        R"({"messages":[{"role":"user","content":"Extract facts: Alice lives in Paris."}],"add_generation_prompt":true})");
    Require(tokenizer.RenderChat(request) ==
                tokenizer.RenderChatJson(context.dump()),
            "server-authored framing suffix was dropped");
    auto rejects = [&](const gufo::ext::ChatRequest& invalid) {
      try {
        (void)tokenizer.RenderChat(invalid);
      } catch (const std::invalid_argument&) {
        return;
      }
      throw std::runtime_error("unsupported request was silently accepted");
    };
    auto invalid = request;
    invalid.messages[0].images.push_back(
        {0, {}, gufo::ext::ChatMessage::ImageDetail::kAuto});
    rejects(invalid);
    invalid = request;
    invalid.messages[0].role = gufo::ext::ChatRole::kDeveloper;
    rejects(invalid);
    invalid = request;
    invalid.messages[0].role = gufo::ext::ChatRole::kTool;
    rejects(invalid);
    invalid = request;
    invalid.reasoning.preserve_thinking = true;
    rejects(invalid);
    invalid = request;
    invalid.tools.push_back({"lookup", "Find a fact", "{}", ""});
    rejects(invalid);
    request.reasoning.enabled = true;
    auto reasoning_context = context;
    reasoning_context["reasoning_effort"] = "high";
    Require(tokenizer.RenderChat(request) ==
                tokenizer.RenderChatJson(reasoning_context.dump()),
            "reasoning-on does not use native high effort");
    request.reasoning.effort = gufo::ReasoningEffort::kMinimal;
    reasoning_context["reasoning_effort"] = "low";
    Require(tokenizer.RenderChat(request) ==
                tokenizer.RenderChatJson(reasoning_context.dump()),
            "minimal effort does not map to native low effort");
    request.reasoning.enabled = false;
    reasoning_context["reasoning_effort"] = "no_think";
    Require(tokenizer.RenderChat(request) ==
                tokenizer.RenderChatJson(reasoning_context.dump()),
            "explicit reasoning-off did not override effort");
    std::cout << cases << " independent tokenizer/template cases passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
