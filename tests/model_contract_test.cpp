#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hymemory/model_files.hpp"

namespace {
namespace j = gufo::json;
struct Mutation {
  std::vector<std::string> path;
  std::string replacement;
};
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("expected original Hy-Memory config fixture");
    const auto original = hymemory::ReadJson(argv[1]);
    hymemory::ValidateConfig(original);
    const std::vector<Mutation> changes{
        {{"model_type"}, "\"hy_v4_flash\""},
        {{"hidden_act"}, "\"gelu\""},
        {{"attention_bias"}, "true"},
        {{"mlp_bias"}, "true"},
        {{"tie_word_embeddings"}, "true"},
        {{"qk_norm"}, "false"},
        {{"moe_router_enable_expert_bias"}, "false"},
        {{"moe_router_use_sigmoid"}, "false"},
        {{"route_norm"}, "false"},
        {{"enable_lm_head_fp32"}, "false"},
        {{"enable_moe_fp32_combine"}, "false"},
        {{"hidden_size"}, "4096"},
        {{"hidden_size"}, "2048.5"},
        {{"hidden_size"}, "\"2048\""},
        {{"hidden_size"}, "null"},
        {{"num_hidden_layers"}, "47"},
        {{"num_attention_heads"}, "16"},
        {{"num_key_value_heads"}, "8"},
        {{"head_dim"}, "64"},
        {{"vocab_size"}, "120833"},
        {{"intermediate_size"}, "8192"},
        {{"expert_hidden_dim"}, "1536"},
        {{"moe_intermediate_size"}, "768"},
        {{"num_experts"}, "256"},
        {{"num_experts_per_tok"}, "4"},
        {{"num_shared_experts"}, "2"},
        {{"first_k_dense_replace"}, "0"},
        {{"num_nextn_predict_layers"}, "1"},
        {{"bos_token_id"}, "120001"},
        {{"eos_token_id"}, "120026"},
        {{"eod_token_id"}, "120025"},
        {{"rms_norm_eps"}, "0.000001"},
        {{"router_scaling_factor"}, "1.0"},
        {{"rope_parameters", "rope_type"}, "\"linear\""},
        {{"rope_parameters", "rope_theta"}, "10000000"},
        {{"rope_parameters"}, "null"},
        {{"mlp_layer_types"}, "[]"},
        {{"mlp_layer_types"}, "null"},
        {{"quantization_config"}, "{\"quant_method\":\"awq\"}"}};
    std::size_t rejected = 0;
    for (const auto& mutation : changes) {
      auto changed = original;
      auto* member = &changed;
      for (const auto& key : mutation.path)
        member = &(*member)[key];
      *member = j::parse(mutation.replacement);
      bool refused = false;
      try {
        hymemory::ValidateConfig(changed);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      if (!refused)
        throw std::runtime_error(
            "unsupported graph metadata accepted: " + mutation.path.back() +
            " = " + mutation.replacement);
      ++rejected;
    }
    auto changed = original;
    auto types = j::Value::array();
    for (unsigned i = 0; i < 48; ++i)
      types.push_back(i < 2 ? "dense" : "sparse");
    changed["mlp_layer_types"] = std::move(types);
    bool refused = false;
    try {
      hymemory::ValidateConfig(changed);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    if (!refused)
      throw std::runtime_error("wrong dense/sparse layer layout accepted");
    ++rejected;
    std::cout << "{\"status\":\"pass\",\"original_profiles\":1,"
                 "\"unsupported_profiles_rejected\":"
              << rejected << "}\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
