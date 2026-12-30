#include "src/models/minicpm5_moe/probe.hpp"

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/minicpm5_moe/config.hpp"

namespace gufo::models::minicpm5 {
namespace {

bool IsQuantWeight(core::GgmlType type) {
  return type == core::GgmlType::kQ4_K || type == core::GgmlType::kQ5_K ||
         type == core::GgmlType::kQ6_K;
}

bool ExpectTensor(const core::GgufReader& reader, const std::string& name,
                  bool quant, std::initializer_list<std::uint64_t> dims) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr || !tensor->sized) {
    return false;
  }
  if (quant ? !IsQuantWeight(tensor->type)
            : tensor->type != core::GgmlType::kF32) {
    return false;
  }
  if (tensor->dimensions.size() != dims.size()) {
    return false;
  }
  std::size_t i = 0;
  for (const auto dim : dims) {
    if (tensor->dimensions[i++] != dim) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool ProbeMinicpm5Gguf(const core::GgufReader& reader) {
  std::string error;
  const auto config = ParseConfig(reader, &error);
  if (!config) {
    return false;
  }
  const auto& c = *config;
  const std::uint64_t e = c.n_embd;
  const std::uint64_t ff = c.n_ff;
  const std::uint64_t ff_exp = c.n_ff_exp;
  const std::uint64_t q_dim = c.n_head * c.head_dim;
  const std::uint64_t kv_dim = c.n_head_kv * c.head_dim;
  const std::uint64_t n_expert = c.n_expert;

  if (!ExpectTensor(reader, "token_embd.weight", true, {e, c.n_vocab}) ||
      !ExpectTensor(reader, "output_norm.weight", false, {e}) ||
      !ExpectTensor(reader, "output.weight", true, {e, c.n_vocab})) {
    return false;
  }
  for (std::uint32_t l = 0; l < c.n_layers; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    if (!ExpectTensor(reader, b + "attn_norm.weight", false, {e}) ||
        !ExpectTensor(reader, b + "attn_q.weight", true, {e, q_dim}) ||
        !ExpectTensor(reader, b + "attn_k.weight", true, {e, kv_dim}) ||
        !ExpectTensor(reader, b + "attn_v.weight", true, {e, kv_dim}) ||
        !ExpectTensor(reader, b + "attn_gate.weight", true, {e, q_dim}) ||
        !ExpectTensor(reader, b + "attn_output.weight", true, {q_dim, e}) ||
        !ExpectTensor(reader, b + "ffn_norm.weight", false, {e})) {
      return false;
    }
    if (l < c.n_dense_lead) {
      if (!ExpectTensor(reader, b + "ffn_gate.weight", true, {e, ff}) ||
          !ExpectTensor(reader, b + "ffn_up.weight", true, {e, ff}) ||
          !ExpectTensor(reader, b + "ffn_down.weight", true, {ff, e})) {
        return false;
      }
    } else {
      if (!ExpectTensor(reader, b + "ffn_gate_inp.weight", false,
                        {e, n_expert}) ||
          !ExpectTensor(reader, b + "exp_probs_b.bias", false, {n_expert}) ||
          !ExpectTensor(reader, b + "ffn_gate_exps.weight", true,
                        {e, ff_exp, n_expert}) ||
          !ExpectTensor(reader, b + "ffn_up_exps.weight", true,
                        {e, ff_exp, n_expert}) ||
          !ExpectTensor(reader, b + "ffn_down_exps.weight", true,
                        {ff_exp, e, n_expert}) ||
          !ExpectTensor(reader, b + "ffn_gate_shexp.weight", true,
                        {e, ff_exp}) ||
          !ExpectTensor(reader, b + "ffn_up_shexp.weight", true,
                        {e, ff_exp}) ||
          !ExpectTensor(reader, b + "ffn_down_shexp.weight", true,
                        {ff_exp, e})) {
        return false;
      }
    }
  }
  return true;
}

bool ProbeMinicpm5(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    if (!std::filesystem::is_regular_file(path)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path, &error);
    return reader != nullptr && ProbeMinicpm5Gguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::minicpm5