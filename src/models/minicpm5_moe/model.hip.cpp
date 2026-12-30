#include "src/models/minicpm5_moe/model.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/kernels/ops/attention.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/families/qwen/kernels/ops/norm_residual.hpp"
#include "src/families/qwen/kernels/ops/swiglu.hpp"
#include "src/families/qwen/kernels/ops/token.hpp"
#include "src/families/qwen/kernels/prefill_quant_gemm.hpp"
#include "src/families/qwen/hip_common/quant_ops.hpp"

namespace gufo::models::minicpm5 {
namespace {

constexpr std::size_t kQuantBlockElements = 256;
constexpr std::uint32_t kMaxBatch = 8192;
// Same LDS budget the qwen family batched attention checks on gfx1151.
constexpr std::size_t kLdsAttentionMaxSeq = 64 * 1024 / sizeof(float) - 256;

void CheckHip(hipError_t result, const char* what) {
  if (result != hipSuccess) {
    throw std::runtime_error(std::string("minicpm5_moe: ") + what + ": " +
                             hipGetErrorString(result));
  }
}

// Expert GEMM: 64x128 macro tile exposes enough blocks per expert while
// reusing each dequantized weight tile across 128 routed tokens (cutting
// expert weight traffic ~3x versus a 64x32 tile).
template <core::GgmlType WType, int kBN>
void LaunchExpertQuantGemmTile(const void* w, const void* x_q8, float* y,
                               std::size_t batch, std::size_t m, std::size_t k,
                               hipStream_t s) {
  constexpr int kBM = 64;
  const dim3 grid(static_cast<unsigned>((batch + kBN - 1) / kBN),
                  static_cast<unsigned>((m + kBM - 1) / kBM));
  ::gufo::hip::WKQuantA8BlockedWmmaGEMMKernel<kBM, kBN, 2, 4, 2, WType>
      <<<grid, 256, 0, s>>>(w, x_q8, y, batch, m, k);
}

template <core::GgmlType WType>
void LaunchExpertQuantGemmForType(const void* w, const void* x_q8, float* y,
                                  std::size_t batch, std::size_t m,
                                  std::size_t k, hipStream_t s) {
  if (batch < 160) {
    LaunchExpertQuantGemmTile<WType, 32>(w, x_q8, y, batch, m, k, s);
  } else {
    LaunchExpertQuantGemmTile<WType, 128>(w, x_q8, y, batch, m, k, s);
  }
}

void LaunchExpertQuantGemm(core::GgmlType type, const void* w,
                           const void* x_q8, float* y, std::size_t batch,
                           std::size_t m, std::size_t k, hipStream_t stream) {
  switch (type) {
    case core::GgmlType::kQ4_K:
      LaunchExpertQuantGemmForType<core::GgmlType::kQ4_K>(w, x_q8, y, batch, m,
                                                          k, stream);
      return;
    case core::GgmlType::kQ6_K:
      LaunchExpertQuantGemmForType<core::GgmlType::kQ6_K>(w, x_q8, y, batch, m,
                                                          k, stream);
      return;
    default:
      hip::LaunchBatchedQuantGEMMPreQuantized(type, w, x_q8, y, batch, m, k,
                                              stream);
      return;
  }
}

bool IsQuantWeightType(core::GgmlType type) {
  return type == core::GgmlType::kQ4_K || type == core::GgmlType::kQ5_K ||
         type == core::GgmlType::kQ6_K;
}

struct Tensor {
  const void* host{nullptr};
  void* dev{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint32_t m{1};         // output rows (per expert for expert tensors)
  std::uint32_t k{0};         // input columns
  std::uint32_t experts{1};   // ne2 for routed expert tensors
  std::size_t row_bytes{0};   // bytes of one row of k elements
  std::size_t bytes{0};       // total including experts
};

Tensor BindTensor(const core::GgufReader& reader, const std::string& name,
                  bool quant, std::uint64_t ne0, std::uint64_t ne1 = 0,
                  std::uint64_t ne2 = 0) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr || !tensor->sized || tensor->data == nullptr) {
    throw std::runtime_error("minicpm5_moe: missing tensor " + name);
  }
  const auto& dims = tensor->dimensions;
  const std::size_t want_dims = ne2 != 0 ? 3 : (ne1 != 0 ? 2 : 1);
  bool dims_ok = dims.size() == want_dims && dims[0] == ne0;
  if (dims_ok && ne1 != 0) {
    dims_ok = dims[1] == ne1;
  }
  if (dims_ok && ne2 != 0) {
    dims_ok = dims[2] == ne2;
  }
  if (!dims_ok) {
    throw std::runtime_error("minicpm5_moe: unexpected shape for " + name);
  }
  if (quant ? !IsQuantWeightType(tensor->type)
            : tensor->type != core::GgmlType::kF32) {
    throw std::runtime_error("minicpm5_moe: unexpected type " +
                             std::string(core::ToString(tensor->type)) +
                             " for " + name);
  }
  Tensor out;
  out.host = tensor->data;
  out.type = tensor->type;
  out.k = static_cast<std::uint32_t>(ne0);
  out.m = static_cast<std::uint32_t>(ne1 == 0 ? 1 : ne1);
  out.experts = static_cast<std::uint32_t>(ne2 == 0 ? 1 : ne2);
  if (quant) {
    out.row_bytes = core::QuantizedRowBytes(tensor->type, out.k);
  } else {
    out.row_bytes = static_cast<std::size_t>(out.k) * sizeof(float);
  }
  if (out.row_bytes == 0) {
    throw std::runtime_error("minicpm5_moe: unsupported quantization for " +
                             name);
  }
  out.bytes = out.row_bytes * out.m * out.experts;
  if (tensor->size_bytes != out.bytes) {
    throw std::runtime_error("minicpm5_moe: byte size mismatch for " + name);
  }
  return out;
}

struct LayerWeights {
  Tensor attn_norm, attn_q, attn_k, attn_v, attn_gate, attn_o, ffn_norm;
  // Dense lead layers.
  Tensor ffn_gate, ffn_up, ffn_down;
  // Mixture-of-experts layers.
  Tensor gate_inp, probs_b;
  Tensor gate_exps, up_exps, down_exps;
  Tensor gate_shexp, up_shexp, down_shexp;
};

struct Weights {
  Tensor token_embd, output_norm, output;
  std::vector<LayerWeights> layers;
};

void BindWeights(const core::GgufReader& reader, const Config& c,
                 Weights* weights) {
  const std::uint64_t e = c.n_embd;
  const std::uint64_t ff = c.n_ff;
  const std::uint64_t ff_exp = c.n_ff_exp;
  const std::uint64_t q_dim = c.n_head * c.head_dim;
  const std::uint64_t kv_dim = c.n_head_kv * c.head_dim;
  const std::uint64_t n_expert = c.n_expert;

  weights->token_embd =
      BindTensor(reader, "token_embd.weight", true, e, c.n_vocab);
  weights->output_norm =
      BindTensor(reader, "output_norm.weight", false, e);
  weights->output = BindTensor(reader, "output.weight", true, e, c.n_vocab);
  weights->layers.resize(c.n_layers);
  for (std::uint32_t l = 0; l < c.n_layers; ++l) {
    auto& layer = weights->layers[l];
    const std::string b = "blk." + std::to_string(l) + ".";
    layer.attn_norm =
        BindTensor(reader, b + "attn_norm.weight", false, e);
    layer.attn_q = BindTensor(reader, b + "attn_q.weight", true, e, q_dim);
    layer.attn_k = BindTensor(reader, b + "attn_k.weight", true, e, kv_dim);
    layer.attn_v = BindTensor(reader, b + "attn_v.weight", true, e, kv_dim);
    layer.attn_gate =
        BindTensor(reader, b + "attn_gate.weight", true, e, q_dim);
    layer.attn_o =
        BindTensor(reader, b + "attn_output.weight", true, q_dim, e);
    layer.ffn_norm = BindTensor(reader, b + "ffn_norm.weight", false, e);
    if (l < c.n_dense_lead) {
      layer.ffn_gate =
          BindTensor(reader, b + "ffn_gate.weight", true, e, ff);
      layer.ffn_up = BindTensor(reader, b + "ffn_up.weight", true, e, ff);
      layer.ffn_down =
          BindTensor(reader, b + "ffn_down.weight", true, ff, e);
    } else {
      layer.gate_inp =
          BindTensor(reader, b + "ffn_gate_inp.weight", false, e, n_expert);
      layer.probs_b =
          BindTensor(reader, b + "exp_probs_b.bias", false, n_expert);
      layer.gate_exps = BindTensor(reader, b + "ffn_gate_exps.weight", true,
                                   e, ff_exp, n_expert);
      layer.up_exps = BindTensor(reader, b + "ffn_up_exps.weight", true, e,
                                 ff_exp, n_expert);
      layer.down_exps = BindTensor(reader, b + "ffn_down_exps.weight", true,
                                   ff_exp, e, n_expert);
      layer.gate_shexp =
          BindTensor(reader, b + "ffn_gate_shexp.weight", true, e, ff_exp);
      layer.up_shexp =
          BindTensor(reader, b + "ffn_up_shexp.weight", true, e, ff_exp);
      layer.down_shexp =
          BindTensor(reader, b + "ffn_down_shexp.weight", true, ff_exp, e);
    }
  }
}

// ---------------------------------------------------------------------------
// Custom HIP kernels
// ---------------------------------------------------------------------------

__global__ void RouteKernel(const float* __restrict__ logits,
                            const float* __restrict__ bias,
                            std::int32_t* __restrict__ ids,
                            float* __restrict__ weights, std::uint32_t n_expert,
                            std::uint32_t top_k, bool normalize,
                            float scale) {
  __shared__ float probs[256];
  __shared__ float selection[256];
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t e = threadIdx.x; e < n_expert; e += blockDim.x) {
    const float logit = logits[t * n_expert + e];
    const float p = 1.0F / (1.0F + expf(-logit));
    probs[e] = p;
    selection[e] = p + bias[e];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::uint32_t chosen[32];
    float chosen_p[32];
    for (std::uint32_t slot = 0; slot < top_k; ++slot) {
      float best = -std::numeric_limits<float>::infinity();
      std::uint32_t best_e = 0;
      for (std::uint32_t e = 0; e < n_expert; ++e) {
        if (selection[e] > best) {
          best = selection[e];
          best_e = e;
        }
      }
      chosen[slot] = best_e;
      chosen_p[slot] = probs[best_e];
      selection[best_e] = -std::numeric_limits<float>::infinity();
    }
    float sum = 0.0F;
    for (std::uint32_t slot = 0; slot < top_k; ++slot) {
      sum += chosen_p[slot];
    }
    if (normalize) {
      const float denom = fmaxf(sum, 6.103515625e-5F);
      for (std::uint32_t slot = 0; slot < top_k; ++slot) {
        chosen_p[slot] /= denom;
      }
    }
    if (scale != 0.0F && scale != 1.0F) {
      for (std::uint32_t slot = 0; slot < top_k; ++slot) {
        chosen_p[slot] *= scale;
      }
    }
    for (std::uint32_t slot = 0; slot < top_k; ++slot) {
      ids[t * top_k + slot] = static_cast<std::int32_t>(chosen[slot]);
      weights[t * top_k + slot] = chosen_p[slot];
    }
  }
}

__global__ void GatherRowsKernel(const float* __restrict__ src,
                                 const std::int32_t* __restrict__ rows,
                                 float* __restrict__ dst, std::uint32_t dim) {
  const std::uint32_t r = blockIdx.x;
  const std::int32_t token = rows[r];
  const float* in = src + static_cast<std::size_t>(token) * dim;
  float* out = dst + static_cast<std::size_t>(r) * dim;
  for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    out[d] = in[d];
  }
}

__global__ void ScatterAddWeightedKernel(float* __restrict__ out,
                                         const float* __restrict__ in,
                                         const std::int32_t* __restrict__ rows,
                                         const float* __restrict__ weights,
                                         std::uint32_t dim) {
  const std::uint32_t r = blockIdx.x;
  const std::int32_t token = rows[r];
  const float w = weights[r];
  float* dst = out + static_cast<std::size_t>(token) * dim;
  const float* src = in + static_cast<std::size_t>(r) * dim;
  for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    dst[d] += w * src[d];
  }
}

__global__ void WeightedAccumulateKernel(float* __restrict__ out,
                                         const float* __restrict__ in,
                                         float weight, std::uint32_t dim) {
  for (std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x; d < dim;
       d += blockDim.x * gridDim.x) {
    out[d] += weight * in[d];
  }
}

__global__ void WriteKvBatchKernel(const float* __restrict__ k,
                                   const float* __restrict__ v,
                                   __half* __restrict__ k_cache,
                                   __half* __restrict__ v_cache,
                                   std::uint32_t layer, std::uint32_t start_pos,
                                   std::uint32_t max_context,
                                   std::uint32_t n_kv_heads,
                                   std::uint32_t head_dim) {
  const std::uint32_t kv_h = blockIdx.y;
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t d = threadIdx.x;
  if (d >= head_dim) {
    return;
  }
  const std::size_t src =
      (static_cast<std::size_t>(row) * n_kv_heads * head_dim +
       static_cast<std::size_t>(kv_h) * head_dim) +
      d;
  const std::size_t pos = static_cast<std::size_t>(start_pos) + row;
  const std::size_t kv_width =
      static_cast<std::size_t>(n_kv_heads) * head_dim;
  const std::size_t dst =
      ((static_cast<std::size_t>(layer) * max_context + pos) * kv_width) +
      static_cast<std::size_t>(kv_h) * head_dim + d;
  k_cache[dst] = __float2half_rn(k[src]);
  v_cache[dst] = __float2half_rn(v[src]);
}

// One warp per (query row, head). Online softmax over the f16 KV cache; the
// head's 128 dimensions are strided across the 32 lanes (4 per lane).
__global__ void Minicpm5AttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out, std::uint32_t layer, std::uint32_t start_pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t head = blockIdx.x * 4U + warp;
  if (head >= num_heads) {
    return;
  }
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t pos = start_pos + row;
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::uint32_t kv_h = head / group;

  const std::size_t q_offset =
      (static_cast<std::size_t>(row) * num_heads + head) * head_dim;
  const float* qh = q + q_offset;
  const float* gh = gate + q_offset;

  float q_reg[4];
  float g_reg[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t d = lane + 32U * j;
    q_reg[j] = qh[d];
    g_reg[j] = gh[d];
  }

  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t layer_base =
      static_cast<std::size_t>(layer) * max_context * kv_width +
      static_cast<std::size_t>(kv_h) * head_dim;
  const __half* k_base = k_cache + layer_base;
  const __half* v_base = v_cache + layer_base;

  const float scale = rsqrtf(static_cast<float>(head_dim));
  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float running_max = -std::numeric_limits<float>::infinity();
  float running_sum = 0.0F;

  const std::uint32_t visible = pos + 1U;
  for (std::uint32_t p = 0; p < visible; ++p) {
    const __half* kp = k_base + static_cast<std::size_t>(p) * kv_width;
    float dot = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dot += q_reg[j] * __half2float(kp[lane + 32U * j]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor(dot, offset);
    }
    const float score = dot * scale;
    float alpha = 1.0F;
    float p_weight = 1.0F;
    if (lane == 0) {
      const float new_max = fmaxf(running_max, score);
      alpha = expf(running_max - new_max);
      p_weight = expf(score - new_max);
      running_sum = running_sum * alpha + p_weight;
      running_max = new_max;
    }
    alpha = __shfl(alpha, 0);
    p_weight = __shfl(p_weight, 0);
    const __half* vp = v_base + static_cast<std::size_t>(p) * kv_width;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[j] = acc[j] * alpha +
               p_weight * __half2float(vp[lane + 32U * j]);
    }
  }

  float inv_sum = 0.0F;
  if (lane == 0) {
    inv_sum = 1.0F / running_sum;
  }
  inv_sum = __shfl(inv_sum, 0);
  float* oh = out + q_offset;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float gate_value = 1.0F / (1.0F + expf(-g_reg[j]));
    oh[lane + 32U * j] = acc[j] * inv_sum * gate_value;
  }
}

// Prefill attention tile: one warp per (4 adjacent query rows, head). K and V
// are loaded once per key and reused across the four rows, and the online
// softmax state is uniform across the warp so no broadcasts are needed.
constexpr std::uint32_t kAttnRowTile = 4;
__global__ void Minicpm5AttentionTileKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out, std::uint32_t layer, std::uint32_t start_pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t batch) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t head = blockIdx.x * 4U + warp;
  if (head >= num_heads) {
    return;
  }
  const std::uint32_t row0 = blockIdx.y * kAttnRowTile;
  if (row0 >= batch) {
    return;
  }
  const std::uint32_t rows =
      (row0 + kAttnRowTile <= batch) ? kAttnRowTile : (batch - row0);
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::uint32_t kv_h = head / group;
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t layer_base =
      static_cast<std::size_t>(layer) * max_context * kv_width +
      static_cast<std::size_t>(kv_h) * head_dim;
  const __half* k_base = k_cache + layer_base;
  const __half* v_base = v_cache + layer_base;

  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  float q_reg[4][4];
  float acc[4][4];
  float running_max[4];
  float running_sum[4];
  std::uint32_t visible[4];
  std::uint32_t max_visible = 1;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const std::uint32_t row = row0 + static_cast<std::uint32_t>(r);
    const bool live = static_cast<std::uint32_t>(r) < rows;
    visible[r] = live ? (start_pos + row + 1U) : 1U;
    max_visible = (visible[r] > max_visible) ? visible[r] : max_visible;
    const std::size_t q_off =
        (static_cast<std::size_t>(live ? row : row0) * num_heads + head) *
        head_dim;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::uint32_t d = lane + 32U * static_cast<std::uint32_t>(j);
      q_reg[r][j] = live ? q[q_off + d] : 0.0F;
      acc[r][j] = 0.0F;
    }
    running_max[r] = kNegInf;
    running_sum[r] = 0.0F;
  }

  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (std::uint32_t p = 0; p < max_visible; ++p) {
    const __half* kp = k_base + static_cast<std::size_t>(p) * kv_width;
    const __half* vp = v_base + static_cast<std::size_t>(p) * kv_width;
    float k[4];
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::uint32_t d = lane + 32U * static_cast<std::uint32_t>(j);
      k[j] = __half2float(kp[d]);
      v[j] = __half2float(vp[d]);
    }
    float dot[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      dot[r] = q_reg[r][0] * k[0] + q_reg[r][1] * k[1] +
               q_reg[r][2] * k[2] + q_reg[r][3] * k[3];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        dot[r] += __shfl_xor(dot[r], offset);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float score = (p < visible[r]) ? dot[r] * scale : kNegInf;
      const float new_max = fmaxf(running_max[r], score);
      const float alpha = expf(running_max[r] - new_max);
      const float p_weight = expf(score - new_max);
      running_sum[r] = running_sum[r] * alpha + p_weight;
      running_max[r] = new_max;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[r][j] = acc[r][j] * alpha + p_weight * v[j];
      }
    }
  }

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (static_cast<std::uint32_t>(r) >= rows) {
      break;
    }
    const std::uint32_t row = row0 + static_cast<std::uint32_t>(r);
    const std::size_t q_off =
        (static_cast<std::size_t>(row) * num_heads + head) * head_dim;
    const float inv_sum = 1.0F / running_sum[r];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::uint32_t d = lane + 32U * static_cast<std::uint32_t>(j);
      const float gate_value = 1.0F / (1.0F + expf(-gate[q_off + d]));
      out[q_off + d] = acc[r][j] * inv_sum * gate_value;
    }
  }
}

// WMMA flash attention for MiniCPM5 (32 query heads, 2 KV heads, head_dim
// 128), adapted from the qwen WMMA attention kernel: 32 queries x 2 heads per
// block, 16-key tiles, online softmax, causal mask and output gating.
namespace wmma_attn {
using V16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using V8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
__device__ __forceinline__ V8f Wmma(V16h a, V16h b, V8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ V16h LoadFrag(const __half* p) {
  union {
    V16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kQueryHeads = 32;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kGqa = kQueryHeads / kKvHeads;
constexpr std::uint32_t kAttnWidth = kQueryHeads * kHeadDim;
constexpr std::uint32_t kKvWidth = kKvHeads * kHeadDim;
constexpr std::uint32_t kWmmaHeads = 2;
constexpr std::uint32_t kQueryRows = 32;
constexpr std::uint32_t kKeys = 16;
constexpr std::uint32_t kKSteps = kHeadDim / 16;
constexpr std::uint32_t kKStride = kHeadDim + 8;
constexpr std::uint32_t kVtStride = kKeys + 8;
constexpr std::uint32_t kRowBlocks = (kQueryRows / 16) * kWmmaHeads;
constexpr std::uint32_t kKeyBlocks = kKeys / 16;
constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
constexpr std::uint32_t kKStepsPerWave = kKSteps / (8 / kSTiles);
constexpr std::uint32_t kRows = kRowBlocks * 16;
constexpr std::uint32_t kSoftmaxLanes = 256 / kRows;
constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
static_assert(kSTiles == 4, "eight waves cover four S tiles in two halves");
static_assert(kKStepsPerWave * 8 / kSTiles == kKSteps, "k split");
static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");
static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
static_assert(kVRegs * 256 * 8 == kKeys * kHeadDim, "V stages evenly");
}  // namespace wmma_attn

__launch_bounds__(256, 2) __global__ void Minicpm5WmmaAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out_context, std::uint32_t start_pos,
    std::uint32_t batch_size) {
  using namespace wmma_attn;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  const std::uint32_t query_start = blockIdx.x * kQueryRows;
  const std::uint32_t head_pair = blockIdx.y;
  const std::uint32_t kv_head = head_pair / (kGqa / kWmmaHeads);
  const std::uint32_t pair_in_group = head_pair % (kGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      (kv_head * kGqa) + (pair_in_group * kWmmaHeads);
  const float attention_scale = rsqrtf(static_cast<float>(kHeadDim));
  const auto row_block_head = [&](std::uint32_t rb) {
    return first_query_head + (rb % kWmmaHeads);
  };
  const auto row_block_offset = [&](std::uint32_t rb) {
    return (rb / kWmmaHeads) * 16;
  };

  constexpr std::uint32_t kKvLdsHalves =
      kKeys * kKStride > kHeadDim * kVtStride ? kKeys * kKStride
                                              : kHeadDim * kVtStride;
  __shared__ __half kv_lds[kKvLdsHalves];
  __shared__ float s_lds[2][kSTiles][16][17];
  __shared__ __half p_lds[kRows][kKeys + 8];
  __shared__ float row_max[kRows];
  __shared__ float row_sum[kRows];
  __shared__ float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  V16h q_frag[kKStepsPerWave];
  {
    const std::uint32_t local_query =
        query_start + row_block_offset(s_rb) + sub;
    const bool live = local_query < batch_size;
    const float* q_row =
        q + (static_cast<std::size_t>(local_query) * kAttnWidth) +
        (static_cast<std::size_t>(row_block_head(s_rb)) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  V8f o_acc[kRowBlocks] = {};
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + batch_size;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  constexpr std::size_t kv_stride = kKvWidth;
  const std::size_t head_offset =
      static_cast<std::size_t>(kv_head) * kHeadDim;
  const auto* v_base = v_cache + head_offset + v_slice;
  const auto* k_base = k_cache + head_offset;

  const auto load_v = [&](std::uint32_t key_start, uint4* dst) {
    const std::uint32_t key_position = key_start + v_key;
    const auto* src =
        v_base + (static_cast<std::size_t>(key_position) * kv_stride);
    const bool live = key_position < context_end;
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  const auto load_k = [&](std::uint32_t key_start, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = key_start + (idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      dst[n] =
          (key_position < context_end)
              ? *reinterpret_cast<const uint4*>(
                    k_base +
                    (static_cast<std::size_t>(key_position) * kv_stride) + d8)
              : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  uint4 k_cur[kKRegs];
  uint4 v_cur[kVRegs];
  uint4 k_pre[kKRegs] = {};
  uint4 v_pre[kVRegs] = {};
  load_k(0, k_cur);
  load_v(0, v_cur);

  for (std::uint32_t key_start = 0; key_start < max_visible;
       key_start += kKeys) {
    __syncthreads();
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&kv_lds[(key_row * kKStride) + d8]) =
          k_cur[n];
    }
    __syncthreads();

    const std::uint32_t next_start = key_start + kKeys;
    if (next_start < max_visible) {
      load_k(next_start, k_pre);
      load_v(next_start, v_pre);
    }

    {
      V8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const V16h k_frag =
            LoadFrag(&kv_lds[(((s_kb * 16) + sub) * kKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
    __syncthreads();

    {
      const std::uint32_t rg = tid / kSoftmaxLanes;
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query =
          query_start + row_block_offset(rb) + row;
      const std::uint32_t absolute_query = start_pos + local_query;
      float part_max = -INFINITY;
      float vals[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = key_start + col;
        const bool valid = local_query < batch_size &&
                           key_position <= absolute_query &&
                           key_position < context_end;
        const std::uint32_t tile = ((col / 16) * kRowBlocks) + rb;
        vals[m] = valid ? (s_lds[0][tile][row][col % 16] +
                           s_lds[1][tile][row][col % 16])
                        : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, __shfl_xor(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p_lds[rg][(seg * kPerLane) + m] = static_cast<__half>(w);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += __shfl_xor(part_sum, off);
      }
      running_max = next_max;
      running_sum = (running_sum * prior_scale) + part_sum;
      if (seg == 0) {
        row_scale[rg] = prior_scale;
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      float scale[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        o_acc[rb][i] *= scale[i];
      }
    }

    // Stage V transposed.
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const auto* packed = reinterpret_cast<const __half*>(&v_cur[j]);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        kv_lds[((v_slice + (j * 8) + i) * kVtStride) + v_key] = packed[i];
      }
    }
    __syncthreads();

    // O += P V; each wave owns one 16-dim tile of the head.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      const std::uint32_t dim_tile = wave;
      V16h v_frag[kKeyBlocks];
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        v_frag[kb] = LoadFrag(&kv_lds[(dim_tile * 16 + sub) * kVtStride +
                                      kb * 16]);
      }
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        const V16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
        V8f next = Wmma(p_frag, v_frag[kb], o_acc[rb]);
        const auto first_key = key_start + kb * 16;
        if (first_key + 15 > start_pos + query_start) {
          V8f tail = o_acc[rb];
          const int relative_key =
              static_cast<int>(first_key) -
              static_cast<int>(start_pos + query_start + row_block_offset(rb));
#pragma unroll
          for (std::uint32_t key = 0; key < 16; ++key) {
            const float value = static_cast<float>(v_frag[kb][key]);
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
              if (static_cast<int>(half_id) <
                      relative_key + 15 - static_cast<int>(2 * i) &&
                  static_cast<int>(half_id) >=
                      relative_key + static_cast<int>(key) -
                          static_cast<int>(2 * i)) {
                tail[i] = fmaf(
                    __half2float(
                        p_lds[rb * 16 + 2 * i + half_id][kb * 16 + key]),
                    value, tail[i]);
              }
            }
          }
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            if (static_cast<int>(half_id) <
                relative_key + 15 - static_cast<int>(2 * i)) {
              next[i] = tail[i];
            }
          }
        }
        o_acc[rb] = next;
#if __clang_major__ >= 24
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
    }

#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      k_cur[n] = k_pre[n];
    }
#pragma unroll
    for (std::uint32_t n = 0; n < kVRegs; ++n) {
      v_cur[n] = v_pre[n];
    }
  }
  if (tid % kSoftmaxLanes == 0) {
    row_max[tid / kSoftmaxLanes] = running_max;
    row_sum[tid / kSoftmaxLanes] = running_sum;
  }
  __syncthreads();

#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
    const std::uint32_t query_head = row_block_head(rb);
    const std::uint32_t row_offset = row_block_offset(rb);
    const std::uint32_t dim_tile = wave;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t row = (2 * i) + half_id;
      const std::uint32_t local_query = query_start + row_offset + row;
      if (local_query >= batch_size) {
        continue;
      }
      const float denominator = row_sum[(rb * 16) + row];
      const std::size_t offset =
          (static_cast<std::size_t>(local_query) * kAttnWidth) +
          (static_cast<std::size_t>(query_head) * kHeadDim) +
          (dim_tile * 16) + sub;
      float value = (denominator > 0.0F) ? (o_acc[rb][i] / denominator) : 0.0F;
      value *= 1.0F / (1.0F + __expf(-gate[offset]));
      out_context[offset] = value;
    }
  }
}

// WMMA decode attention: pack the 16 query heads of one KV head into the
// 16-row WMMA tile. Each block covers 64-key chunks of a split key range and
// writes partial softmax accumulators; a small merge kernel combines splits
// and applies the output gate.
namespace decode_attn {
constexpr std::uint32_t kHeadDim = wmma_attn::kHeadDim;
constexpr std::uint32_t kQueryHeads = wmma_attn::kQueryHeads;
constexpr std::uint32_t kKvHeads = wmma_attn::kKvHeads;
constexpr std::uint32_t kGqa = wmma_attn::kGqa;
constexpr std::uint32_t kKvWidth = wmma_attn::kKvWidth;
constexpr std::uint32_t kKeys = 64;
constexpr std::uint32_t kKeyBlocks = kKeys / 16;
constexpr std::uint32_t kKStepsPerWave = wmma_attn::kKSteps /
                                         (8 / kKeyBlocks);
constexpr std::uint32_t kKStride = kHeadDim + 8;
constexpr std::uint32_t kVtStride = kKeys + 8;
constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
constexpr std::uint32_t kRows = 16;
constexpr std::uint32_t kSoftmaxLanes = 256 / kRows;
constexpr std::uint32_t kMaxSplits = 32;
static_assert(kKeyBlocks == 4 && kKStepsPerWave * 2 == wmma_attn::kKSteps,
              "K split");
static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
static_assert(kVRegs * 256 * 8 == kKeys * kHeadDim, "V stages evenly");
static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");
}  // namespace decode_attn

__launch_bounds__(256, 1) __global__ void Minicpm5WmmaDecodeAttentionKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, float* __restrict__ partial_out,
    float* __restrict__ partial_m, float* __restrict__ partial_l,
    const float* __restrict__ gate, float* __restrict__ out,
    std::uint32_t pos, std::uint32_t num_chunks, std::uint32_t num_splits) {
  using wmma_attn::LoadFrag;
  using wmma_attn::V16h;
  using wmma_attn::V8f;
  using wmma_attn::Wmma;
  using namespace decode_attn;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t split_idx = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t s_tile = wave % kKeyBlocks;
  const std::uint32_t s_kh = wave / kKeyBlocks;
  const std::uint32_t first_head = kv_head * kGqa;

  const __half* k_base = k_cache + kv_head * kHeadDim;
  const __half* v_base = v_cache + kv_head * kHeadDim;

  V16h q_frag[kKStepsPerWave];
  {
    const float attention_scale = rsqrtf(static_cast<float>(kHeadDim));
    const float* q_row =
        q + (static_cast<std::size_t>(first_head) + sub) * kHeadDim;
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = qp[v];
        q_frag[ks][(v * 4) + 0] =
            static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] =
            static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] =
            static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] =
            static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  constexpr std::uint32_t kKvLdsHalves =
      kKeys * kKStride > kHeadDim * kVtStride ? kKeys * kKStride
                                              : kHeadDim * kVtStride;
  __shared__ __half kv_lds[kKvLdsHalves];
  __shared__ float s_lds[2][kKeyBlocks][16][17];
  __shared__ __half p_lds[kRows][kKeys + 8];
  __shared__ float row_scale[kRows];
  __shared__ float row_sum_final[kRows];

  V8f o_acc = {};
  float running_max = -INFINITY;
  float running_sum = 0.0F;
  const std::uint32_t v_key = tid % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const std::uint32_t rg = tid / kSoftmaxLanes;
  const std::uint32_t seg = tid % kSoftmaxLanes;
  constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;

  for (std::uint32_t chunk = split_idx; chunk < num_chunks;
       chunk += num_splits) {
    const std::uint32_t key_start = chunk * kKeys;
    __syncthreads();
    uint4 k_reg[kKRegs];
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const std::uint32_t key_pos = key_start + key_row;
      k_reg[n] =
          (key_pos <= pos)
              ? *reinterpret_cast<const uint4*>(
                    k_base + (static_cast<std::size_t>(key_pos) * kKvWidth) +
                    d8)
              : make_uint4(0u, 0u, 0u, 0u);
    }
    uint4 v_reg[kVRegs];
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const std::uint32_t key_pos = key_start + v_key;
      v_reg[j] =
          (key_pos <= pos)
              ? *reinterpret_cast<const uint4*>(
                    v_base + (static_cast<std::size_t>(key_pos) * kKvWidth) +
                    v_slice + (j * 8))
              : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&kv_lds[(key_row * kKStride) + d8]) =
          k_reg[n];
    }
    __syncthreads();

    {
      V8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const V16h k_frag =
            LoadFrag(&kv_lds[(((s_tile * 16) + sub) * kKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
    __syncthreads();

    {
      float part_max = -INFINITY;
      float vals[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_pos = key_start + col;
        const bool valid = key_pos <= pos;
        const std::uint32_t tile = col / 16;
        vals[m] = valid ? (s_lds[0][tile][rg][col % 16] +
                           s_lds[1][tile][rg][col % 16])
                        : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, __shfl_xor(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p_lds[rg][(seg * kPerLane) + m] = static_cast<__half>(w);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += __shfl_xor(part_sum, off);
      }
      running_max = next_max;
      running_sum = (running_sum * prior_scale) + part_sum;
      if (seg == 0) {
        row_scale[rg] = prior_scale;
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      o_acc[i] *= row_scale[(2 * i) + half_id];
    }
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const auto* packed = reinterpret_cast<const __half*>(&v_reg[j]);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        kv_lds[((v_slice + (j * 8) + i) * kVtStride) + v_key] = packed[i];
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
      const V16h v_frag =
          LoadFrag(&kv_lds[(wave * 16 + sub) * kVtStride + (kb * 16)]);
      const V16h p_frag = LoadFrag(&p_lds[sub][kb * 16]);
      o_acc = Wmma(p_frag, v_frag, o_acc);
    }
  }

  if (num_splits == 1) {
    if (seg == 0) {
      row_sum_final[rg] = running_sum;
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t head_row = (2 * i) + half_id;
      const std::uint32_t head = kv_head * kGqa + head_row;
      const std::uint32_t dim = (wave * 16) + sub;
      const std::size_t off =
          static_cast<std::size_t>(head) * kHeadDim + dim;
      out[off] = (o_acc[i] / row_sum_final[head_row]) /
                 (1.0F + __expf(-gate[off]));
    }
    return;
  }
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    const std::uint32_t head_row = (2 * i) + half_id;
    const std::uint32_t head = kv_head * kGqa + head_row;
    const std::uint32_t dim = (wave * 16) + sub;
    partial_out[((static_cast<std::size_t>(split_idx) * kQueryHeads + head) *
                 kHeadDim) +
                dim] = o_acc[i];
  }
  if (seg == 0) {
    const std::uint32_t head = kv_head * kGqa + rg;
    partial_m[static_cast<std::size_t>(split_idx) * kQueryHeads + head] =
        running_max;
    partial_l[static_cast<std::size_t>(split_idx) * kQueryHeads + head] =
        running_sum;
  }
}

__launch_bounds__(128, 4) __global__ void Minicpm5WmmaDecodeMergeKernel(
    const float* __restrict__ partial_out, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const float* __restrict__ gate,
    float* __restrict__ out, std::uint32_t num_splits) {
  using namespace decode_attn;
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t d = threadIdx.x;
  float max_m = -INFINITY;
  for (std::uint32_t s = 0; s < num_splits; ++s) {
    const std::size_t idx =
        static_cast<std::size_t>(s) * kQueryHeads + head;
    if (partial_l[idx] > 0.0F) {
      max_m = fmaxf(max_m, partial_m[idx]);
    }
  }
  float total_l = 0.0F;
  float total_acc = 0.0F;
  for (std::uint32_t s = 0; s < num_splits; ++s) {
    const std::size_t idx =
        static_cast<std::size_t>(s) * kQueryHeads + head;
    const float l = partial_l[idx];
    if (l > 0.0F) {
      const float sc = __expf(partial_m[idx] - max_m);
      total_l += l * sc;
      total_acc +=
          partial_out[idx * kHeadDim + d] * sc;
    }
  }
  const std::size_t off = static_cast<std::size_t>(head) * kHeadDim + d;
  out[off] = (total_acc / total_l) / (1.0F + __expf(-gate[off]));
}

// Fused decode Q/K/V/gate GEMV: one launch over all 2*q_dim + 2*kv_dim rows,
// one warp per row, matching the tuned single-matrix GEMV kernel.
__launch_bounds__(128, 4) __global__ void Minicpm5DecodeQkvGateGemvKernel(
    const float* __restrict__ x, const void* __restrict__ q_w,
    const void* __restrict__ k_w, const void* __restrict__ v_w,
    const void* __restrict__ g_w, core::GgmlType q_t, core::GgmlType k_t,
    core::GgmlType v_t, core::GgmlType g_t, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out,
    float* __restrict__ g_out, std::uint32_t q_dim, std::uint32_t kv_dim,
    std::uint32_t hidden) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t idx = blockIdx.x * 4U + warp;
  const std::uint32_t total = (2U * q_dim) + (2U * kv_dim);
  if (idx >= total) {
    return;
  }
  const void* w = q_w;
  core::GgmlType type = q_t;
  float* out = q_out;
  std::uint32_t row = idx;
  if (idx < q_dim) {
    w = q_w;
    type = q_t;
    out = q_out;
    row = idx;
  } else if (idx < q_dim + kv_dim) {
    w = k_w;
    type = k_t;
    out = k_out;
    row = idx - q_dim;
  } else if (idx < q_dim + (2U * kv_dim)) {
    w = v_w;
    type = v_t;
    out = v_out;
    row = idx - q_dim - kv_dim;
  } else {
    w = g_w;
    type = g_t;
    out = g_out;
    row = idx - q_dim - (2U * kv_dim);
  }
  const float value = ::gufo::hip::QuantWarpBlockDot<float>(
      type, w, row, x, hidden, lane, 0, 1);
  if (lane == 0) {
    out[row] = value;
  }
}

// Decode attention: one block per head, eight warps splitting the key range in
// groups of four keys with a single tile rescale; per-warp online-softmax
// partials are merged in shared memory.
__global__ void Minicpm5DecodeAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out, std::uint32_t layer, std::uint32_t pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim) {
  constexpr int kWarps = 8;
  constexpr int kU = 4;
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  if (head >= num_heads) {
    return;
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::uint32_t kv_h = head / group;
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t layer_base =
      static_cast<std::size_t>(layer) * max_context * kv_width +
      static_cast<std::size_t>(kv_h) * head_dim;
  const __half* k_base = k_cache + layer_base;
  const __half* v_base = v_cache + layer_base;
  const std::size_t q_offset = static_cast<std::size_t>(head) * head_dim;

  float q_reg[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q_reg[j] = q[q_offset + lane + 32U * j];
  }
  const float scale = rsqrtf(static_cast<float>(head_dim));
  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float running_max = -std::numeric_limits<float>::infinity();
  float running_sum = 0.0F;
  for (std::uint32_t base = warp * kU; base <= pos;
       base += static_cast<std::uint32_t>(kWarps * kU)) {
    float k[kU][4];
    float v[kU][4];
    bool valid[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const std::uint32_t p = base + static_cast<std::uint32_t>(u);
      valid[u] = p <= pos;
      if (valid[u]) {
        const __half* kp = k_base + static_cast<std::size_t>(p) * kv_width;
        const __half* vp = v_base + static_cast<std::size_t>(p) * kv_width;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          k[u][j] = __half2float(kp[lane + 32U * j]);
          v[u][j] = __half2float(vp[lane + 32U * j]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          k[u][j] = 0.0F;
          v[u][j] = 0.0F;
        }
      }
    }
    float dot[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      dot[u] = q_reg[0] * k[u][0] + q_reg[1] * k[u][1] +
               q_reg[2] * k[u][2] + q_reg[3] * k[u][3];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        dot[u] += __shfl_xor(dot[u], offset);
      }
    }
    float tile_max = running_max;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const float score =
          valid[u] ? dot[u] * scale
                   : -std::numeric_limits<float>::infinity();
      tile_max = fmaxf(tile_max, score);
    }
    const float scale_old = expf(running_max - tile_max);
    float w[kU];
    float add_sum = 0.0F;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const float score =
          valid[u] ? dot[u] * scale
                   : -std::numeric_limits<float>::infinity();
      w[u] = valid[u] ? expf(score - tile_max) : 0.0F;
      add_sum += w[u];
    }
    running_sum = running_sum * scale_old + add_sum;
    running_max = tile_max;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[j] = acc[j] * scale_old + w[0] * v[0][j] + w[1] * v[1][j] +
               w[2] * v[2][j] + w[3] * v[3][j];
    }
  }
  __shared__ float s_acc[kWarps][128];
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    s_acc[warp][lane + 32U * j] = acc[j];
  }
  if (lane == 0) {
    s_m[warp] = running_max;
    s_l[warp] = running_sum;
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    const std::uint32_t d = threadIdx.x;
    float max_m = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_l[w] > 0.0F) {
        max_m = fmaxf(max_m, s_m[w]);
      }
    }
    float total_l = 0.0F;
    float total_acc = 0.0F;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_l[w] > 0.0F) {
        const float sc = expf(s_m[w] - max_m);
        total_l += s_l[w] * sc;
        total_acc += s_acc[w][d] * sc;
      }
    }
    const float gate_d = gate[q_offset + d];
    out[q_offset + d] = (total_acc / total_l) / (1.0F + expf(-gate_d));
  }
}


__global__ void GatherQ8RowsKernel(const void* src_q8,
                                      const std::int32_t* rows,
                                      void* dst_q8, std::uint32_t src_batch,
                                      std::uint32_t cnt, std::uint32_t k) {
  constexpr std::size_t kTileTokens = 16;
  constexpr std::size_t kTileBytes = 576;
  constexpr std::size_t kScaleOffset = 512;
  const std::uint32_t num_blocks = k / 32;
  const std::uint32_t r = blockIdx.x;
  if (r >= cnt) {
    return;
  }
  const std::uint32_t tok = static_cast<std::uint32_t>(rows[r]);
  const std::size_t src_tiles = (src_batch + kTileTokens - 1) / kTileTokens;
  const std::size_t dst_tiles = (cnt + kTileTokens - 1) / kTileTokens;
  const std::size_t src_tt = tok / kTileTokens;
  const std::size_t src_tl = tok % kTileTokens;
  const std::size_t dst_tt = r / kTileTokens;
  const std::size_t dst_tl = r % kTileTokens;
  const auto* src_bytes = static_cast<const std::uint8_t*>(src_q8);
  auto* dst_bytes = static_cast<uint8_t*>(dst_q8);
  const float* src_sums = reinterpret_cast<const float*>(
      src_bytes + src_tiles * num_blocks * kTileBytes);
  float* dst_sums = reinterpret_cast<float*>(
      dst_bytes + dst_tiles * num_blocks * kTileBytes);
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t warps = blockDim.x >> 5U;
  for (std::uint32_t kb = warp; kb < num_blocks; kb += warps) {
    const std::uint8_t* st =
        src_bytes + (src_tt * num_blocks + kb) * kTileBytes;
    std::uint8_t* dt = dst_bytes + (dst_tt * num_blocks + kb) * kTileBytes;
    if (lane < 16) {
      dt[dst_tl * 16 + lane] = st[src_tl * 16 + lane];
      dt[256 + dst_tl * 16 + lane] = st[256 + src_tl * 16 + lane];
    }
    if (lane == 0) {
      *reinterpret_cast<float*>(dt + kScaleOffset + dst_tl * 4) =
          *reinterpret_cast<const float*>(st + kScaleOffset + src_tl * 4);
      dst_sums[((dst_tt * num_blocks + kb) * kTileTokens) + dst_tl] =
          src_sums[((src_tt * num_blocks + kb) * kTileTokens) + src_tl];
    }
  }
}

// Decode MoE stage 1: gate/up projections and SwiGLU per expert slot.
// One warp per (slot, row), mirroring the tuned Q8KBlockGEMVKernel layout.
__launch_bounds__(128, 4) __global__ void MoeDecodeGateUpKernel(
    const float* __restrict__ normed, const std::int32_t* __restrict__ route_ids,
    const char* __restrict__ gate_exps, const char* __restrict__ up_exps,
    const char* __restrict__ gate_shexp, const char* __restrict__ up_shexp,
    core::GgmlType gate_type, core::GgmlType up_type,
    core::GgmlType gate_shexp_type, core::GgmlType up_shexp_type,
    std::size_t gate_stride, std::size_t up_stride,
    std::uint32_t n_expert_used, std::uint32_t hidden, std::uint32_t inter,
    float* __restrict__ act_out) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t idx = blockIdx.x * 4U + warp;
  const std::uint32_t rows_total = (n_expert_used + 1U) * inter;
  if (idx >= rows_total) {
    return;
  }
  const std::uint32_t slot = idx / inter;
  const std::uint32_t r = idx % inter;
  const char* gate_w = gate_shexp;
  const char* up_w = up_shexp;
  core::GgmlType gate_t = gate_shexp_type;
  core::GgmlType up_t = up_shexp_type;
  if (slot < n_expert_used) {
    const std::uint32_t e = static_cast<std::uint32_t>(route_ids[slot]);
    gate_w = gate_exps + static_cast<std::size_t>(e) * gate_stride;
    up_w = up_exps + static_cast<std::size_t>(e) * up_stride;
    gate_t = gate_type;
    up_t = up_type;
  }
  const float g = ::gufo::hip::QuantWarpBlockDot<float>(
      gate_t, gate_w, r, normed, hidden, lane, 0, 1);
  const float u = ::gufo::hip::QuantWarpBlockDot<float>(
      up_t, up_w, r, normed, hidden, lane, 0, 1);
  if (lane == 0) {
    act_out[static_cast<std::size_t>(slot) * inter + r] =
        (g / (1.0F + expf(-g))) * u;
  }
}

// Decode MoE stage 2: down projection into disjoint expert slots.
// One warp per (slot, output row).
__launch_bounds__(128, 4) __global__ void MoeDecodeDownKernel(
    const std::int32_t* __restrict__ route_ids,
    const char* __restrict__ down_exps, const char* __restrict__ down_shexp,
    core::GgmlType down_type, core::GgmlType down_shexp_type,
    std::size_t down_stride, std::uint32_t n_expert_used,
    std::uint32_t hidden, std::uint32_t inter,
    const float* __restrict__ act_in, float* __restrict__ expert_out) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t idx = blockIdx.x * 4U + warp;
  const std::uint32_t rows_total = (n_expert_used + 1U) * hidden;
  if (idx >= rows_total) {
    return;
  }
  const std::uint32_t slot = idx / hidden;
  const std::uint32_t r = idx % hidden;
  const char* down_w = down_shexp;
  core::GgmlType down_t = down_shexp_type;
  if (slot < n_expert_used) {
    const std::uint32_t e = static_cast<std::uint32_t>(route_ids[slot]);
    down_w = down_exps + static_cast<std::size_t>(e) * down_stride;
    down_t = down_type;
  }
  const float* act = act_in + static_cast<std::size_t>(slot) * inter;
  const float v = ::gufo::hip::QuantWarpBlockDot<float>(
      down_t, down_w, r, act, inter, lane, 0, 1);
  if (lane == 0) {
    expert_out[idx] = v;
  }
}

__global__ void MoeDecodeReduceResidualKernel(
    const float* __restrict__ expert_out,
    const float* __restrict__ route_weights,
    const float* __restrict__ residual, float* __restrict__ out,
    std::uint32_t hidden, std::uint32_t top_k) {
  const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= hidden) {
    return;
  }
  float sum = expert_out[static_cast<std::size_t>(top_k) * hidden + row];
  for (std::uint32_t slot = 0; slot < top_k; ++slot) {
    sum += route_weights[slot] *
           expert_out[static_cast<std::size_t>(slot) * hidden + row];
  }
  out[row] = residual[row] + sum;
}

// Prefill MoE reduction: combine the routed expert outputs (stored at their
// packed assignment slots) with the shared expert output.
__global__ void MoeReduceKernel(const float* __restrict__ route_down,
                                const float* __restrict__ shared_out,
                                const std::int32_t* __restrict__ token_slots,
                                const float* __restrict__ slot_weights,
                                float* __restrict__ out, std::uint32_t dim,
                                std::uint32_t top_k) {
  const std::uint32_t t = blockIdx.x;
  const float* shared = shared_out + static_cast<std::size_t>(t) * dim;
  float* dst = out + static_cast<std::size_t>(t) * dim;
  const std::int32_t* slots =
      token_slots + static_cast<std::size_t>(t) * top_k;
  for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float acc = shared[d];
    for (std::uint32_t k = 0; k < top_k; ++k) {
      const std::uint32_t slot = static_cast<std::uint32_t>(slots[k]);
      acc += slot_weights[slot] *
             route_down[static_cast<std::size_t>(slot) * dim + d];
    }
    dst[d] = acc;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

struct Session::Impl {
  void* k_cache{nullptr};
  void* v_cache{nullptr};
  std::uint32_t position{0};
  bool has_logits{false};
  std::vector<float> logits;
  ~Impl() {
    if (k_cache != nullptr) {
      (void)hipFree(k_cache);
    }
    if (v_cache != nullptr) {
      (void)hipFree(v_cache);
    }
  }
};

Session::Session(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Session::~Session() = default;

std::uint32_t Session::position() const noexcept { return impl_->position; }
void Session::SetPosition(std::uint32_t position) noexcept {
  impl_->position = position;
}
bool Session::has_logits() const noexcept { return impl_->has_logits; }
void Session::ClearLogits() noexcept { impl_->has_logits = false; }
const std::vector<float>& Session::logits() const noexcept {
  return impl_->logits;
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

struct Engine::Impl {
  Config cfg;
  std::uint32_t max_context{0};
  std::uint32_t max_batch{kMaxBatch};
  Weights weights;
  std::vector<void*> allocations;
  hipStream_t stream{nullptr};
  bool stream_created{false};
  static constexpr std::uint32_t kExpertStreams = 16;
  hipStream_t expert_streams[kExpertStreams]{};
  std::uint32_t expert_streams_created{0};
  hipEvent_t expert_ready{nullptr};
  hipEvent_t expert_done[kExpertStreams]{};
  std::uint32_t expert_events_created{0};
  bool expert_ready_created{false};
  std::size_t weights_bytes{0};
  std::size_t scratch_bytes{0};
  bool debug_sync{false};
  bool force_custom_attn{false};
  bool compare_attn{false};
  bool profile_enabled{false};
  bool f32_attn{false};
  static constexpr int kProfileSlots = 10;
  double profile_ns[kProfileSlots]{};
  double decode_ns[8]{};
  std::uint32_t layers_to_run{Config::kLayers};

  void CheckStage(const char* stage, hipStream_t s) {
    if (!debug_sync) {
      return;
    }
    std::fprintf(stderr, "[mc5] stage=%s\n", stage);
    std::fflush(stderr);
    const hipError_t error = hipStreamSynchronize(s);
    if (error != hipSuccess) {
      // Debug builds exit at once: the serving layer's device-lost shutdown
      // can wedge the driver on a failed kernel and take the desktop with it.
      std::fprintf(stderr, "[mc5] ERROR stage=%s: %s\n", stage,
                   hipGetErrorString(error));
      std::fflush(stderr);
      std::_Exit(7);
    }
  }

  float* hidden_a{nullptr};
  float* hidden_b{nullptr};
  float* normed{nullptr};
  float* q_buf{nullptr};
  float* k_buf{nullptr};
  float* v_buf{nullptr};
  float* gate_buf{nullptr};
  float* attn_ctx{nullptr};
  float* o_proj{nullptr};
  float* ffn_gate_buf{nullptr};
  float* ffn_up_buf{nullptr};
  float* ffn_out{nullptr};
  float* dec_moe_down{nullptr};
  float* shared_out{nullptr};
  float* expert_gate{nullptr};
  float* expert_up{nullptr};
  float* expert_down{nullptr};
  float* gather_in{nullptr};
  float* dec_gate{nullptr};
  float* dec_up{nullptr};
  float* dec_moe_act{nullptr};
  float* dec_attn_out{nullptr};
  float* dec_attn_m{nullptr};
  float* dec_attn_l{nullptr};
  float* router_logits{nullptr};
  std::int32_t* d_route_ids{nullptr};
  float* d_route_weights{nullptr};
  std::int32_t* d_assign_tokens{nullptr};
  float* d_assign_weights{nullptr};
  std::uint32_t* d_token_ids{nullptr};
  float* d_logits{nullptr};
  void* act_q8{nullptr};
  void* act_q8_b{nullptr};
  void* gather_q8{nullptr};
  void* gather_q8_s[kExpertStreams]{};
  void* act_q8_b_s[kExpertStreams]{};
  float* expert_gate_s[kExpertStreams]{};
  float* expert_up_s[kExpertStreams]{};
  float* route_down{nullptr};
  std::int32_t* d_token_slots{nullptr};
  std::size_t act_q8_bytes{0};
  std::size_t gather_q8_bytes{0};
  std::size_t expert_act_q8_bytes{0};
  std::vector<std::int32_t> h_route_ids;
  std::vector<float> h_route_weights;
  std::vector<std::int32_t> h_assign_tokens;
  std::vector<float> h_assign_weights;
  std::vector<std::int32_t> h_token_slots;
  std::vector<std::uint32_t> h_token_ids;

  ~Impl() {
    for (std::uint32_t i = 0; i < expert_events_created; ++i) {
      (void)hipEventDestroy(expert_done[i]);
    }
    if (expert_ready_created) {
      (void)hipEventDestroy(expert_ready);
    }
    for (std::uint32_t i = 0; i < expert_streams_created; ++i) {
      (void)hipStreamDestroy(expert_streams[i]);
    }
    if (stream_created) {
      (void)hipStreamDestroy(stream);
    }
    for (void* ptr : allocations) {
      (void)hipFree(ptr);
    }
  }

  template <typename T>
  T* Alloc(std::size_t elements) {
    void* ptr = nullptr;
    CheckHip(hipMalloc(&ptr, elements * sizeof(T)), "hipMalloc");
    allocations.push_back(ptr);
    return static_cast<T*>(ptr);
  }

  void AllocateWeights() {
    std::vector<Tensor*> tensors;
    const auto push = [&](Tensor& t) { tensors.push_back(&t); };
    push(weights.token_embd);
    push(weights.output_norm);
    push(weights.output);
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
      auto& layer = weights.layers[l];
      push(layer.attn_norm);
      push(layer.attn_q);
      push(layer.attn_k);
      push(layer.attn_v);
      push(layer.attn_gate);
      push(layer.attn_o);
      push(layer.ffn_norm);
      if (l < cfg.n_dense_lead) {
        push(layer.ffn_gate);
        push(layer.ffn_up);
        push(layer.ffn_down);
      } else {
        push(layer.gate_inp);
        push(layer.probs_b);
        push(layer.gate_exps);
        push(layer.up_exps);
        push(layer.down_exps);
        push(layer.gate_shexp);
        push(layer.up_shexp);
        push(layer.down_shexp);
      }
    }
    std::vector<std::size_t> offsets(tensors.size(), 0);
    weights_bytes = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      weights_bytes = (weights_bytes + 255) / 256 * 256;
      offsets[i] = weights_bytes;
      weights_bytes += tensors[i]->bytes;
    }
    char* arena = nullptr;
    CheckHip(hipMalloc(reinterpret_cast<void**>(&arena), weights_bytes),
             "hipMalloc weights");
    allocations.push_back(arena);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      Tensor& t = *tensors[i];
      t.dev = arena + offsets[i];
      CheckHip(hipMemcpy(t.dev, t.host, t.bytes, hipMemcpyHostToDevice),
               "hipMemcpy weights");
    }
  }

  void AllocateScratch() {
    const std::size_t b = max_batch;
    const std::size_t e = cfg.n_embd;
    hidden_a = Alloc<float>(b * e);
    hidden_b = Alloc<float>(b * e);
    normed = Alloc<float>(b * e);
    q_buf = Alloc<float>(b * cfg.n_head * cfg.head_dim);
    k_buf = Alloc<float>(b * cfg.n_head_kv * cfg.head_dim);
    v_buf = Alloc<float>(b * cfg.n_head_kv * cfg.head_dim);
    gate_buf = Alloc<float>(b * cfg.n_head * cfg.head_dim);
    attn_ctx = Alloc<float>(b * cfg.n_head * cfg.head_dim);
    o_proj = Alloc<float>(b * e);
    ffn_gate_buf = Alloc<float>(b * cfg.n_ff);
    ffn_up_buf = Alloc<float>(b * cfg.n_ff);
    ffn_out = Alloc<float>(b * e);
    dec_moe_down = Alloc<float>((cfg.n_expert_used + 1) * e);
    shared_out = Alloc<float>(b * e);
    expert_gate = Alloc<float>(b * cfg.n_ff_exp);
    expert_up = Alloc<float>(b * cfg.n_ff_exp);
    expert_down = Alloc<float>(b * e);
    gather_in = Alloc<float>(b * e);
    dec_gate = Alloc<float>(cfg.n_ff);
    dec_up = Alloc<float>(cfg.n_ff);
    dec_moe_act = Alloc<float>((cfg.n_expert_used + 1) * cfg.n_ff_exp);
    dec_attn_out = Alloc<float>(decode_attn::kMaxSplits *
                                decode_attn::kQueryHeads *
                                decode_attn::kHeadDim);
    dec_attn_m = Alloc<float>(decode_attn::kMaxSplits *
                              decode_attn::kQueryHeads);
    dec_attn_l = Alloc<float>(decode_attn::kMaxSplits *
                              decode_attn::kQueryHeads);
    router_logits = Alloc<float>(b * cfg.n_expert);
    d_route_ids = Alloc<std::int32_t>(b * cfg.n_expert_used);
    d_route_weights = Alloc<float>(b * cfg.n_expert_used);
    d_assign_tokens = Alloc<std::int32_t>(b * cfg.n_expert_used);
    d_assign_weights = Alloc<float>(b * cfg.n_expert_used);
    d_token_ids = Alloc<std::uint32_t>(b);
    d_logits = Alloc<float>(cfg.n_vocab);
    act_q8_bytes = std::max(
        {hip::QuantizedActivationBytes(b, cfg.n_ff),
         hip::QuantizedActivationBytes(b, cfg.n_head * cfg.head_dim),
         hip::QuantizedActivationBytes(b, e),
         hip::QuantizedActivationBytes(b, cfg.n_ff_exp)});
    act_q8 = Alloc<std::uint8_t>(act_q8_bytes);
    act_q8_b = Alloc<std::uint8_t>(act_q8_bytes);
    gather_q8_bytes = hip::QuantizedActivationBytes(b, e);
    gather_q8 = Alloc<std::uint8_t>(gather_q8_bytes);
    expert_act_q8_bytes = hip::QuantizedActivationBytes(b, cfg.n_ff_exp);
    route_down =
        Alloc<float>(static_cast<std::size_t>(b) * cfg.n_expert_used * e);
    d_token_slots =
        Alloc<std::int32_t>(static_cast<std::size_t>(b) * cfg.n_expert_used);
    for (std::uint32_t i = 0; i < kExpertStreams; ++i) {
      gather_q8_s[i] = Alloc<std::uint8_t>(gather_q8_bytes);
      act_q8_b_s[i] = Alloc<std::uint8_t>(expert_act_q8_bytes);
      expert_gate_s[i] = Alloc<float>(b * cfg.n_ff_exp);
      expert_up_s[i] = Alloc<float>(b * cfg.n_ff_exp);
    }
    h_route_ids.resize(b * cfg.n_expert_used);
    h_route_weights.resize(b * cfg.n_expert_used);
    h_assign_tokens.resize(b * cfg.n_expert_used);
    h_assign_weights.resize(b * cfg.n_expert_used);
    h_token_slots.resize(b * cfg.n_expert_used);
    h_token_ids.resize(b);
    scratch_bytes =
        b * (sizeof(float) *
             (2 * e + e + 2 * cfg.n_head * cfg.head_dim +
              2 * cfg.n_head_kv * cfg.head_dim +
              2 * cfg.n_head * cfg.head_dim + 3 * e + 2 * cfg.n_ff + 2 * e +
              2 * cfg.n_ff_exp + e + 2 * cfg.n_ff + cfg.n_expert +
              2 * cfg.n_expert_used) +
             (sizeof(std::int32_t) * (2 * cfg.n_expert_used + 1) +
              sizeof(float) * 2 * cfg.n_expert_used + sizeof(std::uint32_t)) +
             cfg.n_vocab * sizeof(float) + act_q8_bytes) +
        act_q8_bytes + (cfg.n_expert_used + 1) * e * sizeof(float) +
        kExpertStreams * (gather_q8_bytes + expert_act_q8_bytes +
                          static_cast<std::size_t>(b) * 2 * cfg.n_ff_exp *
                              sizeof(float)) +
        static_cast<std::size_t>(b) * cfg.n_expert_used * e * sizeof(float) +
        static_cast<std::size_t>(b) * cfg.n_expert_used * sizeof(std::int32_t);
  }

  void PrefillChunk(Session& session, std::span<const std::uint32_t> tokens,
                    bool compute_logits);
  void DecodeToken(Session& session, std::uint32_t token);
};

void Engine::Impl::PrefillChunk(Session& session,
                                std::span<const std::uint32_t> tokens,
                                bool compute_logits) {
  const std::uint32_t b = static_cast<std::uint32_t>(tokens.size());
  const std::uint32_t start_pos = session.position();
  const Config& c = cfg;
  auto& s = *session.impl_;

  auto profile_last = std::chrono::steady_clock::now();
  auto profile_mark = [&](int slot) {
    if (!profile_enabled) {
      return;
    }
    CheckHip(hipStreamSynchronize(stream), "profile sync");
    const auto t = std::chrono::steady_clock::now();
    profile_ns[slot] +=
        std::chrono::duration<double, std::milli>(t - profile_last).count();
    profile_last = t;
  };

  for (std::uint32_t i = 0; i < b; ++i) {
    h_token_ids[i] = tokens[i];
  }
  CheckHip(hipMemcpyAsync(d_token_ids, h_token_ids.data(),
                          b * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                          stream),
           "copy token ids");

  hip::LaunchBatchedEmbeddingLookup(weights.token_embd.dev,
                                    weights.token_embd.type, d_token_ids,
                                    hidden_a, b, c.n_embd, stream);
  CheckStage("embed", stream);
  profile_mark(0);
  float* x = hidden_a;
  float* tmp = hidden_b;

  const std::size_t q_dim = c.n_head * c.head_dim;
  const std::size_t kv_dim = c.n_head_kv * c.head_dim;

  for (std::uint32_t l = 0; l < layers_to_run; ++l) {
    auto& layer = weights.layers[l];
    if (debug_sync) {
      std::fprintf(stderr,
                   "[mc5] layer=%u b=%u embd=%u eps=%g x=%p normed=%p w=%p "
                   "kv=%p actq8=%p\n",
                   l, b, c.n_embd, c.rms_eps, static_cast<void*>(x),
                   static_cast<void*>(normed), layer.attn_norm.dev,
                   s.k_cache, act_q8);
      std::fflush(stderr);
    }
    hip::LaunchBatchedRMSNorm(x, static_cast<const float*>(layer.attn_norm.dev),
                              normed, nullptr, b, c.n_embd, c.rms_eps, stream);
    CheckStage("attn_norm", stream);
    hip::LaunchQuantizeActivationQ8_1FromFp32(normed, act_q8, b, c.n_embd,
                                              stream);
    CheckStage("attn_quant", stream);
    hip::LaunchBatchedQuantGEMMPreQuantized(layer.attn_q.type, layer.attn_q.dev,
                                            act_q8, q_buf, b, q_dim, c.n_embd,
                                            stream);
    CheckStage("attn_q", stream);
    hip::LaunchBatchedQuantGEMMPreQuantized(layer.attn_k.type, layer.attn_k.dev,
                                            act_q8, k_buf, b, kv_dim, c.n_embd,
                                            stream);
    CheckStage("attn_k", stream);
    hip::LaunchBatchedQuantGEMMPreQuantized(layer.attn_v.type, layer.attn_v.dev,
                                            act_q8, v_buf, b, kv_dim, c.n_embd,
                                            stream);
    CheckStage("attn_v", stream);
    hip::LaunchBatchedQuantGEMMPreQuantized(layer.attn_gate.type,
                                            layer.attn_gate.dev, act_q8,
                                            gate_buf, b, q_dim, c.n_embd,
                                            stream);
    CheckStage("attn_gate", stream);
    hip::LaunchBatchedRoPE(q_buf, k_buf, b, c.n_head, c.n_head_kv, c.head_dim,
                           c.rotary_dim, start_pos, c.rope_theta, stream,
                           nullptr);
    CheckStage("attn_rope", stream);
    if (compare_attn) {
      hip::LaunchBatchedAttention(
          q_buf, k_buf, v_buf, gate_buf, nullptr, nullptr, s.k_cache,
          s.v_cache, ffn_gate_buf, l, start_pos, b, max_context, c.n_head,
          c.n_head_kv, c.head_dim, stream, /*skip_kv_write=*/false, nullptr);
      WriteKvBatchKernel<<<dim3(b, c.n_head_kv), c.head_dim, 0, stream>>>(
          k_buf, v_buf, static_cast<__half*>(s.k_cache),
          static_cast<__half*>(s.v_cache), l, start_pos, max_context,
          c.n_head_kv, c.head_dim);
      const std::size_t kv_layer_elems = static_cast<std::size_t>(l) *
                                         max_context * c.n_head_kv *
                                         c.head_dim;
      const __half* k_layer =
          static_cast<const __half*>(s.k_cache) + kv_layer_elems;
      const __half* v_layer =
          static_cast<const __half*>(s.v_cache) + kv_layer_elems;
      Minicpm5WmmaAttentionKernel<<<dim3((b + 31) / 32, 16), 256, 0,
                                    stream>>>(
          q_buf, gate_buf, k_layer, v_layer, attn_ctx, start_pos, b);
      CheckStage("cmp_attn_sync", stream);
      std::vector<float> ref(b * q_dim), got(b * q_dim);
      CheckHip(hipMemcpy(ref.data(), ffn_gate_buf, b * q_dim * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy ref attn");
      CheckHip(hipMemcpy(got.data(), attn_ctx, b * q_dim * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy got attn");
      float max_abs = 0.0F;
      float max_ref = 0.0F;
      std::size_t max_i = 0;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(ref[i] - got[i]);
        if (d > max_abs) {
          max_abs = d;
          max_i = i;
        }
        max_ref = std::max(max_ref, std::fabs(ref[i]));
      }
      std::fprintf(stderr,
                   "[mc5] cmp_attn layer=%u max_abs=%g ref_at=%g got_at=%g "
                   "max_ref=%g idx=%zu\n",
                   l, max_abs, ref[max_i], got[max_i], max_ref, max_i);
      std::fflush(stderr);
    }
    if (false && !force_custom_attn &&
        static_cast<std::size_t>(start_pos) + b <= kLdsAttentionMaxSeq) {
      hip::LaunchBatchedAttention(
          q_buf, k_buf, v_buf, gate_buf, nullptr, nullptr, s.k_cache,
          s.v_cache, attn_ctx, l, start_pos, b, max_context, c.n_head,
          c.n_head_kv, c.head_dim, stream, /*skip_kv_write=*/false, nullptr);
    } else {
      WriteKvBatchKernel<<<dim3(b, c.n_head_kv), c.head_dim, 0, stream>>>(
          k_buf, v_buf, static_cast<__half*>(s.k_cache),
          static_cast<__half*>(s.v_cache), l, start_pos, max_context,
          c.n_head_kv, c.head_dim);
      profile_mark(1);
      if (f32_attn) {
        Minicpm5AttentionTileKernel<<<dim3((c.n_head + 3) / 4,
                                           (b + kAttnRowTile - 1) /
                                               kAttnRowTile),
                                      128, 0, stream>>>(
            q_buf, gate_buf, static_cast<const __half*>(s.k_cache),
            static_cast<const __half*>(s.v_cache), attn_ctx, l, start_pos,
            max_context, c.n_head, c.n_head_kv, c.head_dim, b);
      } else {
        const std::size_t kv_layer_elems = static_cast<std::size_t>(l) *
                                           max_context * c.n_head_kv *
                                           c.head_dim;
        const __half* k_layer =
            static_cast<const __half*>(s.k_cache) + kv_layer_elems;
        const __half* v_layer =
            static_cast<const __half*>(s.v_cache) + kv_layer_elems;
        Minicpm5WmmaAttentionKernel<<<dim3((b + 31) / 32, 16), 256, 0,
                                      stream>>>(
            q_buf, gate_buf, k_layer, v_layer, attn_ctx, start_pos, b);
      }
      profile_mark(2);
    }
    CheckStage("attn", stream);
    hip::LaunchQuantizeActivationQ8_1FromFp32(attn_ctx, act_q8, b,
                                              c.n_head * c.head_dim, stream);
    CheckStage("attn_quant_out", stream);
    hip::LaunchBatchedQuantGEMMPreQuantized(layer.attn_o.type,
                                            layer.attn_o.dev, act_q8, o_proj,
                                            b, c.n_embd, q_dim, stream);
    CheckStage("attn_o", stream);
    hip::LaunchBatchedResidualAdd(x, o_proj, tmp, b, c.n_embd, stream);
    CheckStage("attn_resid", stream);
    std::swap(x, tmp);

    hip::LaunchBatchedRMSNorm(x, static_cast<const float*>(layer.ffn_norm.dev),
                              normed, nullptr, b, c.n_embd, c.rms_eps, stream);
    CheckStage("ffn_norm", stream);
    hip::LaunchQuantizeActivationQ8_1FromFp32(normed, act_q8, b, c.n_embd,
                                              stream);
    CheckStage("ffn_quant", stream);
    profile_mark(3);
    if (l < c.n_dense_lead) {
      hip::LaunchBatchedQuantGEMMPreQuantized(layer.ffn_gate.type,
                                              layer.ffn_gate.dev, act_q8,
                                              ffn_gate_buf, b, c.n_ff,
                                              c.n_embd, stream);
      CheckStage("ffn_gate", stream);
      hip::LaunchBatchedQuantGEMMPreQuantized(layer.ffn_up.type,
                                              layer.ffn_up.dev, act_q8,
                                              ffn_up_buf, b, c.n_ff, c.n_embd,
                                              stream);
      CheckStage("ffn_up", stream);
      hip::LaunchBatchedFusedSwiGLUQuantizeQ8_1(ffn_gate_buf, ffn_up_buf,
                                                act_q8_b, b, c.n_ff, stream);
      CheckStage("ffn_swiglu", stream);
      hip::LaunchBatchedQuantGEMMPreQuantized(layer.ffn_down.type,
                                              layer.ffn_down.dev, act_q8_b,
                                              ffn_out, b, c.n_embd, c.n_ff,
                                              stream);
      CheckStage("ffn_down", stream);
      profile_mark(4);
    } else {
      // Router logits and top-k assignments.
      hip::LaunchBatchedGEMM(layer.gate_inp.dev, /*is_bf16=*/false, normed,
                             router_logits, b, c.n_expert, c.n_embd, stream);
      CheckStage("router_gemm", stream);
      RouteKernel<<<b, 256, 0, stream>>>(
          router_logits, static_cast<const float*>(layer.probs_b.dev),
          d_route_ids, d_route_weights, c.n_expert, c.n_expert_used,
          c.expert_weights_norm, c.expert_weights_scale);
      CheckStage("router_topk", stream);
      const std::size_t route_n =
          static_cast<std::size_t>(b) * c.n_expert_used;
      CheckHip(hipMemcpyAsync(h_route_ids.data(), d_route_ids,
                              route_n * sizeof(std::int32_t),
                              hipMemcpyDeviceToHost, stream),
               "copy route ids");
      CheckHip(hipMemcpyAsync(h_route_weights.data(), d_route_weights,
                              route_n * sizeof(float), hipMemcpyDeviceToHost,
                              stream),
               "copy route weights");
      CheckHip(hipStreamSynchronize(stream), "sync route");

      std::vector<std::uint32_t> counts(c.n_expert, 0);
      for (std::size_t i = 0; i < route_n; ++i) {
        const std::int32_t id = h_route_ids[i];
        if (id < 0 || static_cast<std::uint32_t>(id) >= c.n_expert) {
          throw std::runtime_error("minicpm5_moe: router id out of range");
        }
        ++counts[static_cast<std::size_t>(id)];
      }
      std::vector<std::uint32_t> offsets(c.n_expert + 1, 0);
      for (std::uint32_t e = 0; e < c.n_expert; ++e) {
        offsets[e + 1] = offsets[e] + counts[e];
      }
      std::vector<std::uint32_t> cursor = offsets;
      for (std::uint32_t t = 0; t < b; ++t) {
        for (std::uint32_t k = 0; k < c.n_expert_used; ++k) {
          const std::size_t idx =
              static_cast<std::size_t>(t) * c.n_expert_used + k;
          const std::uint32_t e =
              static_cast<std::uint32_t>(h_route_ids[idx]);
          const std::uint32_t slot = cursor[e]++;
          h_assign_tokens[slot] = static_cast<std::int32_t>(t);
          h_assign_weights[slot] = h_route_weights[idx];
          h_token_slots[idx] = static_cast<std::int32_t>(slot);
        }
      }
      CheckHip(hipMemcpyAsync(d_assign_tokens, h_assign_tokens.data(),
                              route_n * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream),
               "copy assignment tokens");
      CheckHip(hipMemcpyAsync(d_assign_weights, h_assign_weights.data(),
                              route_n * sizeof(float), hipMemcpyHostToDevice,
                              stream),
               "copy assignment weights");
      CheckHip(hipMemcpyAsync(d_token_slots, h_token_slots.data(),
                              route_n * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream),
               "copy token slots");
      CheckHip(hipEventRecord(expert_ready, stream), "record ready");
      for (std::uint32_t i = 0; i < kExpertStreams; ++i) {
        CheckHip(hipStreamWaitEvent(expert_streams[i], expert_ready, 0),
                 "wait ready");
      }
      profile_mark(5);

      // Shared expert over all rows (runs concurrently with the worker
      // streams).
      hip::LaunchBatchedQuantGEMMPreQuantized(
          layer.gate_shexp.type, layer.gate_shexp.dev, act_q8, ffn_gate_buf, b,
          c.n_ff_exp, c.n_embd, stream);
      CheckStage("sh_gate", stream);
      hip::LaunchBatchedQuantGEMMPreQuantized(
          layer.up_shexp.type, layer.up_shexp.dev, act_q8, ffn_up_buf, b,
          c.n_ff_exp, c.n_embd, stream);
      CheckStage("sh_up", stream);
      hip::LaunchBatchedFusedSwiGLUQuantizeQ8_1(ffn_gate_buf, ffn_up_buf,
                                                act_q8_b, b, c.n_ff_exp,
                                                stream);
      CheckStage("sh_swiglu", stream);
      hip::LaunchBatchedQuantGEMMPreQuantized(
          layer.down_shexp.type, layer.down_shexp.dev, act_q8_b, shared_out,
          b, c.n_embd, c.n_ff_exp, stream);
      CheckStage("sh_down", stream);
      profile_mark(6);

      const std::size_t expert_stride_gate =
          static_cast<std::size_t>(layer.gate_exps.m) *
          layer.gate_exps.row_bytes;
      const std::size_t expert_stride_up =
          static_cast<std::size_t>(layer.up_exps.m) * layer.up_exps.row_bytes;
      const std::size_t expert_stride_down =
          static_cast<std::size_t>(layer.down_exps.m) *
          layer.down_exps.row_bytes;
      std::uint32_t next_worker = 0;
      for (std::uint32_t e = 0; e < c.n_expert; ++e) {
        const std::uint32_t off = offsets[e];
        const std::uint32_t cnt = counts[e];
        if (cnt == 0) {
          continue;
        }
        const std::uint32_t w = next_worker % kExpertStreams;
        ++next_worker;
        hipStream_t ws = expert_streams[w];
        const void* gate_e =
            static_cast<const char*>(layer.gate_exps.dev) +
            e * expert_stride_gate;
        const void* up_e = static_cast<const char*>(layer.up_exps.dev) +
                           e * expert_stride_up;
        const void* down_e =
            static_cast<const char*>(layer.down_exps.dev) +
            e * expert_stride_down;
        char tag[48];
        std::snprintf(tag, sizeof(tag), "exp%u_gather(cnt=%u)", e, cnt);
        GatherQ8RowsKernel<<<cnt, 256, 0, ws>>>(act_q8, d_assign_tokens + off,
                                                gather_q8_s[w], b, cnt,
                                                c.n_embd);
        CheckStage(tag, ws);
        std::snprintf(tag, sizeof(tag), "exp%u_gate(cnt=%u)", e, cnt);
        LaunchExpertQuantGemm(layer.gate_exps.type, gate_e, gather_q8_s[w],
                              expert_gate_s[w], cnt, c.n_ff_exp, c.n_embd, ws);
        CheckStage(tag, ws);
        std::snprintf(tag, sizeof(tag), "exp%u_up(cnt=%u)", e, cnt);
        LaunchExpertQuantGemm(layer.up_exps.type, up_e, gather_q8_s[w],
                              expert_up_s[w], cnt, c.n_ff_exp, c.n_embd, ws);
        CheckStage(tag, ws);
        std::snprintf(tag, sizeof(tag), "exp%u_swiglu(cnt=%u)", e, cnt);
        hip::LaunchBatchedFusedSwiGLUQuantizeQ8_1(
            expert_gate_s[w], expert_up_s[w], act_q8_b_s[w], cnt,
            c.n_ff_exp, ws);
        CheckStage(tag, ws);
        std::snprintf(tag, sizeof(tag), "exp%u_down(cnt=%u)", e, cnt);
        LaunchExpertQuantGemm(
            layer.down_exps.type, down_e, act_q8_b_s[w],
            route_down + static_cast<std::size_t>(off) * c.n_embd, cnt,
            c.n_embd, c.n_ff_exp, ws);
        CheckStage(tag, ws);
      }
      for (std::uint32_t i = 0; i < kExpertStreams; ++i) {
        CheckHip(hipEventRecord(expert_done[i], expert_streams[i]),
                 "record done");
        CheckHip(hipStreamWaitEvent(stream, expert_done[i], 0),
                 "wait done");
      }
      MoeReduceKernel<<<b, 256, 0, stream>>>(
          route_down, shared_out, d_token_slots, d_assign_weights, ffn_out,
          c.n_embd, c.n_expert_used);
      CheckStage("moe_reduce", stream);
      profile_mark(7);
    }
    hip::LaunchBatchedResidualAdd(x, ffn_out, tmp, b, c.n_embd, stream);
    CheckStage("ffn_resid", stream);
    profile_mark(8);
    std::swap(x, tmp);
  }

  if (compute_logits) {
    const float* last =
        x + static_cast<std::size_t>(b - 1) * c.n_embd;
    if (debug_sync) {
      std::fprintf(stderr,
                   "[mc5] out_norm x=%p last=%p normed=%p w=%p b=%u embd=%u\n",
                   static_cast<const void*>(x), static_cast<const void*>(last),
                   static_cast<void*>(normed), weights.output_norm.dev, b,
                   c.n_embd);
      std::fflush(stderr);
    }
    hip::LaunchRMSNorm(last, static_cast<const float*>(weights.output_norm.dev),
                       normed, c.n_embd, c.rms_eps, stream);
    CheckStage("out_norm", stream);
    hip::LaunchQ8KBlockGEMV(weights.output.dev, weights.output.type, normed,
                            d_logits, c.n_vocab, c.n_embd, stream);
    CheckStage("out_gemv", stream);
    s.logits.resize(c.n_vocab);
    CheckHip(hipMemcpyAsync(s.logits.data(), d_logits,
                            c.n_vocab * sizeof(float), hipMemcpyDeviceToHost,
                            stream),
             "copy logits");
    CheckHip(hipStreamSynchronize(stream), "sync logits");
    s.has_logits = true;
    profile_mark(9);
  }
  session.SetPosition(start_pos + b);
}

void Engine::Impl::DecodeToken(Session& session, std::uint32_t token) {
  const Config& c = cfg;
  auto& s = *session.impl_;
  const std::uint32_t pos = s.position;
  if (pos >= max_context) {
    throw std::runtime_error("minicpm5_moe: context full");
  }
  const std::size_t q_dim = c.n_head * c.head_dim;
  const std::size_t kv_dim = c.n_head_kv * c.head_dim;

  auto dec_last = std::chrono::steady_clock::now();
  auto dec_mark = [&](int slot) {
    if (!profile_enabled) {
      return;
    }
    CheckHip(hipStreamSynchronize(stream), "profile decode sync");
    const auto t = std::chrono::steady_clock::now();
    decode_ns[slot] +=
        std::chrono::duration<double, std::milli>(t - dec_last).count();
    dec_last = t;
  };

  h_token_ids[0] = token;
  CheckHip(hipMemcpyAsync(d_token_ids, h_token_ids.data(),
                          sizeof(std::uint32_t), hipMemcpyHostToDevice,
                          stream),
           "copy token id");
  hip::LaunchEmbeddingLookup(weights.token_embd.dev, weights.token_embd.type,
                             d_token_ids, hidden_a, c.n_embd, stream);
  float* x = hidden_a;
  float* tmp = hidden_b;

  const auto gemv = [&](const Tensor& w, const float* in, float* out) {
    hip::LaunchQ8KBlockGEMV(w.dev, w.type, in, out, w.m, w.k, stream);
  };
  const auto swiglu = [&](const Tensor& gate, const Tensor& up,
                          const float* in, float* out) {
    if (gate.type == up.type && gate.type == core::GgmlType::kQ4_K) {
      hip::LaunchFusedSwiGLUGEMV(gate.dev, gate.type, up.dev, up.type, in, out,
                                 gate.m, gate.k, stream);
    } else {
      gemv(gate, in, dec_gate);
      gemv(up, in, dec_up);
      hip::LaunchBatchedSwiGLUActivation(dec_gate, dec_up, out, nullptr,
                                         gate.m, stream);
    }
  };

  for (std::uint32_t l = 0; l < layers_to_run; ++l) {
    auto& layer = weights.layers[l];
    hip::LaunchRMSNorm(x, static_cast<const float*>(layer.attn_norm.dev),
                       normed, c.n_embd, c.rms_eps, stream);
    {
      const std::uint32_t q_dim32 = static_cast<std::uint32_t>(q_dim);
      const std::uint32_t kv_dim32 = static_cast<std::uint32_t>(kv_dim);
      const std::uint32_t total_rows = (2U * q_dim32) + (2U * kv_dim32);
      Minicpm5DecodeQkvGateGemvKernel<<<dim3((total_rows + 3U) / 4U), 128, 0,
                                       stream>>>(
          normed, layer.attn_q.dev, layer.attn_k.dev, layer.attn_v.dev,
          layer.attn_gate.dev, layer.attn_q.type, layer.attn_k.type,
          layer.attn_v.type, layer.attn_gate.type, q_buf, k_buf, v_buf,
          gate_buf, q_dim32, kv_dim32, static_cast<std::uint32_t>(c.n_embd));
    }
    hip::LaunchRoPE(q_buf, k_buf, c.n_head, c.n_head_kv, c.head_dim,
                    c.rotary_dim, pos, c.rope_theta, stream, nullptr);
    WriteKvBatchKernel<<<dim3(1, c.n_head_kv), c.head_dim, 0, stream>>>(
        k_buf, v_buf, static_cast<__half*>(s.k_cache),
        static_cast<__half*>(s.v_cache), l, pos, max_context, c.n_head_kv,
        c.head_dim);
    dec_mark(0);
    if (f32_attn) {
      Minicpm5DecodeAttentionKernel<<<c.n_head, 256, 0, stream>>>(
          q_buf, gate_buf, static_cast<const __half*>(s.k_cache),
          static_cast<const __half*>(s.v_cache), attn_ctx, l, pos,
          max_context, c.n_head, c.n_head_kv, c.head_dim);
    } else {
      const std::uint32_t num_chunks =
          (pos + decode_attn::kKeys) / decode_attn::kKeys;
      const std::uint32_t splits =
          std::min<std::uint32_t>(decode_attn::kMaxSplits, num_chunks);
      const std::size_t kv_layer_elems =
          static_cast<std::size_t>(l) * max_context * c.n_head_kv *
          c.head_dim;
      const __half* k_layer =
          static_cast<const __half*>(s.k_cache) + kv_layer_elems;
      const __half* v_layer =
          static_cast<const __half*>(s.v_cache) + kv_layer_elems;
      Minicpm5WmmaDecodeAttentionKernel<<<dim3(splits, decode_attn::kKvHeads),
                                          256, 0, stream>>>(
          q_buf, k_layer, v_layer, dec_attn_out, dec_attn_m, dec_attn_l,
          gate_buf, attn_ctx, pos, num_chunks, splits);
      if (splits > 1) {
        Minicpm5WmmaDecodeMergeKernel<<<c.n_head, 128, 0, stream>>>(
            dec_attn_out, dec_attn_m, dec_attn_l, gate_buf, attn_ctx, splits);
      }
    }
    dec_mark(1);
    gemv(layer.attn_o, attn_ctx, o_proj);
    hip::LaunchResidualAdd(x, o_proj, tmp, c.n_embd, stream);
    std::swap(x, tmp);

    hip::LaunchRMSNorm(x, static_cast<const float*>(layer.ffn_norm.dev),
                       normed, c.n_embd, c.rms_eps, stream);
    dec_mark(2);
    if (l < c.n_dense_lead) {
      swiglu(layer.ffn_gate, layer.ffn_up, normed, ffn_gate_buf);
      gemv(layer.ffn_down, ffn_gate_buf, ffn_out);
      dec_mark(3);
      hip::LaunchResidualAdd(x, ffn_out, tmp, c.n_embd, stream);
    } else {
      hip::LaunchBatchedGEMM(layer.gate_inp.dev, /*is_bf16=*/false, normed,
                             router_logits, 1, c.n_expert, c.n_embd, stream);
      RouteKernel<<<1, 256, 0, stream>>>(
          router_logits, static_cast<const float*>(layer.probs_b.dev),
          d_route_ids, d_route_weights, c.n_expert, c.n_expert_used,
          c.expert_weights_norm, c.expert_weights_scale);
      dec_mark(3);
      const std::size_t stride_gate =
          static_cast<std::size_t>(layer.gate_exps.m) *
          layer.gate_exps.row_bytes;
      const std::size_t stride_up =
          static_cast<std::size_t>(layer.up_exps.m) * layer.up_exps.row_bytes;
      const std::size_t stride_down =
          static_cast<std::size_t>(layer.down_exps.m) *
          layer.down_exps.row_bytes;
      const std::uint32_t slots = c.n_expert_used + 1;
      const std::uint32_t gu_rows = slots * c.n_ff_exp;
      const std::uint32_t down_rows = slots * c.n_embd;
      const dim3 gu_grid((gu_rows + 3) / 4);
      const dim3 down_grid((down_rows + 3) / 4);
      MoeDecodeGateUpKernel<<<gu_grid, 128, 0, stream>>>(
          normed, d_route_ids, static_cast<const char*>(layer.gate_exps.dev),
          static_cast<const char*>(layer.up_exps.dev),
          static_cast<const char*>(layer.gate_shexp.dev),
          static_cast<const char*>(layer.up_shexp.dev),
          layer.gate_exps.type, layer.up_exps.type, layer.gate_shexp.type,
          layer.up_shexp.type, stride_gate, stride_up, c.n_expert_used,
          c.n_embd, c.n_ff_exp, dec_moe_act);
      dec_mark(4);
      MoeDecodeDownKernel<<<down_grid, 128, 0, stream>>>(
          d_route_ids,
          static_cast<const char*>(layer.down_exps.dev),
          static_cast<const char*>(layer.down_shexp.dev),
          layer.down_exps.type, layer.down_shexp.type, stride_down,
          c.n_expert_used, c.n_embd, c.n_ff_exp, dec_moe_act, dec_moe_down);
      dec_mark(5);
      MoeDecodeReduceResidualKernel<<<(c.n_embd + 255) / 256, 256, 0, stream>>>(
          dec_moe_down, d_route_weights, x, tmp, c.n_embd, c.n_expert_used);
    }
    std::swap(x, tmp);
    dec_mark(6);
  }

  hip::LaunchRMSNorm(x, static_cast<const float*>(weights.output_norm.dev),
                     normed, c.n_embd, c.rms_eps, stream);
  hip::LaunchQ8KBlockGEMV(weights.output.dev, weights.output.type, normed,
                          d_logits, c.n_vocab, c.n_embd, stream);
  s.logits.resize(c.n_vocab);
  CheckHip(hipMemcpyAsync(s.logits.data(), d_logits,
                          c.n_vocab * sizeof(float), hipMemcpyDeviceToHost,
                          stream),
           "copy logits");
  CheckHip(hipStreamSynchronize(stream), "sync logits");
  s.has_logits = true;
  dec_mark(7);
  if (profile_enabled) {
    static const char* kNames[8] = {"qkv_kv", "attn",  "o_norm", "router",
                                    "gateup", "down",  "resid",  "output"};
    std::fprintf(stderr, "[mc5] dec_profile(ms):");
    for (int i = 0; i < 8; ++i) {
      std::fprintf(stderr, " %s=%.2f", kNames[i], decode_ns[i]);
      decode_ns[i] = 0.0;
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
  }
  session.SetPosition(pos + 1);
}

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(const core::GgufReader& reader,
                                       const Config& config,
                                       std::uint32_t max_context,
                                       std::string* error) {
  try {
    auto impl = std::make_unique<Impl>();
    impl->debug_sync = std::getenv("MINICPM5_DEBUG_SYNC") != nullptr;
    impl->profile_enabled = std::getenv("MINICPM5_PROFILE") != nullptr;
    impl->f32_attn = std::getenv("MINICPM5_F32_ATTN") != nullptr;
    impl->force_custom_attn =
        std::getenv("MINICPM5_FORCE_CUSTOM_ATTN") != nullptr;
    impl->compare_attn = std::getenv("MINICPM5_COMPARE_ATTN") != nullptr;
    impl->cfg = config;
    impl->layers_to_run = config.n_layers;
    if (const char* layers = std::getenv("MINICPM5_MAX_LAYERS")) {
      const int parsed = std::atoi(layers);
      if (parsed > 0 &&
          static_cast<std::uint32_t>(parsed) < impl->layers_to_run) {
        impl->layers_to_run = static_cast<std::uint32_t>(parsed);
        std::fprintf(stderr, "[mc5] layers_to_run=%u\n", impl->layers_to_run);
        std::fflush(stderr);
      }
    }
    impl->max_context =
        std::min(max_context == 0 ? config.n_ctx : max_context, config.n_ctx);
    BindWeights(reader, config, &impl->weights);
    CheckHip(hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking),
             "hipStreamCreate");
    impl->stream_created = true;
    for (std::uint32_t i = 0; i < Impl::kExpertStreams; ++i) {
      CheckHip(hipStreamCreateWithFlags(&impl->expert_streams[i],
                                        hipStreamNonBlocking),
               "hipStreamCreate expert");
      impl->expert_streams_created = i + 1;
    }
    CheckHip(hipEventCreateWithFlags(&impl->expert_ready,
                                     hipEventDisableTiming),
             "hipEventCreate ready");
    impl->expert_ready_created = true;
    for (std::uint32_t i = 0; i < Impl::kExpertStreams; ++i) {
      CheckHip(hipEventCreateWithFlags(&impl->expert_done[i],
                                       hipEventDisableTiming),
               "hipEventCreate done");
      impl->expert_events_created = i + 1;
    }
    impl->AllocateWeights();
    impl->AllocateScratch();
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
  } catch (const std::exception& exception) {
    if (error != nullptr) {
      *error = exception.what();
    }
    return nullptr;
  }
}

const Config& Engine::config() const noexcept { return impl_->cfg; }
std::uint32_t Engine::max_context() const noexcept {
  return impl_->max_context;
}
std::uint32_t Engine::max_batch() const noexcept { return impl_->max_batch; }
std::size_t Engine::weights_bytes() const noexcept {
  return impl_->weights_bytes;
}
std::size_t Engine::kv_bytes_per_session() const noexcept {
  const auto c = impl_->cfg;
  return static_cast<std::size_t>(c.n_layers) * c.n_head_kv *
         c.head_dim * 2 /*k+v*/ * sizeof(std::uint16_t) * impl_->max_context;
}
std::size_t Engine::scratch_bytes() const noexcept {
  return impl_->scratch_bytes;
}

std::unique_ptr<Session> Engine::CreateSession() {
  auto impl = std::make_unique<Session::Impl>();
  const auto c = impl_->cfg;
  const std::size_t k_bytes = static_cast<std::size_t>(c.n_layers) *
                              c.n_head_kv * c.head_dim *
                              impl_->max_context * sizeof(std::uint16_t);
  CheckHip(hipMalloc(&impl->k_cache, k_bytes), "hipMalloc k cache");
  CheckHip(hipMalloc(&impl->v_cache, k_bytes), "hipMalloc v cache");
  impl->logits.resize(c.n_vocab);
  return std::unique_ptr<Session>(new Session(std::move(impl)));
}

void Engine::Prefill(Session& session,
                     std::span<const std::uint32_t> tokens,
                     bool compute_logits) {
  if (tokens.empty()) {
    return;
  }
  const Config& c = impl_->cfg;
  for (const auto token : tokens) {
    if (token >= c.n_vocab) {
      throw std::invalid_argument("minicpm5_moe: token id out of vocabulary");
    }
  }
  if (static_cast<std::size_t>(session.position()) + tokens.size() >
      impl_->max_context) {
    throw std::runtime_error("minicpm5_moe: prompt exceeds context");
  }
  std::size_t offset = 0;
  while (offset < tokens.size()) {
    const std::size_t count =
        std::min<std::size_t>(impl_->max_batch, tokens.size() - offset);
    const bool last = offset + count == tokens.size();
    impl_->PrefillChunk(session, tokens.subspan(offset, count),
                        compute_logits && last);
    offset += count;
  }
  if (impl_->profile_enabled) {
    static const char* kNames[Impl::kProfileSlots] = {
        "embed",     "attn_qkv", "attn_ker", "attn_o",   "dense_ffn",
        "router",    "shared",   "experts",  "moe_add",  "output"};
    std::fprintf(stderr, "[mc5] profile(ms):");
    for (int i = 0; i < Impl::kProfileSlots; ++i) {
      std::fprintf(stderr, " %s=%.1f", kNames[i], impl_->profile_ns[i]);
      impl_->profile_ns[i] = 0.0;
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
  }
}

void Engine::Decode(Session& session, std::uint32_t token) {
  if (token >= impl_->cfg.n_vocab) {
    throw std::invalid_argument("minicpm5_moe: token id out of vocabulary");
  }
  impl_->DecodeToken(session, token);
}

}  // namespace gufo::models::minicpm5
