#pragma once

// The ordered unsigned image of a float: larger floats map to larger words,
// and 0 lies below every finite value.
static __device__ __forceinline__ uint32_t sketch_order(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

static __device__ __forceinline__ float sketch_unorder(uint32_t word) {
  return __uint_as_float((word & 0x80000000u) != 0 ? word & 0x7FFFFFFFu
                                                   : ~word);
}

constexpr int kSketchGroups = 3;  // 32-weight groups per lane, K <= 3072
constexpr int kSketchRowsPerWave = 2;
constexpr int kSketchWaves = 16;

// Approximate logits of one row from the two-bit sketch (SketchQ4K): each
// lane holds its groups' Q8_1 inputs, and the block's largest logit goes to
// *max_word as sketch_order bits.
template<int waves, int fixed_groups = 0>
__launch_bounds__(32 * waves) static __global__ void mul_mat_vec_sketch2(
    const uint2* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales, const block_q8_1* __restrict__ input,
    float* __restrict__ output, uint32_t* __restrict__ max_word, int group_count,
    int rows) {
  constexpr int steps = fixed_groups ? fixed_groups / 32 : kSketchGroups;
  static_assert(fixed_groups % 32 == 0);
  const int groups = fixed_groups ? fixed_groups : group_count;
  __shared__ float block_max[waves];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  int xq[steps][8];
  float xd[steps], xs[steps];
#pragma unroll
  for (int g = 0; g < steps; ++g) {
    const int gi = lane + 32 * g;
    const block_q8_1& x = input[gi < groups ? gi : 0];
    __builtin_memcpy(xq[g], x.qs, sizeof(xq[g]));
    xd[g] = __low2float(x.ds);
    xs[g] = __high2float(x.ds);
  }
  float best = -INFINITY;
  const int row0 = (blockIdx.x * waves + wave) * kSketchRowsPerWave;
#pragma unroll
  for (int r = 0; r < kSketchRowsPerWave; ++r) {
    const int row = row0 + r;
    if (row >= rows)
      break;
    float acc = 0.0f;
    const float row_scale = row_scales[row];
#pragma unroll
    for (int g = 0; g < steps; ++g) {
      const int gi = lane + 32 * g;
      if (gi < groups) {
        const uint2 c = codes[static_cast<size_t>(row) * groups + gi];
        const float dw =
            row_scale *
            exp2f(-0.0625f *
                  static_cast<float>(
                      scales[static_cast<size_t>(row) * groups + gi]));
        int isum = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          isum = __builtin_amdgcn_sudot4(false, (c.x >> (2 * s)) & 0x03030303,
                                         true, xq[g][s], isum, false);
          isum = __builtin_amdgcn_sudot4(false, (c.y >> (2 * s)) & 0x03030303,
                                         true, xq[g][4 + s], isum, false);
        }
        acc += dw * (xd[g] * static_cast<float>(isum) - 1.5f * xs[g]);
      }
    }
    acc = warp_reduce_sum<32>(acc);
    if (lane == 0)
      output[row] = acc;
    best = fmaxf(best, acc);
  }
  if (lane == 0)
    block_max[wave] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = block_max[0];
    for (int w = 1; w < waves; ++w)
      m = fmaxf(m, block_max[w]);
    if (m > -INFINITY)
      atomicMax(max_word, sketch_order(m));
  }
}

// mul_mat_vec_q4k_dense<1> again for the rows whose sketch logit lies within
// `margin` of the largest: one wave per 32 rows, each candidate row with
// that kernel's loop and reduction. The last block clears the counters.
__launch_bounds__(32, 1) static __global__ void mul_mat_vec_q4k_rescore(
    const void* __restrict__ weights, const block_q8_1* __restrict__ input,
    float* __restrict__ output, uint32_t* __restrict__ max_word,
    uint32_t* __restrict__ exited, const uint32_t ncols_x,
    const uint32_t nrows_x, const float margin) {
  constexpr int qi = QI4_K;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const float threshold =
      sketch_unorder(__hip_atomic_load(max_word, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT)) -
      margin;
  const int base = blockIdx.x * 32;
  const bool candidate = base + lane < static_cast<int>(nrows_x) &&
                         output[base + lane] >= threshold;
  uint32_t pending = static_cast<uint32_t>(__ballot(candidate));
  const int blocks_per_row = ncols_x / QK_K;
  const int kqs = vdr * (lane % (qi / vdr));
  while (pending != 0) {
    const int row = base + __builtin_ctz(pending);
    pending &= pending - 1;
    const int row_offset = row * blocks_per_row;
    float sum = 0.0f;
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
         kbx += blocks_per_iter) {
      const int kby = kbx * (QK_K / QK8_1);
      const Q4MoeFragment w(weights, row_offset + kbx, kqs);
      sum = w.Accumulate(sum, input + kby, kqs);
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == 0)
      output[row] = sum;
  }
  if (lane == 0 &&
      __hip_atomic_fetch_add(exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    __hip_atomic_store(max_word, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(exited, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

// mul_mat_vec_sketch2 for `inputs` rows at K = 2048 (two groups per lane):
// one pass over the sketch for every row, each row's logits formed exactly
// as the one-row kernel forms them, and row t's largest logit in
// max_words[t].
template<int inputs>
__launch_bounds__(32 * kSketchWaves) static __global__
    void mul_mat_vec_sketch2_rows(const uint2* __restrict__ codes,
                                  const uint8_t* __restrict__ scales,
                                  const float* __restrict__ row_scales,
                                  const block_q8_1* __restrict__ input,
                                  float* __restrict__ output,
                                  uint32_t* __restrict__ max_words, int rows,
                                  int input_stride, int output_stride) {
  constexpr int kGroups = 2;
  constexpr int groups = 32 * kGroups;
  __shared__ float block_max[kSketchWaves][inputs];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  int xq[inputs][kGroups][8];
  float xd[inputs][kGroups], xs[inputs][kGroups];
#pragma unroll
  for (int t = 0; t < inputs; ++t) {
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const block_q8_1& x = input[t * input_stride + lane + 32 * g];
      __builtin_memcpy(xq[t][g], x.qs, sizeof(xq[t][g]));
      xd[t][g] = __low2float(x.ds);
      xs[t][g] = __high2float(x.ds);
    }
  }
  float best[inputs];
#pragma unroll
  for (int t = 0; t < inputs; ++t)
    best[t] = -INFINITY;
  const int row0 = (blockIdx.x * kSketchWaves + wave) * kSketchRowsPerWave;
#pragma unroll
  for (int r = 0; r < kSketchRowsPerWave; ++r) {
    const int row = row0 + r;
    if (row >= rows)
      break;
    float acc[inputs] = {};
    const float row_scale = row_scales[row];
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const int gi = lane + 32 * g;
      const uint2 c = codes[static_cast<size_t>(row) * groups + gi];
      const float dw =
          row_scale *
          exp2f(-0.0625f *
                static_cast<float>(scales[static_cast<size_t>(row) * groups + gi]));
#pragma unroll
      for (int t = 0; t < inputs; ++t) {
        int isum = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          isum = __builtin_amdgcn_sudot4(false, (c.x >> (2 * s)) & 0x03030303,
                                         true, xq[t][g][s], isum, false);
          isum = __builtin_amdgcn_sudot4(false, (c.y >> (2 * s)) & 0x03030303,
                                         true, xq[t][g][4 + s], isum, false);
        }
        acc[t] += dw * (xd[t][g] * static_cast<float>(isum) - 1.5f * xs[t][g]);
      }
    }
#pragma unroll
    for (int t = 0; t < inputs; ++t) {
      acc[t] = warp_reduce_sum<32>(acc[t]);
      if (lane == 0)
        output[static_cast<size_t>(t) * output_stride + row] = acc[t];
      best[t] = fmaxf(best[t], acc[t]);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < inputs; ++t)
      block_max[wave][t] = best[t];
  }
  __syncthreads();
  if (threadIdx.x < inputs) {
    const int t = threadIdx.x;
    float m = block_max[0][t];
    for (int w = 1; w < kSketchWaves; ++w)
      m = fmaxf(m, block_max[w][t]);
    if (m > -INFINITY)
      atomicMax(max_words + t, sketch_order(m));
  }
}

// mul_mat_vec_q4k_rescore for row blockIdx.y of several: its candidates
// against its own largest sketch logit. The last block clears every row's
// word and the exit counter.
__launch_bounds__(32, 1) static __global__ void mul_mat_vec_q4k_rescore_rows(
    const void* __restrict__ weights, const block_q8_1* __restrict__ input,
    float* __restrict__ output, uint32_t* __restrict__ max_words,
    uint32_t* __restrict__ exited, const uint32_t ncols_x,
    const uint32_t nrows_x, const float margin, const int input_stride,
    const int output_stride) {
  constexpr int qi = QI4_K;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int t = blockIdx.y;
  input += t * input_stride;
  output += static_cast<size_t>(t) * output_stride;
  const float threshold =
      sketch_unorder(__hip_atomic_load(max_words + t, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT)) -
      margin;
  const int base = blockIdx.x * 32;
  const bool candidate = base + lane < static_cast<int>(nrows_x) &&
                         output[base + lane] >= threshold;
  uint32_t pending = static_cast<uint32_t>(__ballot(candidate));
  const int blocks_per_row = ncols_x / QK_K;
  const int kqs = vdr * (lane % (qi / vdr));
  while (pending != 0) {
    const int row = base + __builtin_ctz(pending);
    pending &= pending - 1;
    const int row_offset = row * blocks_per_row;
    float sum = 0.0f;
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
         kbx += blocks_per_iter) {
      const int kby = kbx * (QK_K / QK8_1);
      const Q4MoeFragment w(weights, row_offset + kbx, kqs);
      sum = w.Accumulate(sum, input + kby, kqs);
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == 0)
      output[row] = sum;
  }
  if (lane == 0 &&
      __hip_atomic_fetch_add(exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) ==
          gridDim.x * gridDim.y - 1) {
    for (unsigned r = 0; r < gridDim.y; ++r)
      __hip_atomic_store(max_words + r, 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(exited, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

void mul_mat_vec_q4k_sketch_rows_dispatch(
    const void* codes, const void* scales, const float* row_scales,
    const void* weights, const block_q8_1* input, float* output,
    uint32_t* counters, int k, int rows, int tokens, int input_stride,
    int output_stride, float margin, hipStream_t stream) {
  GGML_ASSERT(k == 2048 && tokens >= 1 &&
              tokens <= kMmvqSketchMaxRows);
  constexpr int rows_per_block = kSketchRowsPerWave * kSketchWaves;
  const int blocks = (rows + rows_per_block - 1) / rows_per_block;
  uint32_t* max_words = counters + 2;
  // Up to four rows per sketch pass keep their inputs in registers.
  for (int t0 = 0; t0 < tokens; t0 += 4) {
    const int n = min(4, tokens - t0);
    const auto launch = [&](auto width) {
      constexpr int kInputs = decltype(width)::value;
      mul_mat_vec_sketch2_rows<kInputs>
          <<<blocks, 32 * kSketchWaves, 0, stream>>>(
              static_cast<const uint2*>(codes),
              static_cast<const uint8_t*>(scales), row_scales,
              input + t0 * input_stride,
              output + static_cast<size_t>(t0) * output_stride,
              max_words + t0, rows, input_stride, output_stride);
    };
    switch (n) {
      case 1: launch(std::integral_constant<int, 1>{}); break;
      case 2: launch(std::integral_constant<int, 2>{}); break;
      case 3: launch(std::integral_constant<int, 3>{}); break;
      default: launch(std::integral_constant<int, 4>{}); break;
    }
  }
  mul_mat_vec_q4k_rescore_rows<<<dim3((rows + 31) / 32, tokens), 32, 0,
                                 stream>>>(weights, input, output, max_words,
                                           counters + 1, k, rows, margin,
                                           input_stride, output_stride);
}

void mul_mat_vec_q4k_sketch_dispatch(const void* codes, const void* scales,
                                     const float* row_scales,
                                     const void* weights,
                                     const block_q8_1* input, float* output,
                                     uint32_t* counters, int k, int rows,
                                     float margin, hipStream_t stream) {
  const int groups = k / 32;
  GGML_ASSERT(k % QK_K == 0 && groups <= 32 * kSketchGroups);
  const auto* words = static_cast<const uint2*>(codes);
  const auto* bytes = static_cast<const uint8_t*>(scales);
  // Two full groups per lane: no third input load or partial-group checks.
  if (groups == 64 && is_gfx1151_wave32()) {
    constexpr int waves = 8;
    constexpr int block_rows = kSketchRowsPerWave * waves;
    mul_mat_vec_sketch2<waves, 64><<<(rows + block_rows - 1) / block_rows,
                                      32 * waves, 0, stream>>>(
        words, bytes, row_scales, input, output, counters, groups, rows);
  } else {
    constexpr int block_rows = kSketchRowsPerWave * kSketchWaves;
    mul_mat_vec_sketch2<kSketchWaves>
        <<<(rows + block_rows - 1) / block_rows, 32 * kSketchWaves, 0, stream>>>(
            words, bytes, row_scales, input, output, counters, groups, rows);
  }
  mul_mat_vec_q4k_rescore<<<(rows + 31) / 32, 32, 0, stream>>>(
      weights, input, output, counters, counters + 1, k, rows, margin);
}

// Multi-token two-bit sketch for Q8_0 output head (2..9 tokens): reads the
// 2.25-bit sketch weights once per row across all tokens in the batch, and
// specializes max_groups=2 for K=2048 (18 KiB LDS instead of 28 KiB).
template<int tokens, int max_groups>
__launch_bounds__(32 * kSketchWaves) static __global__
    void mul_mat_vec_sketch2_batch(const uint2* __restrict__ codes,
                                   const uint8_t* __restrict__ scales,
                                   const float* __restrict__ row_scales,
                                   const block_q8_1* __restrict__ input,
                                   float* __restrict__ output,
                                   uint32_t* __restrict__ max_words, int groups,
                                   int rows, int input_stride) {
  __shared__ block_q8_1 s_x[tokens][32 * max_groups];
  __shared__ float block_max[tokens][kSketchWaves];
  const int total_in = tokens * groups;
  for (int idx = threadIdx.x; idx < total_in; idx += 32 * kSketchWaves) {
    const int t = idx / groups;
    const int g = idx % groups;
    s_x[t][g] = input[t * input_stride + g];
  }
  __syncthreads();

  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  float best[tokens];
#pragma unroll
  for (int t = 0; t < tokens; ++t)
    best[t] = -INFINITY;

  const int row0 = (blockIdx.x * kSketchWaves + wave) * kSketchRowsPerWave;
#pragma unroll
  for (int r = 0; r < kSketchRowsPerWave; ++r) {
    const int row = row0 + r;
    if (row >= rows)
      break;
    const float row_scale = row_scales[row];
    uint32_t c_nib[max_groups][8];
    float dw[max_groups];
#pragma unroll
    for (int g = 0; g < max_groups; ++g) {
      const int gi = lane + 32 * g;
      if (max_groups == 2 || gi < groups) {
        const uint2 cw = codes[static_cast<size_t>(row) * groups + gi];
        dw[g] = row_scale *
                exp2f(-0.0625f *
                      static_cast<float>(
                          scales[static_cast<size_t>(row) * groups + gi]));
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          c_nib[g][s] = (cw.x >> (2 * s)) & 0x03030303u;
          c_nib[g][4 + s] = (cw.y >> (2 * s)) & 0x03030303u;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      float acc = 0.0f;
#pragma unroll
      for (int g = 0; g < max_groups; ++g) {
        const int gi = lane + 32 * g;
        if (max_groups == 2 || gi < groups) {
          const block_q8_1& x = s_x[t][gi];
          int xq[8];
          __builtin_memcpy(xq, x.qs, sizeof(xq));
          const float xd = __low2float(x.ds);
          const float xs = __high2float(x.ds);
          int isum = 0;
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            isum = __builtin_amdgcn_sudot4(false, c_nib[g][s], true, xq[s],
                                           isum, false);
          }
          acc += dw[g] * (xd * static_cast<float>(isum) - 1.5f * xs);
        }
      }
      acc = warp_reduce_sum<32>(acc);
      if (lane == 0)
        output[static_cast<size_t>(t) * rows + row] = acc;
      best[t] = fmaxf(best[t], acc);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < tokens; ++t)
      block_max[t][wave] = best[t];
  }
  __syncthreads();
  if (threadIdx.x < tokens) {
    const int t = threadIdx.x;
    float m = block_max[t][0];
#pragma unroll
    for (int w = 1; w < kSketchWaves; ++w)
      m = fmaxf(m, block_max[t][w]);
    if (m > -INFINITY)
      atomicMax(max_words + t, sketch_order(m));
  }
}

// Exact Q8_0 rescore for candidate rows within `margin` of each token's top
// sketch logit. Uses the exact mul_mat_vec_q8 dot product & warp reduction.
template<int tokens>
__launch_bounds__(32, 1) static __global__ void mul_mat_vec_q8_rescore(
    const void* __restrict__ weights, const block_q8_1* __restrict__ input,
    float* __restrict__ output, uint32_t* __restrict__ max_words,
    uint32_t* __restrict__ exited, const uint32_t ncols_x,
    const uint32_t nrows_x, const uint32_t input_stride, const float margin, bool planar) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int base = blockIdx.x * 32;
  const int blocks_per_row = ncols_x / QK8_0;
  const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
  for (int t = 0; t < tokens; ++t) {
    const float threshold =
        sketch_unorder(__hip_atomic_load(max_words + t, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT)) -
        margin;
    float* out_t = output + static_cast<size_t>(t) * nrows_x;
    const bool candidate =
        base + lane < static_cast<int>(nrows_x) && out_t[base + lane] >= threshold;
    uint32_t pending = static_cast<uint32_t>(__ballot(candidate));
    const block_q8_1* in_t = input + static_cast<size_t>(t) * input_stride;
    while (pending != 0) {
      const int row = base + __builtin_ctz(pending);
      pending &= pending - 1;
      if (planar) {
        float value[1];
        ExactLogits<1>(static_cast<const uint8_t*>(weights), in_t, row,
                       blocks_per_row, input_stride, lane, value);
        if (lane == 0)
          out_t[row] = value[0];
        continue;
      }
      const int row_offset = row * blocks_per_row;
      float sum = 0.0f;
      for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
           kbx += blocks_per_iter) {
        sum += vec_dot_q8_0_q8_1(weights, in_t + kbx, row_offset + kbx, kqs);
      }
      sum = warp_reduce_sum<32>(sum);
      if (lane == 0)
        out_t[row] = sum;
    }
  }
  if (lane == 0 &&
      __hip_atomic_fetch_add(exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
#pragma unroll
    for (int t = 0; t < tokens; ++t)
      __hip_atomic_store(max_words + t, 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(exited, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

template<int tokens>
static void launch_q8_sketch(const void* codes, const void* scales,
                             const float* row_scales, const void* weights,
                             const block_q8_1* input, float* output,
                             uint32_t* counters, int k, int rows,
                             int input_stride, float margin,
                             bool planar, hipStream_t stream) {
  const int groups = k / 32;
  constexpr int rows_per_block = kSketchRowsPerWave * kSketchWaves;
  if constexpr (tokens == 1) {
    mul_mat_vec_sketch2<kSketchWaves><<<(rows + rows_per_block - 1) / rows_per_block,
                          32 * kSketchWaves, 0, stream>>>(
        static_cast<const uint2*>(codes), static_cast<const uint8_t*>(scales),
        row_scales, input, output, counters, groups, rows);
  } else if (groups == 64) {
    mul_mat_vec_sketch2_batch<tokens, 2>
        <<<(rows + rows_per_block - 1) / rows_per_block, 32 * kSketchWaves, 0,
           stream>>>(static_cast<const uint2*>(codes),
                     static_cast<const uint8_t*>(scales), row_scales, input,
                     output, counters, groups, rows, input_stride);
  } else {
    mul_mat_vec_sketch2_batch<tokens, kSketchGroups>
        <<<(rows + rows_per_block - 1) / rows_per_block, 32 * kSketchWaves, 0,
           stream>>>(static_cast<const uint2*>(codes),
                     static_cast<const uint8_t*>(scales), row_scales, input,
                     output, counters, groups, rows, input_stride);
  }
  mul_mat_vec_q8_rescore<tokens><<<(rows + 31) / 32, 32, 0, stream>>>(
      weights, input, output, counters, counters + tokens, k, rows,
      input_stride, margin, planar);
}

void mul_mat_vec_q8_sketch_dispatch(const void* codes, const void* scales,
                                    const float* row_scales,
                                    const void* weights,
                                    const block_q8_1* input, float* output,
                                    uint32_t* counters, int k, int rows,
                                    int tokens, int input_stride, float margin,
                                    bool planar, hipStream_t stream) {
  const int groups = k / 32;
  GGML_ASSERT(k % QK8_0 == 0 && groups <= 32 * kSketchGroups && tokens >= 1 &&
              tokens <= QWEN4EXP_Q8_SKETCH_ROWS);
  switch (tokens) {
    case 1:
      launch_q8_sketch<1>(codes, scales, row_scales, weights, input, output,
                          counters, k, rows, input_stride, margin, planar, stream);
      break;
    case 2:
      launch_q8_sketch<2>(codes, scales, row_scales, weights, input, output,
                          counters, k, rows, input_stride, margin, planar, stream);
      break;
    case 3:
      launch_q8_sketch<3>(codes, scales, row_scales, weights, input, output,
                          counters, k, rows, input_stride, margin, planar, stream);
      break;
    case 4:
      launch_q8_sketch<4>(codes, scales, row_scales, weights, input, output,
                          counters, k, rows, input_stride, margin, planar, stream);
      break;
    case 5:
      launch_q8_sketch<5>(codes, scales, row_scales, weights, input, output,
                          counters, k, rows, input_stride, margin, planar, stream);
      break;
    case 6:
      launch_q8_sketch<6>(codes, scales, row_scales, weights, input, output,
                          counters, k, rows, input_stride, margin, planar, stream);
      break;
    case 7:
      launch_q8_sketch<7>(codes, scales, row_scales, weights, input, output,
                          counters, k, rows, input_stride, margin, planar, stream);
      break;
    case 9:
      launch_q8_sketch<9>(codes, scales, row_scales, weights, input, output,
                          counters, k, rows, input_stride, margin, planar, stream);
      break;
    default:
      launch_q8_sketch<8>(codes, scales, row_scales, weights, input, output,
                          counters, k, rows, input_stride, margin, planar, stream);
      break;
  }
}
