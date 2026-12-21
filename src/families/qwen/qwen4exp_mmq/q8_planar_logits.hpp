#pragma once

/// The full head's logits of one row for `tokens` inputs (lane 0 holds
/// them): mul_mat_vec_q8's loop, arithmetic and reduction (one wave per
/// row), which every width of qwen4exp_mmq_q8_0_dense_vec_preq keeps per
/// input.
template <int tokens>
__device__ __forceinline__ void ExactLogits(const uint8_t* __restrict__ w,
                                            const block_q8_1* __restrict__ x,
                                            int row, int blocks,
                                            int input_stride, int lane,
                                            float (&sum)[tokens]) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const auto rb = qwen4exp_q8p::RowOf(w, row, blocks);
  const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
  for (int t = 0; t < tokens; ++t)
    sum[t] = 0.0f;
  for (int kbx = lane / (qi / vdr); kbx < blocks; kbx += blocks_per_iter) {
    int v[vdr];
    qwen4exp_q8p::CodePair(rb, kbx, kqs, v);
    const float d = __half2float(qwen4exp_q8p::Scale(qwen4exp_q8p::ScaleBits(rb, kbx)));
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      const block_q8_1* y = x + t * input_stride + kbx;
      int sumi = 0;
#pragma unroll
      for (int i = 0; i < vdr; ++i)
        sumi = ggml_hip_dp4a(v[i], get_int_b4(y->qs, kqs + i), sumi);
      // The full head's form (mul_mat_vec_q8_ahead): d0 * sumi, then one fma
      // with d1 into the sum, kept from contracting otherwise.
      float p = d * static_cast<float>(sumi);
      asm volatile("" : "+v"(p));
      sum[t] = __builtin_fmaf(p, __half2float(__low2half(y->ds)), sum[t]);
      asm volatile("" : "+v"(sum[t]));
    }
  }
#pragma unroll
  for (int t = 0; t < tokens; ++t)
    sum[t] = warp_reduce_sum<32>(sum[t]);
}
