#include <metal_stdlib>
using namespace metal;

constant uint H = 6656, I = 19968, A = 4096, VOCAB = 202048;
struct NormArgs { float eps; uint count, row; };
struct LogitArgs { float multiplier, cap; };

// One threadgroup per token, with FP32 reduction and a single rounding at output.
inline float rms_reduce(float sum, uint lane, uint sg, threadgroup float* sums, float eps) {
    sum = simd_sum(sum);
    if (!lane) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rsqrt(simd_sum(lane < 8 ? sums[lane] : 0.f) / H + eps);
}
kernel void fq4_embed_rmsnorm(device const uint* token [[buffer(0)]], device const uint* w [[buffer(1)]],
                             device const half* scale [[buffer(2)]], device const half* offset [[buffer(3)]],
                             device float4* y [[buffer(4)]], constant NormArgs& p [[buffer(5)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[8];
    const uint id = token[row];
    float4 values[4][2];
    float sum = 0;
    for (uint j = 0; j < 4; ++j) {
        uint i = j * 256 + tid;
        if (i >= H / 8) break;
        const uint q = w[id * (H / 8) + i], meta = id * (H / 256) + i / 32;
        float z = float(offset[meta]), s = float(scale[meta]);
        float4 lo = (float4((uint4(q) >> uint4(0,4,8,12)) & 15u) + z) * s;
        float4 hi = (float4((uint4(q) >> uint4(16,20,24,28)) & 15u) + z) * s;
        values[j][0] = lo; values[j][1] = hi;
        sum += dot(lo, lo) + dot(hi, hi);
    }
    float r = rms_reduce(sum, lane, sg, sums, p.eps);
    for (uint j = 0; j < 4; ++j) {
        uint i = j * 256 + tid;
        if (i >= H / 8) break;
        // FP16 embedding activation, promoted for the residual stream.
        y[row * (H / 4) + 2*i] = float4(half4(values[j][0] * r));
        y[row * (H / 4) + 2*i+1] = float4(half4(values[j][1] * r));
    }
}

inline float4 bf16_weight(device const ushort4* w, uint i) {
    return as_type<float4>(uint4(w[i]) << 16);
}
template <bool Shift, bool Add>
inline void weighted_norm(device const float4* x, device const ushort4* w, device half4* y,
                          device float4* residual, constant NormArgs& p, uint row, uint tid,
                          uint sg, uint lane, threadgroup float* sums) {
    x += (row + p.row) * (H / 4);
    float4 samples[7];
    float sum = 0;
    for (uint j = 0; j < 7; ++j) {
        uint i = j * 256 + tid;
        if (i >= H / 4) break;
        samples[j] = x[i];
        sum += dot(samples[j], samples[j]);
    }
    const float r = rms_reduce(sum, lane, sg, sums, p.eps);
    for (uint j = 0; j < 7; ++j) {
        uint i = j * 256 + tid;
        if (i >= H / 4) break;
        float4 v = samples[j] * r * (bf16_weight(w, i) + float(Shift));
        uint at = row * (H / 4) + i;
        if (Add) residual[at] += v;
        else y[at] = half4(v);
    }
}
#define NORM_KERNEL(NAME, SHIFT, ADD) \
kernel void NAME(device const float4* x [[buffer(0)]], device const ushort4* w [[buffer(1)]], \
                 device half4* y [[buffer(2)]], constant NormArgs& p [[buffer(3)]], \
                 uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sums[8]; \
    weighted_norm<SHIFT, ADD>(x, w, y, reinterpret_cast<device float4*>(y), p, row, tid, sg, lane, sums); \
}
NORM_KERNEL(rmsnorm_shifted, true, false)
NORM_KERNEL(rmsnorm_unshifted, false, false)
// Fuse post-norm and residual add without rounding or writing an intermediate.
NORM_KERNEL(rmsnorm_shifted_residual_add, true, true)

kernel void residual_add_f32_to_half(device const float4* x, device const float4* y, device half4* z,
                                    uint idx [[thread_position_in_grid]]) { z[idx] = half4(x[idx] + y[idx]); }
kernel void residual_add(device float4* x, device const float4* y,
                         uint idx [[thread_position_in_grid]]) { x[idx] += y[idx]; }
kernel void swiglu_f32_to_half(device const float4* gate, device const float4* up, device half4* out,
                              constant NormArgs& p, uint i [[thread_position_in_grid]]) {
    if (i >= p.count * (I/4)) return;
    float4 g = gate[i];
    out[i] = half4(g * up[i] / (1.f + exp(-g)));
}
kernel void attn_gate_mul_f32_to_half(device const float4* gate, device const float4* attn, device half4* out,
                                    constant NormArgs& p, uint i [[thread_position_in_grid]]) {
    if (i < p.count * (A/4)) out[i] = half4(attn[i] / (1.f + exp(-gate[i])));
}
kernel void capture_f32(device const float4* x, device float4* y, uint i [[thread_position_in_grid]]) { y[i] = x[i]; }
kernel void capture_tap(device const float4* x, device float4* y, uint i [[thread_position_in_grid]]) {
    y[(i/(H/4))*5*(H/4)+i%(H/4)] = x[i];
}
kernel void capture_f16(device const half4* x, device float4* y, uint i [[thread_position_in_grid]]) { y[i] = float4(x[i]); }

// Transpose the full M=32 input to a projection so MMA can load adjacent
// token activations in one register pair. One group covers 16 K positions.
kernel void transpose_activation32(device const half2* x, device half2* out,
                                   constant Shape& p, uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half tile[32][18];
    const uint k0 = group*16;
    for (uint i = tid; i < 256; i += 128) {
        uint m = i/8, k = (i%8)*2;
        half2 v = x[(m*p.K+k0+k)/2];
        tile[m][k] = v[0]; tile[m][k+1] = v[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256; i += 128) {
        uint k = i/16, m = (i%16)*2;
        out[(k0+k)*16+m/2] = half2(tile[m][k], tile[m+1][k]);
    }
}

struct LogitWinner { float value; uint id; };
inline LogitWinner reduce_winner(float v, uint id) {
    float best = simd_max(v);
    return {best, simd_min(v == best ? id : 0xffffffffu)};
}
constant uint LOGIT_GROUPS = (VOCAB + 1023) / 1024;
kernel void logit_transform_argmax(device float* logits, device LogitWinner* winners,
                                   constant LogitArgs& p, uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup LogitWinner temp[8];
    logits += (group / LOGIT_GROUPS) * VOCAB;
    uint tile = group % LOGIT_GROUPS;
    float v = -INFINITY;
    uint id = 0xffffffffu;
    for (uint j = 0; j < 4; ++j) {
        uint i = tile * 1024 + j * 256 + tid;
        if (i >= VOCAB) break;
        float l = p.cap * tanh(logits[i] * (p.multiplier / p.cap));
        logits[i] = l;
        if (l > v) { v = l; id = i; }
    }
    auto best = reduce_winner(v, id);
    if (!lane) temp[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        auto x = lane < 8 ? temp[lane] : LogitWinner{-INFINITY, 0xffffffffu};
        auto r = reduce_winner(x.value, x.id);
        if (!lane) winners[group] = r;
    }
}
kernel void logit_argmax_finish(device const LogitWinner* winners, device uint* result,
                                uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup LogitWinner temp[8];
    auto x = tid < LOGIT_GROUPS ? winners[row*LOGIT_GROUPS+tid] : LogitWinner{-INFINITY, 0xffffffffu};
    auto best = reduce_winner(x.value, x.id);
    if (!lane) temp[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        x = lane < 8 ? temp[lane] : LogitWinner{-INFINITY, 0xffffffffu};
        auto r = reduce_winner(x.value, x.id);
        if (!lane) result[row] = r.id;
    }
}
