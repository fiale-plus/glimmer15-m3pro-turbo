#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct AttnArgs {
    uint start, count, window, parts;
    float eps, theta, q_scale;
    uint block;
};
constant uint D = 128, HQ = 32, HK = 2, KV = 2 * HK * D;
constant uint KEY_BLOCK = 128, PART_FLOATS = D + 4;

template<bool Q4>
inline void qkv_write(device const float* q, device const float* k, device const float* v,
                      device half* qo, device half* staged, constant AttnArgs& p,
                      uint group, uint lane) {
    uint row = group / (HQ + HK), head = group % (HQ + HK);
    bool is_q = head < HQ;
    uint qidx = (row * HQ + head) * D;
    uint kidx = (row * HK + (is_q ? 0 : head-HQ)) * D;
    device const float* x = is_q ? q + qidx : k + kidx;
    float4 a(x[lane], x[lane + 32], x[lane + 64], x[lane + 96]);
    float r = rsqrt(simd_sum(dot(a, a)) / D + p.eps) * (is_q ? p.q_scale : 1.f);
    a *= r;
    if (p.window) {
        // Half-split HF RoPE, with absolute position even after ring wrap.
        float2 freq = pow(float2(p.theta), -float2(lane, lane+32) / 64.f);
        float2 c, s = sincos(float(p.start + row) * freq, c);
        a = float4(a.xy * c - a.zw * s, a.zw * c + a.xy * s);
    }
    if constexpr (Q4) {
        if (!is_q) {
            auto packed = reinterpret_cast<device uint*>(staged) + row*80 + (head-HQ)*20;
            for (uint j = 0; j < 4; ++j) {
                kv_q4_pack(a[j], packed+j*5, lane);
                kv_q4_pack(v[kidx+lane+32*j], packed+40+j*5, lane);
            }
            return;
        }
    }
    device half* y = is_q ? qo + qidx : staged + row * KV + (head-HQ)*D;
    for (uint j = 0; j < 4; ++j) y[lane + 32*j] = half(a[j]);
    if (!is_q)
        for (uint j = 0; j < 4; ++j) y[HK*D + lane + 32*j] = half(v[kidx + lane + 32*j]);
}

#define QKV_KERNEL(NAME, Q4) \
 kernel void NAME(device const float* q, device const float* k, device const float* v, \
                  device half* qo, device half* staged, constant AttnArgs& p, \
                  uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
     qkv_write<Q4>(q,k,v,qo,staged,p,group,lane); \
 }
QKV_KERNEL(qk_norm_rope_kv_write, false)
QKV_KERNEL(qk_norm_kv_q4_write, true)

kernel void kv_commit(device const half4* staged, device half4* cache, constant AttnArgs& p,
                      uint row [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    uint pos = p.start + row;
    uint slot = p.window ? pos % p.window : pos;
    cache[slot * (KV/4) + i] = staged[row * (KV/4) + i];
}

inline device const half4* kv_at(device const half4* cache, device const half4* staged,
                                constant AttnArgs& p, uint pos, uint kv_head) {
    if (pos >= p.start) return staged + ((pos - p.start) * KV + kv_head * D) / 4;
    uint slot = p.window ? pos % p.window : pos;
    return cache + (slot * KV + kv_head * D) / 4;
}

template<bool Q4, bool Value>
inline float4 kv_load(device const half4* cache, device const half4* staged,
                      constant AttnArgs& p, uint pos, uint kvh, uint lane) {
    if constexpr (Q4) {
        auto base = reinterpret_cast<device const uint*>(pos >= p.start ? staged : cache);
        uint slot = pos >= p.start ? pos-p.start : pos;
        return kv_q4_read(base + slot*80, (kvh + (Value ? HK : 0))*(D/4) + lane);
    } else {
        return float4(kv_at(cache, staged, p, pos, kvh)[lane + (Value ? HK*D/4 : 0)]);
    }
}

// Four SIMD groups handle disjoint keys and reduce with an FP32 softmax.
// Keys are laid out by token and KV head; each lane loads four contiguous dims.
template<bool Q4>
inline void sdpa_partition(device const half4* q, device const half4* cache,
                           device const half4* staged, device float* partial, device float4* out,
                           constant AttnArgs& p, threadgroup float* maxima, threadgroup float* sums,
                           threadgroup float4* outputs, uint group, uint sg, uint lane) {
    uint query = group / p.parts, part = group % p.parts;
    uint pos = p.start + query / HQ, kvh = (query % HQ) / (HQ/HK);
    uint lo = p.window && pos + 1 > p.window ? pos + 1 - p.window : 0;
    // Partition relative to this query's own window. Chunk boundaries do not change the reduction order.
    uint first = lo + part * KEY_BLOCK + sg * 32;
    uint len = first > pos ? 0 : min(32u, pos + 1 - first);
    float4 qv = float4(q[query * (D/4) + lane]) * 0.08838834765f;
    float score = -INFINITY;
    for (uint j = 0; j < len; ++j) {
        float s = simd_sum(dot(qv, kv_load<Q4,false>(cache, staged, p, first+j, kvh, lane)));
        if (j == lane) score = s;
    }
    float m = simd_max(score);
    float prob = len ? exp(score - m) : 0.f;
    float sum = simd_sum(prob);
    float4 acc = 0;
    for (uint j = 0; j < len; ++j) {
        float w = simd_shuffle(prob, ushort(j));
        acc = fma(w, kv_load<Q4,true>(cache, staged, p, first+j, kvh, lane), acc);
    }
    if (!lane) { maxima[sg] = m; sums[sg] = sum; }
    outputs[sg*32 + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    float max_m = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    float total = 0;
    float4 value = 0;
    if (max_m != -INFINITY) {
        for (uint s = 0; s < 4; ++s) {
            float w = exp(maxima[s] - max_m);
            total += sums[s] * w;
            value = fma(w, outputs[s*32 + lane], value);
        }
    }
    if (p.parts == 1) {
        out[query * (D/4) + lane] = value / total;
    } else {
        device float* dst = partial + group * PART_FLOATS;
        reinterpret_cast<device float4*>(dst)[lane] = value;
        if (!lane) { dst[D] = max_m; dst[D+1] = total; }
    }
}

#define SDPA_KERNEL(NAME, Q4) \
kernel void NAME(device const half4* q, device const half4* cache, device const half4* staged, \
                 device float* partial, device float4* out, constant AttnArgs& p, \
                 uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float maxima[4], sums[4]; \
    threadgroup float4 outputs[128]; \
    sdpa_partition<Q4>(q, cache, staged, partial, out, p, maxima, sums, outputs, group, sg, lane); \
}
SDPA_KERNEL(gqa_sdpa_decode, false)
SDPA_KERNEL(gqa_sdpa_decode_q4, true)

// Four SIMD groups share a coalesced 64-key panel: two query tokens by two
// groups of eight heads, all for the same KV head. Mask each token separately.
constant uint PREFILL_KEYS = 64, KV_STRIDE = D + 8;
inline uint prefill_first(constant AttnArgs& p) {
    // Prefill checkpoints may split a target tile. Keep the same key partitions
    // as a cold tile at the same absolute positions.
    uint start = (p.block & 256) ? p.start & ~31u : p.start;
    return p.window && start + 1 > p.window ? start + 1 - p.window : 0;
}
template<bool Q4, bool Value>
inline void load_kv_panel(device const half4* cache, device const half4* staged,
                          constant AttnArgs& p, threadgroup half4* tile,
                          uint first, uint valid, uint kvh, uint sg, uint lane) {
    for (uint i = sg; i < PREFILL_KEYS; i += 4) {
        half4 x = 0;
        if (i < valid) x = half4(kv_load<Q4,Value>(cache,staged,p,first+i,kvh,lane));
        tile[i*(KV_STRIDE/4)+lane] = x;
    }
}
template<bool Q4>
inline void sdpa_prefill(device const half* q, device const half4* cache, device const half4* staged,
                         device float* partial, constant AttnArgs& p, threadgroup half4* tile,
                         uint group, uint sg, uint lane) {
    constexpr uint tiles = PREFILL_KEYS/8;
    uint part = group % p.parts, panel = group / p.parts;
    uint kvh = panel % HK, token = 2*(panel / HK) + sg/2, head = kvh*(HQ/HK) + (sg%2)*8;
    uint pos = p.start + token, first = prefill_first(p) + part*PREFILL_KEYS;
    uint end = p.start + min(2*(panel / HK)+2, p.count);
    if (first >= end) return;
    uint valid = min(PREFILL_KEYS, end-first);
    load_kv_panel<Q4,false>(cache,staged,p,tile,first,valid,kvh,sg,lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto keys = reinterpret_cast<threadgroup half*>(tile);
    uint row = (lane / 16) * 4 + (lane / 2) % 4;
    uint col = ((lane / 8) % 2) * 4 + (lane % 2) * 2;
    simdgroup_float8x8 scores[tiles];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < tiles; ++t) scores[t] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint d = 0; d < D; d += 8) {
        simdgroup_half8x8 qm;
        half2 x = token < p.count ? *reinterpret_cast<device const half2*>(q + ((token*HQ+head+row)*D + d+col)) : half2(0);
        qm.thread_elements()[0] = x[0]; qm.thread_elements()[1] = x[1];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < tiles; ++t) {
            simdgroup_half8x8 km;
            simdgroup_load(km, keys + 8*t*KV_STRIDE+d, KV_STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(scores[t], qm, km, scores[t]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    load_kv_panel<Q4,true>(cache,staged,p,tile,first,valid,kvh,sg,lane);
    float m = -INFINITY;
    uint lo = p.window && pos + 1 > p.window ? pos + 1 - p.window : 0;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < tiles; ++t) {
        uint key = first + t*8 + col;
        thread auto& e = scores[t].thread_elements();
        e[0] = key >= lo && key <= pos ? e[0]*0.08838834765f : -INFINITY;
        e[1] = key+1 >= lo && key+1 <= pos ? e[1]*0.08838834765f : -INFINITY;
        m = max(m,max(e[0], e[1]));
    }
    m = max(m,simd_shuffle_xor(m, 1));
    m = max(m,simd_shuffle_xor(m, 8));
    simdgroup_half8x8 prob[tiles];
    float sum = 0.f;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < tiles; ++t) {
        float2 w = exp(float2(scores[t].thread_elements()[0], scores[t].thread_elements()[1]) - (m == -INFINITY ? 0.f : m));
        sum += w[0] + w[1];
        prob[t].thread_elements()[0] = half(w[0]); prob[t].thread_elements()[1] = half(w[1]);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (token >= p.count || first > pos) return;
    uint query = token*HQ + head + row;
    device float* dst = partial + (query*p.parts+part)*PART_FLOATS;
    if (!col) { dst[D] = m; dst[D+1] = sum; }
    for (uint d = 0; d < D; d += 8) {
        auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < tiles; ++t) {
            simdgroup_half8x8 vm;
            simdgroup_load(vm, keys + 8*t*KV_STRIDE+d, KV_STRIDE);
            simdgroup_multiply_accumulate(acc, prob[t], vm, acc);
        }
        dst[d+col] = acc.thread_elements()[0]; dst[d+col+1] = acc.thread_elements()[1];
    }
}

#define PREFILL_KERNEL(NAME, Q4) \
 kernel void NAME(device const half* q, device const half4* cache, device const half4* staged, \
                  device float* partial, constant AttnArgs& p [[buffer(5)]], \
                  uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                  uint lane [[thread_index_in_simdgroup]]) { \
     threadgroup half4 tile[PREFILL_KEYS*(KV_STRIDE/4)]; \
     sdpa_prefill<Q4>(q,cache,staged,partial,p,tile,group,sg,lane); \
 }
PREFILL_KERNEL(gqa_sdpa_prefill, false)
PREFILL_KERNEL(gqa_sdpa_prefill_q4, true)

kernel void gqa_sdpa_finish(device const float* partial, device float4* out, constant AttnArgs& p,
                            uint query [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float* src = partial + query * p.parts * PART_FLOATS;
    uint length = p.start + query / HQ + 1;
    uint block = p.block & 255;
    if (block == PREFILL_KEYS) length -= prefill_first(p);
    else if (p.window) length = min(length, p.window);
    uint n = (length + block - 1) / block;
    float m = -INFINITY;
    for (uint i = lane; i < n; i += 32) m = max(m, src[i*PART_FLOATS + D]);
    m = simd_max(m);
    float sum = 0;
    float4 acc = 0;
    for (uint i = 0; i < n; ++i) {
        device const float* a = src + i*PART_FLOATS;
        float w = exp(a[D] - m);
        sum += w * a[D+1];
        acc = fma(w, reinterpret_cast<device const float4*>(a)[lane], acc);
    }
    out[query * (D/4) + lane] = acc / sum;
}
