#include <metal_stdlib>
using namespace metal;

// [16 nibble bytes][FP16 scale][FP16 fractional offset], one SIMD group per 32 values.
inline void kv_q4_pack(float x, device uint* group, uint lane) {
    float lo = simd_min(x), hi = simd_max(x);
    float range = hi - lo;
    float span = range > 0.f ? range : abs(hi);
    half scale = half(max(precise::divide(span, 15.f), 0x1p-24f));
    half offset = half(precise::divide(lo, float(scale)));
    uint q = uint(clamp(rint(precise::divide(x, float(scale)) - float(offset)), 0.f, 15.f));
    uint first = (lane % 8) * 4;
    uint a = simd_shuffle(q, ushort(first));
    uint b = simd_shuffle(q, ushort(first + 1));
    uint c = simd_shuffle(q, ushort(first + 2));
    uint d = simd_shuffle(q, ushort(first + 3));
    uint n = a | (b << 4) | (c << 8) | (d << 12);
    uint other = simd_shuffle_xor(n, 1);
    if (lane < 8 && !(lane & 1)) group[lane/2] = n | (other << 16);
    if (!lane) group[4] = as_type<uint>(half2(scale, offset));
}

inline float4 kv_q4_read(device const uint* token, uint vec) {
    auto group = token + (vec / 8) * 5;
    uint bits = group[vec % 8 / 2] >> ((vec & 1) * 16);
    float4 q = float4((uint4(bits) >> uint4(0,4,8,12)) & 15);
    float2 params = float2(as_type<half2>(group[4]));
    return (q + params.y) * params.x;
}

kernel void kv_commit_q4(device const uint* staged, device uint* cache, constant uint& start,
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (lane < 80) cache[(start+row)*80+lane] = staged[row*80+lane];
}
