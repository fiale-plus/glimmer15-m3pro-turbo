#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint NSG [[function_constant(0)]];
constant uint Width [[function_constant(1)]]; // GEMV rows/SIMD, or MMA BN
constant uint BK [[function_constant(2)]];
constant uint Split [[function_constant(3)]];
constant uint Wide [[function_constant(4)]];
struct Shape { uint N, K; };

kernel void fq4_mv1(device const half4* x [[buffer(0)]],
                    device const uint* w [[buffer(1)]],
                    device const half* scale [[buffer(2)]],
                    device const half* offset [[buffer(3)]],
                    device float* y [[buffer(4)]],
                    constant Shape& p [[buffer(5)]],
                    uint tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint n = (tg * NSG + sg) * Width;
    if (n >= p.N) return;
    const uint groups = p.K >> 8;
    float4 a[2] = {0, 0}, b[2] = {0, 0};
    for (uint start = 0; start < groups; start += BK ? 32 : groups) {
        float ss[2], zz[2];
        if (BK) {
            // Gather up to 32 adjacent metadata pairs once, then broadcast each pair
            // to all lanes working on that gs=256 group.
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Width; ++r) {
                const uint meta = (n + r) * groups + start + lane;
                ss[r] = start + lane < groups ? float(scale[meta]) : 0;
                zz[r] = start + lane < groups ? float(offset[meta]) : 0;
            }
        }
        for (uint g = start; g < (BK ? min(start + 32, groups) : groups); ++g) {
            const uint i = g * 32 + lane;
            const float4 x0 = float4(x[i * 2]), x1 = float4(x[i * 2 + 1]);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Width; ++r) {
                const uint row = n + r;
                const uint q = w[row * (p.K / 8) + i];
                // Exactly one metadata pair per output row and quantization group.
                const uint meta = row * groups + g;
                const float s = BK ? simd_shuffle(ss[r], ushort(g - start)) :
                                    simd_broadcast(lane == 0 ? float(scale[meta]) : 0.0f, 0);
                const float z = BK ? simd_shuffle(zz[r], ushort(g - start)) :
                                    simd_broadcast(lane == 0 ? float(offset[meta]) : 0.0f, 0);
                const float4 lo = float4((uint4(q) >> uint4(0, 4, 8, 12)) & 15u);
                const float4 hi = float4((uint4(q) >> uint4(16, 20, 24, 28)) & 15u);
                a[r] = fma((lo + z) * s, x0, a[r]);
                b[r] = fma((hi + z) * s, x1, b[r]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Width; ++r) {
        const float total = simd_sum(dot(a[r] + b[r], float4(1)));
        if (lane == 0) y[n + r] = total;
    }
}

// Native 8x8 register element coordinates on the 32-lane Apple SIMD group.
// Compute transposed tiles W[N,K] * X^T[K,M] so a lane's two W values
// come from the same packed byte. Only the final store transposes back.
template <uint M, bool Transposed = false>
inline void fq4_mma(device const half* x, device const uchar* w,
                    device const half* scale, device const half* offset,
                    device float* y, constant Shape& p, threadgroup float* scratch,
                    uint tg, uint sg, uint lane) {
    constexpr uint RT = (M + 7) / 8;
    const uint row = (lane / 16) * 4 + (lane / 2) % 4;
    const uint col = ((lane / 8) % 2) * 4 + (lane % 2) * 2;
    const uint tiles = Width / 8;
    const uint first = Split ? tg * Width : (tg * NSG + sg) * Width;
    if (first >= p.N) return;
    simdgroup_float8x8 acc[4][RT];
    #pragma clang loop unroll(full)
    for (uint n = 0; n < tiles; ++n)
        for (uint r = 0; r < RT; ++r)
            acc[n][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    const uint stride = Split ? NSG * BK : BK;
    const uint group_span = max(stride, 256u);
    // Reuse metadata across all BK steps of the same gs=256 group.
    for (uint base = Split ? sg * BK : 0; base < p.K; base += group_span) {
        float s[4], z[4];
        #pragma clang loop unroll(full)
        for (uint n = 0; n < tiles; ++n) {
            const uint ni = first + n * 8 + row;
            const uint meta = ni * (p.K >> 8) + (base >> 8);
            s[n] = float(scale[meta]);
            z[n] = float(offset[meta]);
        }
        const uint unroll_k = Wide ? 32 : 8;
        for (uint d = 0; d < group_span / stride * (BK / unroll_k); ++d) {
            const uint k0 = base + (d / (BK / unroll_k)) * stride + (d % (BK / unroll_k)) * unroll_k;
            uint4 packed[4];
            if (Wide) {
                // Load 32 contiguous weights per row in one vector; lane pairs
                // select their byte in registers with no cross-lane shuffle.
                device const packed_uint4* vec = reinterpret_cast<device const packed_uint4*>(w);
                #pragma clang loop unroll(full)
                for (uint n = 0; n < tiles; ++n)
                    packed[n] = uint4(vec[((first + n * 8 + row) * p.K + k0) / 32]);
            }
            #pragma clang loop unroll(full)
            for (uint step = 0; step < unroll_k / 8; ++step) {
                const uint k = k0 + step * 8;
                simdgroup_half8x8 xf[RT];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < RT; ++r) {
                    const uint m = r * 8 + col;
                    half2 xx(0);
                    if (m < M) {
                        if (Transposed) xx = reinterpret_cast<device const half2*>(x)[((k+row)*M+m)/2];
                        else xx = half2(x[m * p.K + k + row], x[(m + 1) * p.K + k + row]);
                    }
                    xf[r].thread_elements()[0] = xx[0];
                    xf[r].thread_elements()[1] = xx[1];
                }
                #pragma clang loop unroll(full)
                for (uint n = 0; n < tiles; ++n) {
                    const uint ni = first + n * 8 + row;
                    // Host checks N is divisible by BN: no partial output panel.
                    const uint q = Wide ? (packed[n][step] >> (col * 4)) & 255u : w[(ni * p.K + k + col) / 2];
                    const half2 v = half2((float2(q & 15, q >> 4) + z[n]) * s[n]);
                    simdgroup_half8x8 wf;
                    wf.thread_elements()[0] = v[0];
                    wf.thread_elements()[1] = v[1];
                    for (uint r = 0; r < RT; ++r)
                        simdgroup_multiply_accumulate(acc[n][r], wf, xf[r], acc[n][r]);
                }
            }
        }
    }
    // K-split uses one tile at a time: NSG * RT * 64 floats (up to 8 KiB for M=32).
    #pragma clang loop unroll(full)
    for (uint n = 0; n < tiles; ++n) {
        if (Split) {
            for (uint r = 0; r < RT; ++r) {
                const uint i = ((sg * RT + r) * 32 + lane) * 2;
                scratch[i] = acc[n][r].thread_elements()[0];
                scratch[i + 1] = acc[n][r].thread_elements()[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!Split || sg < RT) {
            for (uint r = 0; r < RT; ++r) {
                if (Split && sg != r) continue;
                const uint m = r * 8 + col, ni = first + n * 8 + row;
                if (m >= M) continue;
                float2 out;
                if (Split) {
                    out = 0;
                    for (uint sgi = 0; sgi < NSG; ++sgi) {
                        const uint i = ((sgi * RT + r) * 32 + lane) * 2;
                        out += float2(scratch[i], scratch[i + 1]);
                    }
                } else {
                    out = float2(acc[n][r].thread_elements()[0], acc[n][r].thread_elements()[1]);
                }
                y[m * p.N + ni] = out[0];
                y[(m + 1) * p.N + ni] = out[1];
            }
        }
        if (Split && n + 1 < tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define MATRIX_KERNEL(M) \
kernel void fq4_mm##M(device const half* x [[buffer(0)]], \
                      device const uchar* w [[buffer(1)]], \
                      device const half* scale [[buffer(2)]], \
                      device const half* offset [[buffer(3)]], \
                      device float* y [[buffer(4)]], \
                      constant Shape& p [[buffer(5)]], \
                      threadgroup float* scratch [[threadgroup(0)]], \
                      uint tg [[threadgroup_position_in_grid]], \
                      ushort sg [[simdgroup_index_in_threadgroup]], \
                      ushort lane [[thread_index_in_simdgroup]]) { \
    fq4_mma<M>(x, w, scale, offset, y, p, scratch, tg, sg, lane); \
}
MATRIX_KERNEL(8)
MATRIX_KERNEL(12)
MATRIX_KERNEL(16)

kernel void fq4_mm32_xt(device const half* x, device const uchar* w,
                         device const half* scale, device const half* offset,
                         device float* y, constant Shape& p, threadgroup float* scratch [[threadgroup(0)]],
                         uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    fq4_mma<32,true>(x,w,scale,offset,y,p,scratch,tg,sg,lane);
}

// Touch every 64B of a disjoint 60 MiB real weight range. Run and wait
// outside the timed dispatch, including for the single, unique lm_head.
kernel void evict(device const uint* src [[buffer(0)]],
                  device uint* dst [[buffer(1)]], uint tid [[thread_position_in_grid]],
                  uint stride [[threads_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint acc = 0;
    for (uint i = tid; i < (60u << 14); i += stride) acc += src[i * 16];
    acc = simd_sum(acc);
    if (lane == 0) dst[tid / 32] = acc;
}
