#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint DF_HK = 8, DF_KV = 2*DF_HK*D, DF_WINDOW = 2048;
struct DraftArgs { uint start, count; };
struct DenseArgs { uint rows, outputs; };

// The checkpoint has no tok_norm/embedding scale. Borrow the raw target rows.
kernel void df_embed(device const uint* anchor, device const uint* w, device const half* scale,
                     device const half* offset, device float4* y,
                     uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint id = row ? 201818 : *anchor;
    for (uint i = tid; i < H/8; i += 256) {
        uint q = w[id*(H/8)+i], meta = id*(H/256)+i/32;
        float z = float(offset[meta]), s = float(scale[meta]);
        y[row*(H/4)+2*i] = (float4((uint4(q) >> uint4(0,4,8,12)) & 15u) + z)*s;
        y[row*(H/4)+2*i+1] = (float4((uint4(q) >> uint4(16,20,24,28)) & 15u) + z)*s;
    }
}

kernel void df_pack_taps(device const float4* x, device half4* y, uint i [[thread_position_in_grid]]) {
    y[i] = half4(x[i]);
}

// BF16 row-major weights, FP32 accumulator. Split-K over four SIMD groups.
kernel void df_dense(device const half* x, device const ushort2* w, device float* y,
                     constant DenseArgs& p, uint group [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint n = (group % (p.outputs/8))*8, m = group/(p.outputs/8)*8;
    uint row = (lane/16)*4 + (lane/2)%4, col = ((lane/8)%2)*4+(lane%2)*2;
    auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k = sg*8; k < H; k += 32) {
        simdgroup_half8x8 a, b;
        half2 weight = half2(as_type<float2>(uint2(w[((n+row)*H+k+col)/2]) << 16));
        a.thread_elements()[0] = weight.x; a.thread_elements()[1] = weight.y;
        b.thread_elements()[0] = m+col < p.rows ? x[(m+col)*H+k+row] : half(0);
        b.thread_elements()[1] = m+col+1 < p.rows ? x[(m+col+1)*H+k+row] : half(0);
        simdgroup_multiply_accumulate(acc,a,b,acc);
    }
    float2 v(acc.thread_elements()[0],acc.thread_elements()[1]);
    threadgroup float2 sums[128];
    sums[sg*32+lane] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        v = sums[lane]+sums[32+lane]+sums[64+lane]+sums[96+lane];
        if (m+col < p.rows) y[(m+col)*p.outputs+n+row] = v.x;
        if (m+col+1 < p.rows) y[(m+col+1)*p.outputs+n+row] = v.y;
    }
}

template<uint Side, typename In, typename Out>
inline void df_conv(device const In* x, device const float* dynamic, device const ushort4* base,
                    device Out* y, uint i) {
    uint row = i/(H/4), c = i%(H/4), g = c/4;
    uint at = (row*4+Side*2)*(H/16)+g;
    float4 v = float4(x[i])*(bf16_weight(base,Side*2*(H/4)+c)+dynamic[at]);
    if (row) v += float4(x[i-H/4])*(bf16_weight(base,(Side*2+1)*(H/4)+c)+dynamic[at+H/16]);
    y[i] = Out(v);
}
kernel void df_conv_in(device const half4* x, device const float* dynamic, device const ushort4* base,
                       device half4* y, uint i [[thread_position_in_grid]]) { df_conv<0>(x,dynamic,base,y,i); }
kernel void df_conv_out_add(device const float4* x, device const float* dynamic, device const ushort4* base,
                            device float4* residual, uint i [[thread_position_in_grid]]) {
    uint row = i/(H/4), c = i%(H/4), g = c/4, at = (row*4+2)*(H/16)+g;
    float4 v = x[i]*(bf16_weight(base,2*(H/4)+c)+dynamic[at]);
    if (row) v += x[i-H/4]*(bf16_weight(base,3*(H/4)+c)+dynamic[at+H/16]);
    residual[i] += v;
}

inline ushort df_bf16(float x) {
    uint u = as_type<uint>(x);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float4 df_rope(device const float* x, device const ushort* w, uint lane, uint pos) {
    float4 a(x[lane],x[lane+32],x[lane+64],x[lane+96]);
    float4 scale = as_type<float4>(uint4(w[lane],w[lane+32],w[lane+64],w[lane+96]) << 16);
    a *= rsqrt(simd_sum(dot(a,a))/D + 1e-5f)*scale;
    float2 freq = pow(float2(500000.f), -float2(lane,lane+32)/64.f);
    float2 c, s = sincos(float(pos)*freq,c);
    return float4(a.xy*c-a.zw*s,a.zw*c+a.xy*s);
}
kernel void df_q(device const float* x, device const ushort* w, device half* out, constant DraftArgs& p,
                 uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    auto v = df_rope(x+group*D,w,lane,p.start+group/HQ);
    for (uint j=0; j<4; ++j) out[group*D+lane+32*j] = half(v[j]);
}
template<bool Inject>
inline void df_store_kv(device const float* k, device const float* v, device const ushort* w,
                        device ushort* kv, constant DraftArgs& p, uint group, uint lane) {
    uint row = group/DF_HK, pos = p.start+row;
    uint slot = Inject ? pos%DF_WINDOW : row;
    auto a = df_rope(k+group*D,w,lane,pos);
    uint base = slot*DF_KV + (group%DF_HK)*D;
    for (uint j=0; j<4; ++j) {
        uint d = lane+32*j;
        kv[base+d] = df_bf16(a[j]);
        kv[base+DF_HK*D+d] = df_bf16(v[group*D+d]);
    }
}
#define DF_KV_KERNEL(NAME, INJECT) \
kernel void NAME(device const float* k, device const float* v, device const ushort* w, device ushort* kv, \
                 constant DraftArgs& p, uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    df_store_kv<INJECT>(k,v,w,kv,p,group,lane); \
}
DF_KV_KERNEL(df_inject_kv,true)
DF_KV_KERNEL(df_noise_kv,false)

// Eight noise rows per panel: each SIMD group serves two rows x four Q heads.
// Keys to the right of a query are visible; SWA imposes only the left bound.
template<bool Value>
inline void df_panel(device const ushort4* cache, device const ushort4* noise, constant DraftArgs& p,
                     threadgroup half4* tile, uint first, uint valid, uint head, uint sg, uint lane) {
    for (uint i=sg; i<PREFILL_KEYS; i+=4) {
        half4 x = 0;
        if (i<valid) {
            uint pos = first+i;
            auto src = pos < p.start ? cache+(pos%DF_WINDOW)*(DF_KV/4) : noise+(pos-p.start)*(DF_KV/4);
            x = half4(bf16_weight(src,(head+(Value ? DF_HK : 0))*(D/4)+lane));
        }
        tile[i*(KV_STRIDE/4)+lane] = x;
    }
}
inline uint df_first(uint pos) { return pos+1 > DF_WINDOW ? pos+1-DF_WINDOW : 0; }
kernel void df_attention(device const half* q, device const ushort4* cache, device const ushort4* noise,
                         device float* partial, constant DraftArgs& p,
                         uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint tiles = PREFILL_KEYS/8;
    uint first0 = df_first(p.start), length = p.start+p.count-first0;
    uint parts = (length+PREFILL_KEYS-1)/PREFILL_KEYS;
    uint part = group%parts, panel = group/parts, head = panel%DF_HK;
    uint token0 = 8*(panel/DF_HK)+2*sg, first = first0+part*PREFILL_KEYS;
    uint row = (lane/16)*4+(lane/2)%4, col = ((lane/8)%2)*4+(lane%2)*2;
    uint token = token0+row/4, query = token*HQ+head*4+row%4;
    uint valid = min(PREFILL_KEYS,length-part*PREFILL_KEYS), lo = df_first(p.start+token);
    threadgroup half4 tile[PREFILL_KEYS*(KV_STRIDE/4)];
    df_panel<false>(cache,noise,p,tile,first,valid,head,sg,lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto keys = reinterpret_cast<threadgroup half*>(tile);
    simdgroup_float8x8 scores[tiles];
    #pragma clang loop unroll(full)
    for (uint t=0; t<tiles; ++t) scores[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint d=0; d<D; d+=8) {
        simdgroup_half8x8 qm;
        half2 x = token < p.count ? *reinterpret_cast<device const half2*>(q+query*D+d+col) : half2(0);
        qm.thread_elements()[0]=x.x; qm.thread_elements()[1]=x.y;
        #pragma clang loop unroll(full)
        for (uint t=0; t<tiles; ++t) {
            simdgroup_half8x8 km;
            simdgroup_load(km,keys+8*t*KV_STRIDE+d,KV_STRIDE,ulong2(0),true);
            simdgroup_multiply_accumulate(scores[t],qm,km,scores[t]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    df_panel<true>(cache,noise,p,tile,first,valid,head,sg,lane);
    float m=-INFINITY;
    #pragma clang loop unroll(full)
    for (uint t=0; t<tiles; ++t) {
        uint i=t*8+col;
        thread auto& e=scores[t].thread_elements();
        e[0] = i<valid && first+i>=lo ? e[0]*0.08838834765f : -INFINITY;
        e[1] = i+1<valid && first+i+1>=lo ? e[1]*0.08838834765f : -INFINITY;
        m=max(m,max(e[0],e[1]));
    }
    m=max(m,simd_shuffle_xor(m,1)); m=max(m,simd_shuffle_xor(m,8));
    simdgroup_half8x8 prob[tiles];
    float sum=0;
    #pragma clang loop unroll(full)
    for (uint t=0; t<tiles; ++t) {
        float2 w=exp(float2(scores[t].thread_elements()[0],scores[t].thread_elements()[1])-(m == -INFINITY ? 0.f : m));
        sum+=w.x+w.y;
        prob[t].thread_elements()[0]=half(w.x); prob[t].thread_elements()[1]=half(w.y);
    }
    sum+=simd_shuffle_xor(sum,1); sum+=simd_shuffle_xor(sum,8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // All SIMD lanes must participate in MMA, including rows beyond p.count.
    if (!col && token<p.count) {
        auto dst=partial+(query*parts+part)*PART_FLOATS;
        dst[D]=m; dst[D+1]=sum;
    }
    for (uint d=0; d<D; d+=8) {
        auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
        #pragma clang loop unroll(full)
        for (uint t=0; t<tiles; ++t) {
            simdgroup_half8x8 vm;
            simdgroup_load(vm,keys+8*t*KV_STRIDE+d,KV_STRIDE);
            simdgroup_multiply_accumulate(acc,prob[t],vm,acc);
        }
        if (token<p.count) {
            auto dst=partial+(query*parts+part)*PART_FLOATS;
            dst[d+col]=acc.thread_elements()[0]; dst[d+col+1]=acc.thread_elements()[1];
        }
    }
}
kernel void df_attention_finish(device const float* partial, device half4* out, constant DraftArgs& p,
                                uint query [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint parts = (p.start+p.count-df_first(p.start)+PREFILL_KEYS-1)/PREFILL_KEYS;
    auto src=partial+query*parts*PART_FLOATS;
    float m=-INFINITY;
    for (uint i=lane; i<parts; i+=32) m=max(m,src[i*PART_FLOATS+D]);
    m=simd_max(m);
    float sum=0;
    float4 acc=0;
    for (uint i=0; i<parts; ++i) {
        auto a=src+i*PART_FLOATS;
        float w=exp(a[D]-m);
        sum+=w*a[D+1];
        acc=fma(w,reinterpret_cast<device const float4*>(a)[lane],acc);
    }
    out[query*(D/4)+lane]=half4(acc/sum);
}
