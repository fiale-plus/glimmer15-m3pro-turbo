#import <Foundation/Foundation.h>
#include "metal_ctx.h"
#include "model.h"
#include "scheduler.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace glimmer;
void check(bool pass,const char* why) { if(!pass) throw std::runtime_error(why); }
struct Args { unsigned start,count; };
struct Winner { float score; unsigned id; };
uint16_t bf16(float x) { return std::bit_cast<uint32_t>(x)>>16; }
void scheduler() {
    WidthController low;
    for(int i=0;i<96;++i) { check(low.choose()==8,"do not probe low acceptance"); low.observe(4,100); }
    WidthController c;
    for(int i=0;i<6;++i) { check(c.choose()==8,"initial width"); c.observe(6,100); }
    for(int i=0;i<2;++i) { check(c.choose()==16,"probe on high acceptance"); c.observe(9,148); } // +1.35%, below hysteresis
    for(int i=0;i<4;++i) { check(c.choose()==8,"probe cooldown"); c.observe(6,100); }
    for(int i=0;i<2;++i) { check(c.choose()==16,"retry on high acceptance"); c.observe(10,125); }
    check(c.choose()==16,"promote when throughput wins");
    for(int i=0; i<5 && c.choose()==16; ++i) c.observe(1,190);
    check(c.choose()==8,"fall back promptly when throughput drops");
}
void qat_kv(MetalCtx& gpu) {
    struct A { unsigned start,count,window,parts; float eps,theta,scale; unsigned block; };
    constexpr unsigned D=128, Q=32, KV=2, R=320;
    auto q=gpu.buffer(Q*D*4), k=gpu.buffer(KV*D*4), v=gpu.buffer(KV*D*4);
    auto qo=gpu.buffer(Q*D*2), staged=gpu.buffer(R), cache=gpu.buffer(2*R);
    auto out=gpu.buffer(Q*D*4), args=gpu.buffer(sizeof(A)), partial=gpu.buffer(Q*(D+4)*4);
    *static_cast<A*>(args.contents)={0,1,0,1,1.f,0.f,1.f,128};
    auto* values=static_cast<float*>(v.contents);
    for (unsigned g=0;g<8;++g) for (unsigned i=0;i<32;++i) {
        constexpr float cases[]={-.25f,1.625f,.0625f,.1875f,.3125f};
        values[g*32+i]=g%4==0 ? cases[i%5] : g%4==1 ? -1.f : g%4==2 ? 0.f : 3.f;
    }
    gpu.commit_residency();
    gpu.run(Dispatch{gpu.pipeline("qk_norm_kv_q4_write"),
                     {q.gpuAddress,k.gpuAddress,v.gpuAddress,qo.gpuAddress,staged.gpuAddress,args.gpuAddress},Q+KV,32,0});
    auto* packed=static_cast<const uint8_t*>(staged.contents);
    auto read_half=[](const uint8_t* src) { _Float16 x; std::memcpy(&x,src,2); return float(x); };
    for (unsigned g=0;g<16;++g) {
        float lo=0, hi=0;
        if (g>=8) {
            auto [l,h]=std::minmax_element(values+(g-8)*32,values+(g-7)*32);
            lo=*l; hi=*h;
        }
        float scale=float(_Float16(std::max((hi>lo ? hi-lo : std::abs(hi))/15.f,0x1p-24f)));
        float offset=float(_Float16(lo/scale));
        check(read_half(packed+20*g+16)==scale && read_half(packed+20*g+18)==offset,"QAT FP16 scale/offset");
        for (unsigned i=0;i<32;++i) {
            float x=g>=8 ? values[(g-8)*32+i] : 0;
            unsigned expected=unsigned(std::clamp(std::rint(x/scale-offset),0.f,15.f));
            check(((packed[20*g+i/2]>>(4*(i%2)))&15)==expected,"QAT exact RTNE nibbles");
        }
    }
    gpu.run(Dispatch{gpu.pipeline("kv_commit_q4"),{staged.gpuAddress,cache.gpuAddress,args.gpuAddress},1,96,0});
    check(std::memcmp(cache.contents,staged.contents,R)==0,"Q4 GPU commit");
    static_cast<A*>(args.contents)->start=1;
    std::memset(staged.contents,0,R); // staged token is zero; cache token should contribute half
    gpu.run(Dispatch{gpu.pipeline("gqa_sdpa_decode_q4"),
                     {qo.gpuAddress,cache.gpuAddress,staged.gpuAddress,0,out.gpuAddress,args.gpuAddress},Q,128,0});
    auto* actual=static_cast<const float*>(out.contents);
    packed=static_cast<const uint8_t*>(cache.contents)+160;
    auto compare = [&](bool prefill) {
        for (unsigned head=0;head<Q;++head) for (unsigned i=0;i<D;++i) {
            auto g=packed+20*(head/(Q/KV)*4+i/32);
            unsigned nibble=(g[i%32/2]>>(4*(i%2)))&15;
            float value=(nibble+read_half(g+18))*read_half(g+16);
            float expected=(prefill ? float(_Float16(value)) : value)*.5f;
            check(std::abs(actual[head*D+i]-expected)<1e-6f,"target Q4 attention cached/staged reads and GQA");
        }
    };
    compare(false);
    static_cast<A*>(args.contents)->block=64|256;
    const Dispatch prefill[] = {
        {gpu.pipeline("gqa_sdpa_prefill_q4"),{qo.gpuAddress,cache.gpuAddress,staged.gpuAddress,
                                               partial.gpuAddress,0,args.gpuAddress},KV,128,0},
        {gpu.pipeline("gqa_sdpa_finish"),{partial.gpuAddress,out.gpuAddress,args.gpuAddress},Q,32,0},
    };
    gpu.run(prefill);
    compare(true);
}
void attention(MetalCtx& gpu) {
    constexpr unsigned D=128, Q=32, KV=8, W=2048, M=2, parts=33;
    auto q=gpu.buffer(M*Q*D*2), ring=gpu.buffer(W*2*KV*D*2), noise=gpu.buffer(M*2*KV*D*2);
    auto scratch=gpu.buffer(M*Q*parts*(D+4)*4), out=gpu.buffer(M*Q*D*2), args=gpu.buffer(sizeof(Args));
    *static_cast<Args*>(args.contents)={W,M};
    auto* r=static_cast<uint16_t*>(ring.contents);
    auto* n=static_cast<uint16_t*>(noise.contents);
    for(unsigned head=0;head<KV;++head) for(unsigned i=0;i<D;++i) {
        r[(3*KV+head)*D+i]=bf16(256.f*(head+1)); // pos 1 is visible to row 0 only
        n[(3*KV+head)*D+i]=bf16(512.f*(head+1)); // future row is visible to both queries
    }
    gpu.commit_residency();
    const Dispatch commands[] = {
        {gpu.pipeline("df_attention"),{q.gpuAddress,ring.gpuAddress,noise.gpuAddress,scratch.gpuAddress,args.gpuAddress},KV*parts,128,0},
        {gpu.pipeline("df_attention_finish"),{scratch.gpuAddress,out.gpuAddress,args.gpuAddress},M*Q,32,0},
    };
    gpu.run(commands);
    const auto* actual=static_cast<const _Float16*>(out.contents);
    for(unsigned row=0;row<M;++row) for(unsigned head=0;head<Q;++head) for(unsigned i=0;i<D;++i) {
        float expected=(head/4+1)*(row ? 512.f/2048 : 768.f/2049);
        check(std::abs(float(actual[(row*Q+head)*D+i])-expected)<.003f,"non-causal attention, GQA or SWA mask");
    }
}
void positions(MetalCtx& gpu) {
    constexpr unsigned D=128, Q=32, KV=8, W=2048, M=3;
    auto q=gpu.buffer(M*Q*D*4), k=gpu.buffer(M*KV*D*4), v=gpu.buffer(M*KV*D*4);
    auto scale=gpu.buffer(D*2), args=gpu.buffer(sizeof(Args)), qo=gpu.buffer(M*Q*D*2);
    auto ring=gpu.buffer(W*2*KV*D*2), noise=gpu.buffer(M*2*KV*D*2);
    *static_cast<Args*>(args.contents)={W-1,M};
    std::fill_n(static_cast<uint16_t*>(scale.contents),D,bf16(1));
    for (unsigned h=0;h<M*Q;++h) static_cast<float*>(q.contents)[h*D]=1;
    for (unsigned h=0;h<M*KV;++h) {
        static_cast<float*>(k.contents)[h*D]=1;
        static_cast<float*>(v.contents)[h*D]=float(h/KV+1);
    }
    gpu.commit_residency();
    const Dispatch commands[] = {
        {gpu.pipeline("df_q"),{q.gpuAddress,scale.gpuAddress,qo.gpuAddress,args.gpuAddress},M*Q,32,0},
        {gpu.pipeline("df_inject_kv"),{k.gpuAddress,v.gpuAddress,scale.gpuAddress,ring.gpuAddress,args.gpuAddress},M*KV,32,0,false},
        {gpu.pipeline("df_noise_kv"),{k.gpuAddress,v.gpuAddress,scale.gpuAddress,noise.gpuAddress,args.gpuAddress},M*KV,32,0,false},
    };
    gpu.run(commands);
    const auto* queries=static_cast<const _Float16*>(qo.contents);
    const auto* cache=static_cast<const uint16_t*>(ring.contents);
    const auto* current=static_cast<const uint16_t*>(noise.contents);
    for (unsigned r=0;r<M;++r) {
        unsigned pos=W-1+r;
        float a=1/std::sqrt(1.f/D+1e-5f), c=a*std::cos(float(pos)), s=a*std::sin(float(pos));
        check(std::abs(float(queries[r*Q*D])-c)<.01f && std::abs(float(queries[r*Q*D+D/2])-s)<.01f,
              "noise query RoPE uses half split and absolute position");
        auto slot=cache+(pos%W)*2*KV*D;
        check(!std::memcmp(slot,current+r*2*KV*D,2*KV*D*2),"noise and injected KV position mismatch at wrap");
        const auto unbf=[](uint16_t bits) { return std::bit_cast<float>(uint32_t(bits)<<16); };
        check(std::abs(unbf(slot[0])-c)<.04f && std::abs(unbf(slot[D/2])-s)<.04f && slot[KV*D]==bf16(float(r+1)),
              "injected K uses absolute RoPE and V remains unrotated");
    }
}
void convolution(MetalCtx& gpu) {
    constexpr unsigned M=3, G=hidden/16, Outputs=4*G;
    auto x=gpu.buffer(M*hidden*2), raw=gpu.buffer(M*hidden*4), dyn=gpu.buffer(M*Outputs*4);
    auto weights=gpu.buffer(Outputs*hidden*2), base=gpu.buffer(4*hidden*2), args=gpu.buffer(sizeof(Args));
    auto y=gpu.buffer(M*hidden*2), residual=gpu.buffer(M*hidden*4);
    *static_cast<Args*>(args.contents)={M,Outputs};
    auto* hp=static_cast<_Float16*>(x.contents);
    auto* fp=static_cast<float*>(raw.contents);
    auto* w=static_cast<uint16_t*>(weights.contents);
    auto* b=static_cast<uint16_t*>(base.contents);
    for (unsigned r=0;r<M;++r) for(unsigned i=0;i<hidden;++i)
        hp[r*hidden+i]=fp[r*hidden+i]=float(int((i+r*3)%11)-5)/8;
    for (unsigned i=0;i<Outputs;++i) {
        w[i*hidden+(i*101)%hidden]=bf16(float(int(i%13)-6)/8);
        b[(i/G)*hidden+(i%G)*16]=bf16(0.5f);
    }
    gpu.commit_residency();
    const Dispatch commands[] = {
        {gpu.pipeline("df_dense"),{x.gpuAddress,weights.gpuAddress,dyn.gpuAddress,args.gpuAddress},Outputs/8,128,0},
        {gpu.pipeline("df_conv_in"),{x.gpuAddress,dyn.gpuAddress,base.gpuAddress,y.gpuAddress},M*hidden/128,32,0},
        {gpu.pipeline("df_conv_out_add"),{raw.gpuAddress,dyn.gpuAddress,base.gpuAddress,residual.gpuAddress},M*hidden/128,32,0},
    };
    gpu.run(commands);
    auto* input=static_cast<const _Float16*>(y.contents);
    auto* output=static_cast<const float*>(residual.contents);
    for(unsigned side=0;side<2;++side) for(unsigned r=0;r<M;++r) for(unsigned i=0;i<hidden;++i) {
        float value=0;
        for(unsigned tap=0;tap<2 && tap<=r;++tap) {
            unsigned j=(side*2+tap)*G+i/16;
            float w=float(int(j%13)-6)/8 * fp[r*hidden+(j*101)%hidden]+(i%16 ? 0.f : .5f);
            value+=w*fp[(r-tap)*hidden+i];
        }
        float actual=side ? output[r*hidden+i] : float(input[r*hidden+i]);
        check(std::abs(actual-value)<.0005f,"dynamic left-padded convolution");
    }
}
void selector(MetalCtx& gpu) {
    constexpr unsigned M=4, top=16, rank=256, groups=(vocab+1023)/1024;
    auto logits=gpu.buffer(M*vocab*4), a=gpu.buffer((M-1)*groups*top*8), b=gpu.buffer((M-1)*((groups+7)/8)*top*8);
    constexpr unsigned codes=2112;
    auto merge=gpu.buffer(3*64), prior=gpu.buffer(codes*rank*2), next=gpu.buffer(codes*rank*2), gate=gpu.buffer(M*rank*4);
    auto scores=gpu.buffer((M-1)*top*top*4), tokens=gpu.buffer((M-1)*4), args=gpu.buffer(sizeof(Args)), anchor=gpu.buffer(4);
    *static_cast<Args*>(args.contents)={0,M};
    *static_cast<unsigned*>(anchor.contents)=47; // deliberately not an ordinary row's top candidate
    auto* x=static_cast<float*>(logits.contents);
    std::fill_n(x,M*vocab,-1e5f);
    auto* p=static_cast<uint16_t*>(prior.contents);
    auto* s=static_cast<uint16_t*>(next.contents);
    for(unsigned i=0;i<codes;++i) { p[i*rank]=bf16(float(int(i%13)-6)); s[i*rank]=bf16(float(int(i%9)-4)); }
    auto* g=static_cast<float*>(gate.contents);
    for(unsigned row=1;row<M;++row) {
        // Put stronger candidates in the second half of a 1024-logit tile.
        // Four 32-lane SIMD groups must cover all eight local 128-logit shards.
        for(unsigned id=0;id<codes;++id) if (id%128<16)
            x[row*vocab+id]=float((id*53+row*19)%37)/32+(id%1024>=512 ? 2.f : 0.f);
        g[row*rank]=float(int(row)-2)*.75f+.25f;
    }
    gpu.commit_residency();
    std::vector<Dispatch> commands{{gpu.pipeline("df_top16"),{logits.gpuAddress,a.gpuAddress},(M-1)*groups,128,0}};
    uint64_t in=a.gpuAddress,out=b.gpuAddress;
    for(unsigned i=0,n=groups;n>1;++i) {
        static_cast<unsigned*>(merge.contents)[i*16]=n;
        n=(n+7)/8;
        commands.push_back({gpu.pipeline("df_merge_top16"),{in,out,merge.gpuAddress+i*64},(M-1)*n,128,0});
        std::swap(in,out);
    }
    commands.push_back({gpu.pipeline("df_lattice"),{in,gate.gpuAddress,prior.gpuAddress,next.gpuAddress,scores.gpuAddress,anchor.gpuAddress},(M-1)*top*top,32,0});
    commands.push_back({gpu.pipeline("df_walk"),{in,scores.gpuAddress,tokens.gpuAddress,args.gpuAddress},1,32,0});
    gpu.run(commands);
    const auto* selected=static_cast<const Winner*>((in==a.gpuAddress ? a : b).contents);
    const auto* generated=static_cast<const unsigned*>(tokens.contents);
    unsigned prev=47;
    for(unsigned row=1;row<M;++row) {
        std::vector<Winner> expected;
        for(unsigned id=0;id<vocab;++id) expected.push_back({x[row*vocab+id],id});
        std::partial_sort(expected.begin(),expected.begin()+top,expected.end(),[](auto l,auto r) {
            return l.score>r.score || (l.score==r.score && l.id<r.id);
        });
        float best=-std::numeric_limits<float>::infinity();
        unsigned token=0;
        for(unsigned j=0;j<top;++j) {
            auto c=expected[j], actual=selected[(row-1)*top+j];
            check(c.id==actual.id && c.score==actual.score,"top-16 extraction/merge");
            float w=c.score+float(int(prev%13)-6)*g[row*rank]*float(int(c.id%9)-4);
            if(w>best) { best=w; token=c.id; }
        }
        check(token==generated[row-1],"anchor-conditioned greedy lattice walk");
        prev=token;
    }
}
}
int main() {
    @autoreleasepool {
        try {
            scheduler();
            MetalCtx gpu{GLIMMER_FQ4,GLIMMER_NORM,GLIMMER_KVQ4,GLIMMER_ATTN,GLIMMER_DFLASH,GLIMMER_SELECT};
            qat_kv(gpu);
            attention(gpu);
            positions(gpu);
            convolution(gpu);
            selector(gpu);
            std::cout << "M2 kernel/controller tests passed\n";
        } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    }
}
