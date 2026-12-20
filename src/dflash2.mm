#include "dflash2.h"
#include "json_mini.h"
#include "model.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace glimmer {
namespace {
constexpr unsigned divup(unsigned n,unsigned d) { return (n+d-1)/d; }
constexpr unsigned layers_n=5, dk=1024, dyn=4*hidden/16, rank=256, top=16, mask=201818;
constexpr unsigned chunk=32, log_groups=divup(vocab,1024), kv_bytes=draft_window*4*dk;
struct Shape { unsigned n,k; };
struct NormArgs { float eps; unsigned count,row; };
struct Args { unsigned start,count; };
struct DenseArgs { unsigned rows,n; };
enum Proj { DQ, DK, DV, DO, DG, DU, DD, FC, HEAD, Total };
constexpr unsigned ns[] = {q_width,dk,dk,hidden,intermediate,intermediate,hidden,hidden,vocab};
constexpr unsigned ks[] = {hidden,hidden,hidden,q_width,hidden,hidden,intermediate,draft_tap_width,hidden};
constexpr const char* projection[] = {"self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj",
    "mlp.gate_proj","mlp.up_proj","mlp.down_proj"};
constexpr const char* suffix[] = {".weight_packed",".weight_scale",".weight_offset"};
constexpr const char* selector[] = {"candidate_selector.hidden_projection.weight","candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook"};
constexpr const char* types[] = {"attention_conv.","mlp_conv."};
constexpr const char* norm[] = {"input_layernorm.weight","post_attention_layernorm.weight","self_attn.q_norm.weight","self_attn.k_norm.weight"};
constexpr const char* conv[] = {"base_kernel","kernel_projection.weight"};
enum Kernel { Embed, Pack, RMS, Dense, ConvIn, ConvOut, Query, InjectKV, NoiseKV, SDPA, Finish, SwiGLU, Top, Merge, Lattice, Walk, Kernels };
constexpr const char* kernel_names[] = {"df_embed","df_pack_taps","rmsnorm_unshifted","df_dense","df_conv_in","df_conv_out_add",
    "df_q","df_inject_kv","df_noise_kv","df_attention","df_attention_finish","swiglu_f32_to_half","df_top16",
    "df_merge_top16","df_lattice","df_walk"};
struct Variant { unsigned nsg,width,bk,split,wide; };
constexpr Variant variants[4][Total] = {
    {{2,1,1,0,0},{4,1,1,0,0},{4,1,1,0,0},{4,1,1,0,0},{8,1,1,0,0},{8,1,1,0,0},{2,1,0,0,0},{2,1,0,0,0},{8,2,1,0,0}},
    {{8,16,32,1,1},{8,16,32,1,1},{8,16,32,1,1},{8,32,32,1,1},{8,32,32,1,1},{8,32,32,1,1},{8,16,32,1,1},{8,16,32,1,1},{4,32,32,1,1}},
    {{8,16,32,1,1},{8,16,32,1,1},{8,16,32,1,1},{8,32,32,1,1},{8,32,32,1,1},{8,32,32,1,1},{8,32,32,1,1},{8,32,32,1,1},{8,32,32,1,1}},
    {{8,8,32,1,1},{8,8,32,1,1},{8,8,32,1,1},{8,8,32,1,1},{8,16,32,1,1},{8,16,32,1,1},{8,8,32,1,1},{8,8,32,1,1},{8,32,32,1,1}}
};
unsigned mode(unsigned rows) { return rows == 1 ? 0 : rows <= 8 ? 1 : rows <= 16 ? 2 : 3; }
std::string prefix(unsigned i) { return "layers."+std::to_string(i)+"."; }
void validate(const std::string& dir) {
    std::ifstream f(dir+"/config.json");
    if (!f) throw std::runtime_error("cannot read assistant config: "+dir);
    const auto c=jm::parse(std::string((std::istreambuf_iterator<char>(f)),{}));
    const auto& d=c.get("dflash_config");
    const auto is=[](const auto& obj,const char* key,unsigned value) {
        if (obj.get(key).as_int()!=value) throw std::runtime_error(std::string("unsupported assistant parameter: ")+key);
    };
    is(c,"hidden_size",hidden); is(c,"intermediate_size",intermediate); is(c,"num_hidden_layers",layers_n);
    is(c,"head_dim",head_dim); is(c,"vocab_size",vocab); is(c,"num_attention_heads",q_heads);
    is(c,"num_key_value_heads",8); is(c,"num_target_layers",layer_count); is(c,"sliding_window",draft_window);
    is(d,"mask_token_id",mask); is(d,"block_size",draft_block_max); is(d,"conv_kernel_size",2);
    is(d,"conv_group_size",16); is(d,"selector_rank",rank); is(d,"selector_top_k",top);
    if (c.get("architectures").at(0).as_str()!="DFlash2DraftModel" || c.get("is_causal").as_bool() ||
        c.get("attention_bias").as_bool() || !c.get("use_sliding_window").as_bool() ||
        c.get("hidden_act").as_str()!="silu" || c.get("rms_norm_eps").as_double()!=1e-5 ||
        c.get("rope_parameters").get("rope_theta").as_double()!=500000 ||
        c.get("rope_parameters").get("rope_type").as_str()!="default") throw std::runtime_error("unsupported assistant graph");
    for (unsigned i=0;i<layers_n;++i)
        if (d.get("target_layer_ids").at(i).as_int()!=tap_layers[i] || c.get("layer_types").at(i).as_str()!="sliding_attention")
            throw std::runtime_error("unexpected assistant tap or attention pattern");
}
}

struct DFlash2::Impl {
    struct Layer {
        std::array<PackedGPU,7> proj;
        std::array<uint64_t,4> norm;
        uint64_t conv[2][2];
    };
    Safetensors& storage;
    MetalCtx& gpu;
    id<MTLBuffer> workspace, cache;
    std::array<Layer,layers_n> layers;
    PackedGPU embed,head,fc;
    uint64_t context_norm, final_norm, projection_w, prev, next;
    std::array<id<MTLComputePipelineState>,Kernels> pso;
    id<MTLComputePipelineState> transpose_pso;
    std::array<std::array<id<MTLComputePipelineState>,Total>,4> mat;
    std::vector<Dispatch> commands;
    unsigned context=0;
    size_t bytes=0;
    size_t alloc(size_t n) { bytes=(bytes+63)&~size_t(63); return std::exchange(bytes,bytes+n); }
    const size_t ctx_arg=alloc(sizeof(Args)), draft_arg=alloc(sizeof(Args)),
        ctx_norm_arg=alloc(sizeof(NormArgs)), draft_norm_arg=alloc(sizeof(NormArgs)),
        conv_arg=alloc(sizeof(DenseArgs)), selector_arg=alloc(sizeof(DenseArgs)), anchor=alloc(4),
        merge_args=alloc(3*64), shapes=alloc(Total*64), tap_half=alloc(chunk*draft_tap_width*2),
        residual=alloc(draft_block_max*hidden*4), temp=alloc(chunk*hidden*4),
        activation=alloc(chunk*intermediate*2), transposed=alloc(chunk*draft_tap_width*2),
        conv_out=alloc(draft_block_max*hidden*2), dynamic=alloc(draft_block_max*dyn*4),
        q=alloc(draft_block_max*q_width*4), qo=alloc(draft_block_max*q_width*2),
        k=alloc(chunk*dk*4), v=alloc(chunk*dk*4), noise=alloc(draft_block_max*4*dk),
        partial=alloc(draft_block_max*q_heads*divup(draft_window+draft_block_max-1,64)*132*4),
        attn=alloc(draft_block_max*q_width*2), gate=alloc(draft_block_max*intermediate*4),
        up=alloc(draft_block_max*intermediate*4), logits=alloc(draft_block_max*vocab*4),
        select_a=alloc((draft_block_max-1)*log_groups*top*8), select_b=alloc((draft_block_max-1)*divup(log_groups,8)*top*8),
        select_gate=alloc(draft_block_max*rank*4), scores=alloc((draft_block_max-1)*top*top*4), tokens=alloc(draft_block_max*4);
    uint64_t at(size_t offset) const { return workspace.gpuAddress+offset; }
    void* cpu(size_t offset) const { return static_cast<char*>(workspace.contents)+offset; }
    template<class T> void put(size_t offset,const T& v) { std::memcpy(cpu(offset),&v,sizeof(v)); }
    uint64_t weight(const std::string& key,const char* dtype,std::vector<int64_t> shape) {
        const auto& t=storage.at(key);
        size_t bytes=std::string_view(dtype)=="U8" ? 1 : 2;
        for (auto d:shape) bytes*=d;
        if (t.dtype!=dtype || t.shape!=shape || t.bytes!=bytes) throw std::runtime_error("unexpected assistant tensor: "+key);
        return gpu.wrap(t.data,t.bytes).address;
    }
    PackedGPU packed(const std::string& key,Proj p) {
        unsigned n=ns[p],k=ks[p];
        return {{weight(key+suffix[0],"U8",{n,k/2}),weight(key+suffix[1],"F16",{n,k/256}),
                 weight(key+suffix[2],"F16",{n,k/256})},at(shapes+p*64)};
    }
    Impl(MetalCtx& gpu_, Safetensors& store, const std::string& dir,PackedGPU emb,PackedGPU lm) :
        storage(store),gpu(gpu_),embed(emb),head(lm) {
        validate(dir);
        std::vector<std::string> names={"hidden_norm.weight","norm.weight",selector[0],selector[1],selector[2]};
        const auto add=[&](const std::string& p){for(auto s:suffix) names.push_back(p+s);};
        add("fc");
        for(unsigned i=0;i<layers_n;++i) {
            auto pre=prefix(i);
            for(auto p:projection) add(pre+p);
            for(auto n:norm) names.push_back(pre+n);
            for(auto t:types) for(auto c:conv) names.push_back(pre+t+c);
        }
        storage.open(dir,names,true);
        workspace=gpu.buffer(bytes); cache=gpu.buffer(layers_n*kv_bytes);
        for(unsigned p=0;p<Total;++p) put(shapes+p*64,Shape{ns[p],ks[p]});
        fc=packed("fc",FC);
        context_norm=weight("hidden_norm.weight","BF16",{hidden}); final_norm=weight("norm.weight","BF16",{hidden});
        projection_w=weight(selector[0],"BF16",{rank,hidden});
        prev=weight(selector[1],"BF16",{vocab,rank}); next=weight(selector[2],"BF16",{vocab,rank});
        for(unsigned i=0;i<layers_n;++i) {
            auto pre=prefix(i); auto& l=layers[i];
            for(unsigned p=0;p<7;++p) l.proj[p]=packed(pre+projection[p],Proj(p));
            for(unsigned n=0;n<4;++n) l.norm[n]=weight(pre+norm[n],"BF16",{n<2 ? hidden : head_dim});
            for(unsigned t=0;t<2;++t) {
                l.conv[t][0]=weight(pre+types[t]+conv[0],"BF16",{2,2,hidden});
                l.conv[t][1]=weight(pre+types[t]+conv[1],"BF16",{dyn,hidden});
            }
        }
        for(unsigned i=0;i<Kernels;++i) pso[i]=gpu.pipeline(kernel_names[i]);
        transpose_pso=gpu.pipeline("transpose_activation32");
        for(unsigned m=0;m<4;++m) for(unsigned p=0;p<Total;++p) {
            auto [nsg,w,bk,s,wide]=variants[m][p];
            mat[m][p]=m==0 ? gpu.pipeline("fq4_mv1",{nsg,w,bk}) :
                gpu.pipeline(m==1 ? "fq4_mm8" : m==2 ? "fq4_mm16" : "fq4_mm32_xt",{nsg,w,bk,s,wide});
        }
        commands.reserve(128);
    }
    void emit(Kernel k,std::array<uint64_t,6> b,unsigned groups,unsigned threads,bool barrier=true) {
        commands.push_back({pso[k],b,groups,threads,0,barrier});
    }
    size_t input_layout(unsigned m,Proj p,const PackedGPU& w,size_t x) {
        if(m!=3) return x;
        // Injection can contain 17..32 rows. Inactive rows are never committed.
        commands.push_back({transpose_pso,{at(x),at(transposed),w.shape},ks[p]/16,128,0,true});
        return transposed;
    }
    void linear(unsigned m,Proj p,const PackedGPU& w,size_t x,size_t y,bool barrier=true) {
        auto v=variants[m][p];
        unsigned rows=m==3 ? 4 : m;
        commands.push_back({mat[m][p],{at(x),w.ptr[0],w.ptr[1],w.ptr[2],at(y),w.shape},
            divup(ns[p],v.split ? v.width : v.nsg*v.width),v.nsg*32,v.split ? v.nsg*64*4*rows : 0,barrier});
    }
    void inject(uint64_t taps,unsigned count,bool stable) {
        const unsigned m=stable ? 3 : mode(count);
        put(ctx_arg,Args{context,count}); put(ctx_norm_arg,NormArgs{1e-5f,count,0});
        emit(Pack,{taps,at(tap_half)},count*draft_tap_width/(4*32),32);
        linear(m,FC,fc,input_layout(m,FC,fc,tap_half),temp);
        emit(RMS,{at(temp),context_norm,at(activation),at(ctx_norm_arg)},count,256);
        const size_t x=input_layout(m,DK,layers[0].proj[DK],activation);
        for(unsigned i=0;i<layers_n;++i) {
            const auto& l=layers[i];
            linear(m,DK,l.proj[DK],x,k); linear(m,DV,l.proj[DV],x,v,false);
            emit(InjectKV,{at(k),at(v),l.norm[3],cache.gpuAddress+i*kv_bytes,at(ctx_arg)},count*8,32);
        }
    }
    void draft(unsigned start,unsigned id,unsigned width) {
        const unsigned m=mode(width), pairs=width-1;
        put(anchor,id); put(draft_arg,Args{start,width}); put(draft_norm_arg,NormArgs{1e-5f,width,0});
        put(conv_arg,DenseArgs{width,dyn}); put(selector_arg,DenseArgs{width,rank});
        emit(Embed,{at(anchor),embed.ptr[0],embed.ptr[1],embed.ptr[2],at(residual)},width,256);
        const auto apply_conv=[&](const Layer& l,unsigned t) {
            emit(RMS,{at(residual),l.norm[t],at(activation),at(draft_norm_arg)},width,256);
            emit(Dense,{at(activation),l.conv[t][1],at(dynamic),at(conv_arg)},divup(width,8)*(dyn/8),128);
            emit(ConvIn,{at(activation),at(dynamic),l.conv[t][0],at(conv_out)},width*hidden/(4*32),32);
        };
        const auto conv_add=[&](const Layer& l,unsigned t) {
            emit(ConvOut,{at(temp),at(dynamic),l.conv[t][0],at(residual)},width*hidden/(4*32),32);
        };
        for(unsigned i=0;i<layers_n;++i) {
            const auto& l=layers[i];
            apply_conv(l,0);
            linear(m,DQ,l.proj[DQ],conv_out,q);
            linear(m,DK,l.proj[DK],conv_out,k,false); linear(m,DV,l.proj[DV],conv_out,v,false);
            emit(Query,{at(q),l.norm[2],at(qo),at(draft_arg)},width*q_heads,32);
            emit(NoiseKV,{at(k),at(v),l.norm[3],at(noise),at(draft_arg)},width*8,32,false);
            unsigned parts=divup(std::min(start,draft_window-1)+width,64);
            emit(SDPA,{at(qo),cache.gpuAddress+i*kv_bytes,at(noise),at(partial),at(draft_arg)},divup(width,8)*8*parts,128);
            emit(Finish,{at(partial),at(attn),at(draft_arg)},width*q_heads,32);
            linear(m,DO,l.proj[DO],attn,temp); conv_add(l,0);
            apply_conv(l,1);
            linear(m,DG,l.proj[DG],conv_out,gate); linear(m,DU,l.proj[DU],conv_out,up,false);
            emit(SwiGLU,{at(gate),at(up),at(activation),at(draft_norm_arg)},divup(width*intermediate,4*128),128);
            linear(m,DD,l.proj[DD],activation,temp); conv_add(l,1);
        }
        emit(RMS,{at(residual),final_norm,at(activation),at(draft_norm_arg)},width,256);
        linear(m,HEAD,head,activation,logits);
        emit(Dense,{at(activation),projection_w,at(select_gate),at(selector_arg)},divup(width,8)*(rank/8),128,false);
        emit(Top,{at(logits),at(select_a)},pairs*log_groups,128);
        auto in=select_a,out=select_b;
        unsigned groups=log_groups;
        for(unsigned i=0;groups>1;++i) {
            put(merge_args+i*64,groups); groups=divup(groups,8);
            emit(Merge,{at(in),at(out),at(merge_args+i*64)},pairs*groups,128);
            std::swap(in,out);
        }
        emit(Lattice,{at(in),at(select_gate),prev,next,at(scores),at(anchor)},pairs*top*top,32);
        emit(Walk,{at(in),at(scores),at(tokens),at(draft_arg)},1,32);
    }
};
DFlash2::DFlash2(MetalCtx& gpu, Safetensors& store, const std::string& dir,PackedGPU embed,PackedGPU head) :
    impl_(std::make_unique<Impl>(gpu,store,dir,embed,head)) {}
DFlash2::~DFlash2()=default;
void DFlash2::reset() { impl_->context=0; }
unsigned DFlash2::context_len() const { return impl_->context; }
size_t DFlash2::snapshot_bytes(unsigned len) { return size_t(layers_n)*dk*4*std::min(len,draft_window); }
void DFlash2::save(std::span<uint8_t> data) const {
    if (data.size() != snapshot_bytes(impl_->context)) throw std::invalid_argument("wrong assistant snapshot size");
    const auto* base = static_cast<const uint8_t*>(impl_->cache.contents);
    size_t bytes = data.size()/layers_n;
    for (unsigned l=0; l<layers_n; ++l) std::memcpy(data.data()+l*bytes,base+l*kv_bytes,bytes);
}
void DFlash2::load(unsigned len, std::span<const uint8_t> data) {
    if (data.size() != snapshot_bytes(len)) throw std::invalid_argument("invalid assistant snapshot");
    auto* base = static_cast<uint8_t*>(impl_->cache.contents);
    size_t bytes = data.size()/layers_n;
    for (unsigned l=0; l<layers_n; ++l) std::memcpy(base+l*kv_bytes,data.data()+l*bytes,bytes);
    impl_->context = len;
}
DraftResult DFlash2::run(uint64_t taps,unsigned count,unsigned anchor,unsigned width,bool stable) {
    if(count>chunk || width>draft_block_max || width==1 || (!count && !width) || (width && anchor>=vocab))
        throw std::invalid_argument("invalid DFlash2 submission");
    auto& d=*impl_;
    d.commands.clear();
    if(count) d.inject(taps,count,stable);
    if(width) d.draft(d.context+count,anchor,width);
    auto t=d.gpu.run(d.commands);
    d.context+=count;
    if(!width) return {{},t.gpu_ms};
    const auto* ids=static_cast<const uint32_t*>(d.cpu(d.tokens));
    return {{ids,ids+width-1},t.gpu_ms};
}
} // namespace glimmer
