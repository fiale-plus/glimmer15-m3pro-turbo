#include "engine.h"
#include "dflash2.h"
#include "kv_cache.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <future>
#include <stdexcept>

namespace glimmer {
namespace {
constexpr unsigned divup(unsigned n, unsigned d) { return (n+d-1)/d; }
constexpr unsigned stable_panel_flag = 256;
constexpr unsigned decode_block = 128, prefill_block = 64, part_floats = 132;
struct Shape { unsigned n, k; };
struct NormArgs { float eps; unsigned count, row; };
struct AttnArgs { unsigned start, count, window, parts; float eps, theta, scale; unsigned block; };
struct LogitArgs { float multiplier, cap; };
using WeightGPU = PackedGPU;
constexpr size_t verify_layer_stride = draft_block_max * 2 * kv_width * sizeof(uint16_t);
struct LayerGPU {
    std::array<WeightGPU,ProjectionCount> proj;
    std::array<uint64_t,NormCount> norm;
};
enum Geometry { FFNWide, FFNDown, AttnWide, AttnKV, AttnOut, Head, ShapeCount };
constexpr Geometry geometry[] = {AttnWide, AttnKV, AttnKV, AttnWide, AttnOut, FFNWide, FFNWide, FFNDown};
// M=1/8/16 per-shape winners from results/m0_gate.json; M=32 is tuned for
// the transposed activation tile. Final-token logits always use GEMV.
struct Variant { unsigned nsg, width, bk, split, wide; };
constexpr Variant winners[4][ShapeCount] = {
    {{8,1,1,0,0},{2,1,0,0,0},{2,1,1,0,0},{8,1,1,0,0},{4,1,1,0,0},{8,2,1,0,0}},
    {{8,32,32,1,1},{8,16,32,1,1},{8,16,32,1,1},{8,16,32,1,0},{8,32,32,1,1},{4,32,32,1,1}},
    {{8,32,32,1,1},{8,32,32,1,1},{8,16,32,1,1},{8,16,32,1,1},{8,32,32,1,1},{8,32,32,1,1}},
    {{8,16,32,1,1},{8,8,32,1,1},{8,8,32,1,1},{8,8,32,1,1},{8,8,32,1,1},{8,32,32,1,1}}
};
enum Kernel { Embed, Shift, Unshift, PostAdd, SwiGLU, AttnGateMul, QKV, KVCommit,
              QKVQ4, KVCommitQ4, DecodeQ4, PrefillQ4, DecodeAttn, PrefillAttn, FinishAttn, Transform, Argmax, Capture32, Capture16, Transpose, CaptureTap, KernelCount };
constexpr const char* kernel_names[] = {"fq4_embed_rmsnorm", "rmsnorm_shifted", "rmsnorm_unshifted",
    "rmsnorm_shifted_residual_add", "swiglu_f32_to_half", "attn_gate_mul_f32_to_half",
    "qk_norm_rope_kv_write", "kv_commit", "qk_norm_kv_q4_write", "kv_commit_q4", "gqa_sdpa_decode_q4", "gqa_sdpa_prefill_q4", "gqa_sdpa_decode", "gqa_sdpa_prefill", "gqa_sdpa_finish",
    "logit_transform_argmax", "logit_argmax_finish", "capture_f32", "capture_f16", "transpose_activation32", "capture_tap"};
struct Slot { size_t offset; };
struct Layout {
    size_t bytes = 0;
    Slot alloc(size_t size) {
        bytes = (bytes + 63) & ~size_t(63);
        Slot slot{bytes}; bytes += size; return slot;
    }
};
}

struct Engine::Impl {
    Model model; // Mappings outlive GPU resources (reverse destruction order).
    Safetensors assistant_storage;
    MetalCtx gpu{GLIMMER_FQ4, GLIMMER_NORM, GLIMMER_KVQ4, GLIMMER_ATTN, GLIMMER_DFLASH, GLIMMER_SELECT};
    KVCache cache;
    Layout layout;
    Slot ids, residual, activation, activation_t, q, k, v, attn_gate, qo, staged, attn_out, partial;
    Slot proj_out, ffn_gate, ffn_up, logits, winners_out, token_out, pre_args, post_args, final_args;
    Slot swa_args, full_args, logit_args;
    std::array<Slot, ShapeCount> shapes;
    std::array<Slot, golden_layers.size() + 1> golden;
    Slot taps, verify_staged;
    id<MTLBuffer> workspace;
    std::unique_ptr<DFlash2> assistant;
    unsigned pending_taps = 0, logit_row = 0;
    const bool canonical;
    bool prompt_only = true;
    std::vector<uint32_t> committed;
    std::optional<uint32_t> anchor;
    std::array<LayerGPU, layer_count> layers;
    WeightGPU embed, head;
    uint64_t final_norm;
    std::array<id<MTLComputePipelineState>, KernelCount> psos;
    std::array<std::array<id<MTLComputePipelineState>, ShapeCount>, 4> linear_psos;
    std::vector<Dispatch> commands;
    std::vector<std::future<void>> readers;

    uint64_t gpu_at(Slot s) const { return workspace.gpuAddress + s.offset; }
    void* cpu_at(Slot s) const { return static_cast<char*>(workspace.contents) + s.offset; }
    template<class T> void put(Slot s, const T& value) { std::memcpy(cpu_at(s), &value, sizeof(value)); }
    uint64_t wrap(const Tensor* tensor) { return gpu.wrap(tensor->data, tensor->bytes).address; }
    WeightGPU wrap(const PackedWeight& w, Geometry kind) {
        put(shapes[kind], Shape{w.n, w.k});
        return {{wrap(w.tensors[0]), wrap(w.tensors[1]), wrap(w.tensors[2])}, gpu_at(shapes[kind])};
    }

    Impl(const std::string& dir, unsigned ctx, const std::string& assistant_dir, KVMode mode, bool stable, bool read_ahead)
        : model(dir), cache(gpu, model, ctx, mode), canonical(stable || mode == KVMode::q4_qat) {
        committed.reserve(ctx);
        constexpr unsigned C = chunk_size;
        ids = layout.alloc(C*4); residual = layout.alloc(C*hidden*4); activation = layout.alloc(C*intermediate*2);
        activation_t = layout.alloc(C*intermediate*2);
        q = layout.alloc(C*q_width*4); k = layout.alloc(C*kv_width*4); v = layout.alloc(C*kv_width*4);
        attn_gate = layout.alloc(C*q_width*4); qo = layout.alloc(C*q_width*2);
        staged = layout.alloc(C*2*kv_width*2); attn_out = layout.alloc(C*q_width*4);
        partial = layout.alloc(size_t(C)*q_heads*divup(ctx, prefill_block)*part_floats*4);
        proj_out = layout.alloc(C*hidden*4); ffn_gate = layout.alloc(C*intermediate*4); ffn_up = layout.alloc(C*intermediate*4);
        logits = layout.alloc(draft_block_max*vocab*4);
        winners_out = layout.alloc(draft_block_max*divup(vocab,1024)*8); token_out = layout.alloc(draft_block_max*4);
        pre_args = layout.alloc(sizeof(NormArgs)); post_args = layout.alloc(sizeof(NormArgs)); final_args = layout.alloc(sizeof(NormArgs));
        swa_args = layout.alloc(sizeof(AttnArgs)); full_args = layout.alloc(sizeof(AttnArgs)); logit_args = layout.alloc(sizeof(LogitArgs));
        for (auto& s : shapes) s = layout.alloc(sizeof(Shape));
        for (auto& s : golden) s = layout.alloc(C*hidden*4);
        taps = layout.alloc(C*draft_tap_width*4);
        verify_staged = layout.alloc(layer_count*verify_layer_stride);
        workspace = gpu.buffer(layout.bytes);
        embed = wrap(model.embed_tokens, Head); head = wrap(model.lm_head, Head); final_norm = wrap(model.norm);
        for (unsigned i = 0; i < layer_count; ++i) {
            for (unsigned p = 0; p < ProjectionCount; ++p) layers[i].proj[p] = wrap(model.layers[i].proj[p], geometry[p]);
            for (unsigned n = 0; n < NormCount; ++n) layers[i].norm[n] = wrap(model.layers[i].norm[n]);
        }
        for (unsigned i = 0; i < KernelCount; ++i) psos[i] = gpu.pipeline(kernel_names[i]);
        for (unsigned m = 0; m < 4; ++m)
            for (unsigned g = 0; g < ShapeCount; ++g) {
                auto [nsg, width, bk, split, wide] = winners[m][g];
                linear_psos[m][g] = m == 0 ? gpu.pipeline("fq4_mv1", {nsg,width,bk}) :
                    gpu.pipeline(m == 1 ? "fq4_mm8" : m == 2 ? "fq4_mm16" : "fq4_mm32_xt", {nsg,width,bk,split,wide});
            }
        put(logit_args, LogitArgs{float(model.output_multiplier), float(model.softcap)});
        commands.reserve(layer_count * 28 + 16);
        if (!assistant_dir.empty()) assistant = std::make_unique<DFlash2>(gpu, assistant_storage, assistant_dir, embed, head);
        if (read_ahead) {
            // Avoid serial file-backed GPU page faults on the first dispatch.
            // Only read the shards already selected by the safetensors loader.
            const auto warm = [&](const Safetensors& storage, const std::filesystem::path& directory) {
                for (const auto& file : storage.mapped_files()) {
                    readers.push_back(std::async(std::launch::async, [path = directory/file] {
                        std::ifstream in(path, std::ios::binary);
                        std::vector<char> scratch(8 << 20);
                        while (in.read(scratch.data(), scratch.size())) {}
                    }));
                }
            };
            warm(model.storage, dir);
            warm(assistant_storage, assistant_dir);
        }
        gpu.commit_residency();
    }
    void emit(Kernel k, std::array<uint64_t,6> b, unsigned groups, unsigned threads, bool barrier = true) {
        commands.push_back({psos[k], b, groups, threads, 0, barrier});
    }
    void linear(unsigned mode, Geometry kind, const WeightGPU& w, uint64_t x, Slot y, unsigned n, bool barrier = true) {
        const auto v = winners[mode][kind];
        unsigned width = (mode && v.split) ? v.width : v.nsg*v.width;
        unsigned scratch = mode && v.split ? v.nsg*64*4*(mode == 3 ? 4 : mode) : 0;
        commands.push_back({linear_psos[mode][kind], {x, w.ptr[0], w.ptr[1], w.ptr[2], gpu_at(y), w.shape},
                            divup(n,width), v.nsg*32, scratch, barrier});
    }
    void check_context_position() const {
        // Tap row t is written to absolute KV position t; the pending
        // anchor is the next target input, not already present in context.
        if (assistant->context_len()+pending_taps != cache.seq_len())
            throw std::logic_error("DFlash context position does not match target KV prefix");
    }
    double flush_taps() {
        if (!pending_taps) return 0;
        check_context_position();
        auto r = assistant->run(gpu_at(taps), pending_taps, 0, 0, canonical && prompt_only);
        pending_taps = 0;
        return r.gpu_ms;
    }
    Inference chunk(std::span<const uint32_t> tokens, bool last, Capture* capture, bool verify = false, bool stable = false) {
        const unsigned m = unsigned(tokens.size()), start = cache.seq_len();
        const bool decode_attn = m == 1 && !stable;
        const unsigned mode = stable ? 3 : m == 1 ? 0 : m <= 8 ? 1 : m <= 16 ? 2 : 3;
        const bool dump = capture && capture->golden;
        const bool tap = assistant || (capture && (capture->layer_inputs || capture->ar_taps));
        double injection_ms = pending_taps + m > chunk_size ? flush_taps() : 0;
        const Slot tap_rows{taps.offset + size_t(pending_taps)*draft_tap_width*4};
        const auto a = [&](Slot s) { return gpu_at(s); };
        std::memcpy(cpu_at(ids), tokens.data(), tokens.size_bytes());
        put(pre_args, NormArgs{float(model.rms_norm_eps), m, 0});
        put(post_args, NormArgs{float(model.post_norm_eps), m, 0});
        put(final_args, NormArgs{float(model.rms_norm_eps), (dump || verify) ? m : 1, (dump || verify) ? 0 : m-1});
        const auto attn_params = [&](unsigned window, float theta) {
            unsigned block = decode_attn ? decode_block : prefill_block;
            unsigned tile_start = stable ? start - start%chunk_size : start;
            unsigned lo = window && tile_start+1>window ? tile_start+1-window : 0;
            unsigned parts = divup(start+m-lo,block);
            return AttnArgs{start,m,window,parts,float(model.rms_norm_eps),theta,float(model.qk_scale_factor),
                            block | (stable ? stable_panel_flag : 0)};
        };
        auto swa = attn_params(model.sliding_window, float(model.layers[0].rope_theta));
        auto full = attn_params(0, 0);
        put(swa_args, swa); put(full_args, full);
        commands.clear();
        emit(Embed, {a(ids),embed.ptr[0],embed.ptr[1],embed.ptr[2],a(residual),a(pre_args)}, m, 256);
        const auto input = a(mode == 3 ? activation_t : activation);
        const auto transpose = [&](const WeightGPU& w, unsigned k) {
            if (mode == 3) emit(Transpose, {a(activation),input,w.shape}, k/16, 128);
        };
        for (unsigned i = 0; i < layer_count; ++i) {
            const auto& l = layers[i];
            const bool is_swa = model.layers[i].is_swa;
            const auto& p = is_swa ? swa : full;
            uint64_t pa = a(is_swa ? swa_args : full_args), kv = cache.address(i);
            const uint64_t batch_kv = a(verify ? Slot{verify_staged.offset+i*verify_layer_stride} : staged);
            if (tap)
                for (unsigned t = 0; t < tap_layers.size(); ++t)
                    if (tap_layers[t] == i) emit(CaptureTap, {a(residual),a(tap_rows)+t*hidden*4}, m*hidden/(4*32), 32);
            emit(Shift, {a(residual),l.norm[PreAttn],a(activation),a(pre_args)}, m, 256);
            transpose(l.proj[Q], hidden);
            linear(mode, AttnWide, l.proj[Q], input, q, q_width);
            linear(mode, AttnKV, l.proj[K], input, k, kv_width, false);
            linear(mode, AttnKV, l.proj[V], input, v, kv_width, false);
            linear(mode, AttnWide, l.proj[AttnGate], input, attn_gate, q_width, false);
            const bool q4 = cache.q4(i);
            emit(q4 ? QKVQ4 : QKV, {a(q),a(k),a(v),a(qo),batch_kv,pa}, m*(q_heads+kv_heads), 32);
            if (decode_attn) emit(q4 ? DecodeQ4 : DecodeAttn, {a(qo),kv,batch_kv,a(partial),a(attn_out),pa}, q_heads*p.parts, 128);
            else emit(q4 ? PrefillQ4 : PrefillAttn, {a(qo),kv,batch_kv,a(partial),0,pa}, divup(m,2)*kv_heads*p.parts, 128);
            // Speculation leaves every cache slot intact until the CPU selects a prefix.
            if (!verify) emit(q4 ? KVCommitQ4 : KVCommit, {batch_kv,kv,pa}, m, q4 ? 96 : 128);
            if (!decode_attn || p.parts > 1) emit(FinishAttn, {a(partial),a(attn_out),pa}, m*q_heads, 32, verify);
            emit(AttnGateMul, {a(attn_gate),a(attn_out),a(activation),a(pre_args)}, m*q_width/(4*128), 128);
            transpose(l.proj[O], q_width);
            linear(mode, AttnOut, l.proj[O], input, proj_out, hidden);
            emit(PostAdd, {a(proj_out),l.norm[PostAttn],a(residual),a(post_args)}, m, 256);
            emit(Shift, {a(residual),l.norm[PreFFN],a(activation),a(pre_args)}, m, 256);
            transpose(l.proj[Gate], hidden);
            linear(mode, FFNWide, l.proj[Gate], input, ffn_gate, intermediate);
            linear(mode, FFNWide, l.proj[Up], input, ffn_up, intermediate, false);
            emit(SwiGLU, {a(ffn_gate),a(ffn_up),a(activation),a(pre_args)}, m*intermediate/(4*128), 128);
            transpose(l.proj[Down], intermediate);
            linear(mode, FFNDown, l.proj[Down], input, proj_out, hidden);
            emit(PostAdd, {a(proj_out),l.norm[PostFFN],a(residual),a(post_args)}, m, 256);
            if (dump)
                for (unsigned t = 0; t < golden_layers.size(); ++t)
                    if (golden_layers[t] == i) emit(Capture32, {a(residual),a(golden[t])}, m*hidden/(4*32), 32);
        }
        if (last || dump) emit(Unshift, {a(residual),final_norm,a(activation),a(final_args)}, (dump || verify) ? m : 1, 256);
        if (dump) emit(Capture16, {a(activation),a(golden.back())}, m*hidden/(4*32), 32);
        if (last) {
            const unsigned rows = verify ? m : 1;
            linear(verify ? mode : 0, Head, head, a(activation) + (dump ? (m-1)*hidden*2 : 0), logits, vocab, !dump);
            emit(Transform, {a(logits),a(winners_out),a(logit_args)}, rows*divup(vocab,1024), 256);
            emit(Argmax, {a(winners_out),a(token_out)}, rows, 256);
        }
        auto timing = gpu.run(commands);
        readers.clear(); // Join the optional read-ahead after overlapping it with the first GPU run.
        if (!verify) {
            cache.advance(m);
            committed.insert(committed.end(),tokens.begin(),tokens.end());
            if (assistant) pending_taps += m;
        }
        const auto append = [&](const std::string& name, Slot s, size_t count) {
            auto& out = capture->tensors[name];
            const auto* ptr = static_cast<const float*>(cpu_at(s));
            out.insert(out.end(), ptr, ptr+count);
        };
        if (capture && capture->layer_inputs) for (unsigned t = 0; t < tap_layers.size(); ++t) {
            const auto key = "layer_"+std::to_string(tap_layers[t])+"_input";
            for (unsigned row = 0; row < m; ++row)
                append(key, Slot{tap_rows.offset + (size_t(row)*draft_tap_width + t*hidden)*4}, hidden);
        }
        if (capture && capture->ar_taps) {
            const auto* rows = static_cast<const float*>(cpu_at(tap_rows));
            auto& out = capture->taps_f16;
            const size_t start = out.size(), count = size_t(m)*draft_tap_width;
            out.resize(start+count);
            std::transform(rows, rows+count, out.data()+start,
                           [](float value) { return std::bit_cast<uint16_t>(static_cast<_Float16>(value)); });
        }
        if (dump) {
            for (unsigned t = 0; t < golden_layers.size(); ++t)
                append("layer_"+std::to_string(golden_layers[t])+"_hidden", golden[t], m*hidden);
            append("final_hidden",golden.back(),m*hidden);
        }
        if (last && capture && (dump || capture->logits)) {
            capture->tensors["final_logits"].clear();
            append("final_logits",logits,vocab);
        }
        std::optional<uint32_t> next;
        if (last) {
            next = *static_cast<const uint32_t*>(cpu_at(token_out));
            if (*next >= vocab) throw std::runtime_error("invalid GPU argmax");
        }
        if (!verify) { anchor = next; logit_row = 0; }
        return {next,timing.gpu_ms+injection_ms};
    }
};

Engine::Engine(const std::string& dir, unsigned ctx, const std::string& assistant_dir, KVMode mode,
               bool canonical_prefill, bool read_ahead) :
    impl_(std::make_unique<Impl>(dir, ctx, assistant_dir, mode, canonical_prefill, read_ahead)) {}
Engine::~Engine() = default;
void Engine::reset() {
    impl_->cache.reset();
    impl_->committed.clear();
    impl_->anchor.reset();
    impl_->prompt_only = true;
    impl_->pending_taps = 0;
    if (impl_->assistant) impl_->assistant->reset();
}
unsigned Engine::seq_len() const { return impl_->cache.seq_len(); }
unsigned Engine::eos() const { return impl_->model.eos; }
size_t Engine::global_kv_bytes() const { return impl_->cache.global_bytes(); }
size_t Engine::metal_allocated_bytes() const { return impl_->gpu.device().currentAllocatedSize; }
std::span<const uint32_t> Engine::committed_tokens() const { return impl_->committed; }
bool Engine::prompt_only() const { return impl_->prompt_only; }
std::optional<uint32_t> Engine::pending_anchor() const { return impl_->anchor; }
std::span<const float> Engine::next_logits() const {
    if (!impl_->anchor) return {};
    return {static_cast<const float*>(impl_->cpu_at(impl_->logits))+impl_->logit_row*vocab, vocab};
}
PrefixState Engine::snapshot() {
    auto& d = *impl_;
    if (!seq_len()) throw std::invalid_argument("cannot snapshot an empty prefix");
    d.flush_taps();
    size_t target = d.cache.snapshot_bytes(seq_len());
    size_t draft = d.assistant ? DFlash2::snapshot_bytes(seq_len()) : 0;
    PrefixState s{d.committed,std::vector<uint8_t>(target+draft+next_logits().size_bytes()),d.anchor,d.prompt_only};
    auto bytes = std::span(s.payload);
    d.cache.save(bytes.first(target));
    if (d.assistant) d.assistant->save(bytes.subspan(target,draft));
    if (d.anchor) std::memcpy(bytes.data()+target+draft,next_logits().data(),next_logits().size_bytes());
    return s;
}
void Engine::restore(const PrefixState& s) {
    auto& d = *impl_;
    if (s.tokens.empty() || s.tokens.size() > d.cache.capacity() || (s.anchor && *s.anchor >= vocab) ||
        std::any_of(s.tokens.begin(),s.tokens.end(),[](auto id){return id >= vocab;}))
        throw std::invalid_argument("invalid prefix token IDs or length");
    unsigned n = unsigned(s.tokens.size());
    size_t target = d.cache.snapshot_bytes(n), draft = d.assistant ? DFlash2::snapshot_bytes(n) : 0;
    size_t logits = s.anchor ? vocab*sizeof(float) : 0;
    auto bytes = std::span(s.payload);
    if (bytes.size() != target+draft+logits) throw std::invalid_argument("invalid prefix payload length");
    d.cache.load(n,bytes.first(target));
    if (d.assistant) d.assistant->load(n,bytes.subspan(target,draft));
    d.pending_taps = 0;
    d.committed = s.tokens;
    d.anchor = s.anchor;
    d.prompt_only = s.prefill_only;
    d.logit_row = 0;
    if (logits) std::memcpy(d.cpu_at(d.logits),bytes.data()+target+draft,logits);
}
Inference Engine::prefill(std::span<const uint32_t> tokens, bool last, Capture* capture) {
    if (tokens.empty() || tokens.size() > impl_->cache.capacity() - seq_len())
        throw std::invalid_argument("empty prompt or KV context capacity exceeded");
    for (auto id : tokens) if (id >= vocab) throw std::invalid_argument("token ID out of range");
    Inference result{std::nullopt, 0};
    while (!tokens.empty()) {
        unsigned tile = impl_->canonical ? chunk_size - seq_len()%chunk_size : chunk_size;
        unsigned n = unsigned(std::min<size_t>(tokens.size(), tile));
        if (!impl_->canonical && n > 16 && n < chunk_size) n = 16;
        auto step = impl_->chunk(tokens.first(n), last && n == tokens.size(), capture, false, impl_->canonical);
        tokens = tokens.subspan(n);
        result.next_token = step.next_token; result.gpu_ms += step.gpu_ms;
    }
    if (last) result.gpu_ms += impl_->flush_taps();
    return result;
}
Inference Engine::decode_step(uint32_t token, Capture* capture, bool predict_next) {
    if (token >= vocab || seq_len() == impl_->cache.capacity()) throw std::invalid_argument("invalid decode step");
    impl_->prompt_only = false;
    return impl_->chunk(std::span(&token, 1), predict_next, capture);
}
DraftResult Engine::draft_block(uint32_t anchor, unsigned draft_len) {
    auto& d = *impl_;
    if (!d.assistant || !draft_len || draft_len >= draft_block_max) throw std::invalid_argument("invalid draft request");
    d.check_context_position();
    auto result = d.assistant->run(d.gpu_at(d.taps), d.pending_taps, anchor, draft_len+1);
    d.pending_taps = 0;
    return result;
}
void Engine::stop_drafting() {
    impl_->pending_taps = 0;
    impl_->assistant.reset();
}
Verification Engine::verify(uint32_t anchor, std::span<const uint32_t> proposed, unsigned budget, bool stop_eos, bool audit_kv) {
    auto& d = *impl_;
    if (!budget || anchor >= vocab || proposed.size() >= draft_block_max || seq_len() == d.cache.capacity())
        throw std::invalid_argument("invalid verification request");
    proposed = proposed.first(std::min<size_t>(proposed.size(), d.cache.capacity()-seq_len()-1));
    if (proposed.empty()) {
        auto r = decode_step(anchor);
        return {{r.next_token.value()}, 0, r.gpu_ms};
    }
    std::array<uint32_t,draft_block_max> in;
    in[0] = anchor;
    for (unsigned i=0; i<proposed.size(); ++i) {
        if (proposed[i] >= vocab) throw std::invalid_argument("draft token out of range");
        in[i+1] = proposed[i];
    }
    unsigned start = seq_len(), rows = unsigned(proposed.size()+1);
    auto before = audit_kv ? d.cache.snapshot_slots(start,rows) : std::vector<uint8_t>{};
    d.prompt_only = false;
    auto r = d.chunk(std::span(in).first(rows), true, nullptr, true);
    if (audit_kv && d.cache.snapshot_slots(start,rows) != before)
        throw std::runtime_error("verification modified committed KV before commit");
    Verification result{{},0,r.gpu_ms};
    const auto* predictions = static_cast<const uint32_t*>(d.cpu_at(d.token_out));
    for (unsigned i=0; i<=proposed.size() && i<budget; ++i) {
        const auto token = predictions[i];
        if (token >= vocab) throw std::runtime_error("invalid GPU verification argmax");
        const bool match = i < proposed.size() && token == proposed[i];
        result.emitted.push_back(token);
        result.accepted += match;
        if (!match || (stop_eos && (token == eos() || token == 200001 || token == 200008))) break;
    }
    const unsigned committed = unsigned(result.emitted.size());
    const auto* staged = static_cast<const uint8_t*>(d.cpu_at(d.verify_staged));
    d.cache.commit_prefix(staged, verify_layer_stride, committed);
    if (audit_kv) {
        auto after = d.cache.snapshot_slots(start,rows);
        size_t base = 0;
        for (unsigned l=0; l<layer_count; ++l) {
            size_t row_size = d.cache.row_bytes(l), split = base+committed*row_size;
            if (std::memcmp(after.data()+base,staged+l*verify_layer_stride,committed*row_size) ||
                std::memcmp(after.data()+split,before.data()+split,(rows-committed)*row_size))
                throw std::runtime_error("incorrect KV commit or rejected-slot overwrite");
            base += rows*row_size;
        }
    }
    d.committed.insert(d.committed.end(),in.begin(),in.begin()+committed);
    d.anchor = result.emitted.back();
    d.logit_row = committed-1;
    if (d.assistant) d.pending_taps += committed;
    return result;
}
} // namespace glimmer
