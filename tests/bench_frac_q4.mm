#import <Foundation/Foundation.h>
#include "metal_ctx.h"
#include "safetensors.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/sysctl.h>
#include <vector>

using namespace glimmer;
namespace {
constexpr unsigned warmups = 5, reps = 30, guard = 4096;
constexpr uint32_t canary = 0x7f4bad00, unwritten = 0x7fc00000;
constexpr size_t eviction_bytes = 60ull << 20;
constexpr unsigned Ms[] = {1, 8, 12, 16};
struct Shape {
    const char* name;
    unsigned n, k, mult;
    const char* first;
    const char* second = nullptr;
};
constexpr Shape shapes[] = {
    {"ffn_gate_up", 19968, 6656, 104, "mlp.gate_proj", "mlp.up_proj"},
    {"ffn_down", 6656, 19968, 52, "mlp.down_proj"},
    {"attn_q_gate", 4096, 6656, 104, "self_attn.q_proj", "self_attn.gate_proj"},
    {"attn_k_v", 256, 6656, 104, "self_attn.k_proj", "self_attn.v_proj"},
    {"attn_o", 6656, 4096, 52, "self_attn.o_proj"},
    {"lm_head", 202048, 6656, 1, "lm_head"},
};
constexpr const char* suffixes[] = {".weight_packed", ".weight_scale", ".weight_offset"};
constexpr uint64_t weights(const Shape& s) { return uint64_t(s.n) * s.k; }
constexpr uint64_t bytes(const Shape& s) { return weights(s) * 33 / 64; }
constexpr auto totals = [] {
    std::array<uint64_t, 3> t{};
    for (auto s : shapes) { t[0] += s.mult; t[1] += s.mult * weights(s); t[2] += s.mult * bytes(s); }
    return t;
}();
static_assert(totals == std::array<uint64_t, 3>{417, 26508558336, 13668475392});

std::vector<std::string> modules(const Shape& s) {
    if (s.mult == 1) return {s.first};
    std::vector<std::string> names;
    for (auto* proj : {s.first, s.second}) if (proj)
        for (unsigned l = 0; l < 8; ++l)
            names.push_back("model.language_model.layers." + std::to_string(l) + "." + proj);
    return names;
}
struct Projection {
    std::string name;
    std::array<const Tensor*, 3> cpu;
    std::array<GpuView, 3> gpu;
};
Projection projection(const Safetensors& model, MetalCtx& ctx, const Shape& s, const std::string& name) {
    Projection p{name, {}, {}};
    for (unsigned i = 0; i < 3; ++i) {
        const auto& t = model.at(name + suffixes[i]);
        const unsigned cols = i ? s.k / 256 : s.k / 2;
        if (t.dtype != (i ? "F16" : "U8") || t.shape != std::vector<int64_t>{s.n, cols} ||
            t.bytes != size_t(s.n) * cols * (i ? 2 : 1) || uintptr_t(t.data) % (i ? 2 : 4))
            throw std::runtime_error("unexpected tensor layout: " + name + suffixes[i]);
        p.cpu[i] = &t;
        p.gpu[i] = ctx.wrap(t.data, t.bytes);
    }
    return p;
}

// FP32 reference of the stored fractional-zero-point weights (no BF16 intermediate).
// Vectorize independent activation rows, not K: every FP32 dot stays in K order.
using F16 = float __attribute__((ext_vector_type(16)));
struct Work {
    std::vector<Projection> layers;
    id<MTLBuffer> x, y, dims;
    std::vector<F16> xt;
    std::vector<F16> reference;
};
void init_work(Work& w, const Shape& s, MetalCtx& ctx) {
    w.x = ctx.buffer(size_t(16) * s.k * sizeof(_Float16));
    w.y = ctx.buffer((size_t(16) * s.n + guard) * sizeof(float));
    w.dims = ctx.buffer(2 * sizeof(uint32_t));
    auto* p = static_cast<uint32_t*>(w.dims.contents);
    p[0] = s.n; p[1] = s.k;
    auto* x = static_cast<_Float16*>(w.x.contents);
    w.xt.resize(s.k);
    uint32_t rng = 0x13b27c09u;
    for (unsigned m = 0; m < 16; ++m) for (unsigned k = 0; k < s.k; ++k) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        x[m * s.k + k] = _Float16((int(rng >> 21) - 1024) * (1.0f / 1024));
        w.xt[k][m] = float(x[m * s.k + k]);
    }
}
std::vector<F16> reference(const Work& w, const Shape& s, const Projection& p) {
    const auto* packed = p.cpu[0]->data;
    const auto* scale = reinterpret_cast<const _Float16*>(p.cpu[1]->data);
    const auto* offset = reinterpret_cast<const _Float16*>(p.cpu[2]->data);
    std::vector<F16> out(s.n);
    for (unsigned n = 0; n < s.n; ++n) {
        F16 sum{};
        for (unsigned g = 0; g < s.k / 256; ++g) {
            const size_t j = size_t(n) * (s.k / 256) + g;
            const float sc = float(scale[j]), z = float(offset[j]);
            const uint8_t* src = packed + j * 128;
            for (unsigned b = 0; b < 128; ++b) {
                const unsigned k = g * 256 + b * 2, q = src[b];
                const float even = (float(q & 15) + z) * sc;
                const float odd = (float(q >> 4) + z) * sc;
                sum += even * w.xt[k];
                sum += odd * w.xt[k + 1];
            }
        }
        out[n] = sum;
    }
    return out;
}
struct Variant {
    unsigned m, nsg, width, bk, split, wide;
    id<MTLComputePipelineState> pso = nil;
    std::string label() const {
        const auto sg = "nsg" + std::to_string(nsg);
        if (m == 1) return sg + "_r" + std::to_string(width) + (wide ? "_meta32" : "");
        return sg + "_bn" + std::to_string(width) + "_bk" + std::to_string(bk) +
               (split ? "_split" : "_ind") + (wide ? "_u128" : "");
    }
    Dispatch dispatch(const Shape& s, const Work& w, const Projection& p) const {
        if (s.n % width || s.k % 256) throw std::runtime_error("projection is not tile/group aligned");
        const unsigned coverage = width * (split ? 1 : nsg);
        return {pso, {w.x.gpuAddress, p.gpu[0].address, p.gpu[1].address, p.gpu[2].address,
                      w.y.gpuAddress, w.dims.gpuAddress},
                (s.n + coverage - 1) / coverage, 32 * nsg, split ? 4096u : 0u};
    }
    NSDictionary* json() const {
        if (m == 1) return @{@"id": @(label().c_str()), @"NSG": @(nsg), @"rows_per_simdgroup": @(width),
                             @"metadata_load": wide ? @"lane-gather32" : @"lane0"};
        return @{@"id": @(label().c_str()), @"NSG": @(nsg), @"BN": @(width), @"BK": @(bk),
                 @"k_split": @(bool(split)), @"RT": @((m + 7) / 8), @"tg_scratch_bytes": @(split ? 4096 : 0),
                 @"weight_load": wide ? @"packed_uint4" : @"uchar"};
    }
};
struct Check {
    double nrmse, cosine;
    uint64_t nonfinite, guard_writes;
    bool passed() const { return nrmse <= 2e-3 && cosine >= .99999 && !nonfinite && !guard_writes; }
    NSDictionary* json() const {
        return @{@"pass": @(passed()), @"nrmse": @(nrmse), @"cosine": @(cosine),
                 @"nonfinite": @(nonfinite), @"guard_writes": @(guard_writes)};
    }
};
Check validate(MetalCtx& ctx, const Shape& s, const Work& w, const Projection& p, const Variant& v,
               const std::vector<F16>& ref) {
    auto* y = static_cast<uint32_t*>(w.y.contents);
    const size_t count = size_t(s.n) * v.m, end = size_t(16) * s.n + guard;
    std::fill_n(y, count, unwritten);
    std::fill(y + count, y + end, canary);
    ctx.run(v.dispatch(s, w, p));
    double err = 0, yy = 0, rr = 0, dot = 0;
    Check c{};
    for (unsigned m = 0; m < v.m; ++m) for (unsigned n = 0; n < s.n; ++n) {
        const float got = std::bit_cast<float>(y[m * s.n + n]), want = ref[n][m];
        if (!std::isfinite(got) || !std::isfinite(want)) { ++c.nonfinite; continue; }
        const double diff = double(got) - want;
        err += diff * diff;
        yy += double(got) * got;
        rr += double(want) * want;
        dot += double(got) * want;
    }
    for (size_t i = count; i < end; ++i) c.guard_writes += y[i] != canary;
    c.nrmse = rr ? std::sqrt(err / rr) : 1;
    c.cosine = yy && rr ? dot / std::sqrt(yy * rr) : 0;
    return c;
}
void require_pass(const Check& c, const Projection& p, const Variant& v) {
    if (c.passed()) return;
    std::fprintf(stderr, "%s M%u %s: NRMSE %.6g cosine %.8g nonfinite %llu canary %llu\n",
                 p.name.c_str(), v.m, v.label().c_str(), c.nrmse, c.cosine, c.nonfinite, c.guard_writes);
    throw std::runtime_error("correctness gate failed (no benchmark result)");
}
uint64_t swap_used() {
    xsw_usage usage{};
    size_t len = sizeof(usage);
    if (sysctlbyname("vm.swapusage", &usage, &len, nullptr, 0) || len != sizeof(usage))
        throw std::runtime_error("cannot read sysctl vm.swapusage");
    return usage.xsu_used;
}
struct Stats { double median, p95; };
Stats stats(std::array<double, reps> a) {
    std::sort(a.begin(), a.end());
    return {(a[reps/2 - 1] + a[reps/2]) / 2, a[(95 * reps + 99) / 100 - 1]};
}
struct Bench {
    Stats gpu, wall;
    int64_t swap_delta;
    NSDictionary* json(const Shape& s, unsigned m) const {
        return @{@"gpu_median_ms": @(gpu.median), @"gpu_p95_ms": @(gpu.p95),
                 @"wall_median_ms": @(wall.median), @"wall_p95_ms": @(wall.p95),
                 @"effective_GB_s": @(bytes(s) / (gpu.median * 1e6)),
                 @"useful_TFLOP_s": @(2.0 * m * weights(s) / (gpu.median * 1e9)),
                 @"wall_effective_GB_s": @(bytes(s) / (wall.median * 1e6)),
                 @"wall_useful_TFLOP_s": @(2.0 * m * weights(s) / (wall.median * 1e9)),
                 @"swap_used_delta_bytes": @(swap_delta)};
    }
};
Bench benchmark(MetalCtx& ctx, const Shape& s, const Work& w, const Variant& v, Dispatch evict) {
    std::array<double, reps> gpu{}, wall{};
    const auto before = swap_used();
    for (unsigned i = 0; i < warmups + reps; ++i) {
        ctx.run(evict);
        // Time 30 reps starting at layer 0. For paired shapes cycle through both projections.
        const unsigned rotation = (i < warmups ? i : i - warmups) % w.layers.size();
        const auto t = ctx.run(v.dispatch(s, w, w.layers[rotation]));
        if (i >= warmups) { gpu[i - warmups] = t.gpu_ms; wall[i - warmups] = t.wall_ms; }
    }
    return {stats(gpu), stats(wall), int64_t(swap_used()) - int64_t(before)};
}
void save(const std::filesystem::path& out, NSDictionary* result) {
    if (out.has_parent_path()) std::filesystem::create_directories(out.parent_path());
    NSError* e = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&e];
    if (!data || ![data writeToFile:@(out.c_str()) options:NSDataWritingAtomic error:&e])
        throw std::runtime_error(std::string("cannot write report: ") + e.localizedDescription.UTF8String);
}
int run(const char* dir, const char* out) {
    const auto initial_swap = swap_used();
    Safetensors model;
    std::vector<std::string> names;
    for (const auto& s : shapes) for (const auto& m : modules(s))
        for (const auto* suffix : suffixes) names.push_back(m + suffix);
    model.open(dir, names);
    MetalCtx ctx(GLIMMER_SHADER);
    std::array<Work, std::size(shapes)> work;
    for (size_t i = 0; i < work.size(); ++i) {
        auto& w = work[i];
        const auto& s = shapes[i];
        for (const auto& m : modules(s)) w.layers.push_back(projection(model, ctx, s, m));
        init_work(w, s, ctx);
    }
    constexpr unsigned evict_groups = 256, evict_threads = 128;
    const auto evict_dst = ctx.buffer(evict_groups * evict_threads / 32 * sizeof(uint32_t));
    const auto evict_pso = ctx.pipeline("evict");
    ctx.commit_residency();
    std::array<std::vector<Variant>, std::size(Ms)> variants;
    for (size_t mi = 0; mi < std::size(Ms); ++mi) for (auto nsg : {2u, 4u, 8u}) {
        auto& vs = variants[mi];
        const auto m = Ms[mi];
        for (auto wide : {0u, 1u}) {
            if (m == 1) for (auto rows : {1u, 2u}) vs.push_back({m, nsg, rows, 0, 0, wide});
            else for (auto bn : {16u, 32u}) for (auto bk : {32u, 64u}) for (auto split : {0u, 1u})
                vs.push_back({m, nsg, bn, bk, split, wide});
        }
    }
    size_t pipeline_count = 0;
    for (const auto& vs : variants) pipeline_count += vs.size();
    std::fprintf(stderr, "%s: %zu shapes, compiling %zu variants\n", ctx.device().name.UTF8String, work.size(), pipeline_count);
    for (auto& vs : variants) for (auto& v : vs) @autoreleasepool {
        if (v.m == 1) v.pso = ctx.pipeline("fq4_mv1", {v.nsg, v.width, v.wide});
        else v.pso = ctx.pipeline("fq4_mm" + std::to_string(v.m), {v.nsg, v.width, v.bk, v.split, v.wide});
        if (v.pso.maxTotalThreadsPerThreadgroup < 32 * v.nsg) throw std::runtime_error("invalid PSO threadgroup size");
    }
    // Strict all-variants pre-timing gate on all six primary tensors (including the four required layers).
    NSMutableArray* preflight = [NSMutableArray array];
    for (size_t i = 0; i < work.size(); ++i) {
        auto& w = work[i];
        const auto& p = w.layers.front();
        const auto& s = shapes[i];
        std::fprintf(stderr, "Validating %s\n", p.name.c_str());
        w.reference = reference(w, s, p);
        for (const auto& vs : variants) {
            NSMutableDictionary* checks = [NSMutableDictionary dictionary];
            for (const auto& v : vs) {
                const auto c = validate(ctx, s, w, p, v, w.reference);
                require_pass(c, p, v);
                checks[@(v.label().c_str())] = c.json();
            }
            [preflight addObject:@{@"shape": @(s.name), @"M": @(vs[0].m), @"tensor": @(p.name.c_str()), @"variants": checks}];
        }
    }
    NSMutableArray* measurements = [NSMutableArray array];
    NSMutableDictionary* weighted = [NSMutableDictionary dictionary];
    std::array<std::array<const Variant*, std::size(Ms)>, std::size(shapes)> winners{};
    double linear_ms[4] = {}, bw[4] = {}, flop[4] = {};
    for (size_t mi = 0; mi < std::size(Ms); ++mi) {
        double wall_ms = 0;
        for (size_t i = 0; i < work.size(); ++i) {
            const auto& w = work[i];
            const auto& s = shapes[i];
            const auto& scratch_src = work[i == work.size()-1 ? 0 : work.size()-1].layers[0];
            if (scratch_src.cpu[0]->bytes < eviction_bytes) throw std::runtime_error("eviction source too small");
            const Dispatch evict{evict_pso, {scratch_src.gpu[0].address, evict_dst.gpuAddress}, evict_groups, evict_threads, 0};
            NSMutableArray* runs = [NSMutableArray array];
            auto best = std::numeric_limits<double>::infinity(), best_wall = best;
            NSMutableArray* rotation = [NSMutableArray array];
            for (const auto& l : w.layers) [rotation addObject:@(l.name.c_str())];
            for (const auto& v : variants[mi]) {
                const auto b = benchmark(ctx, s, w, v, evict);
                [runs addObject:@{@"config": v.json(), @"timing": b.json(s, v.m)}];
                if (b.gpu.median < best) {
                    best = b.gpu.median; best_wall = b.wall.median;
                    winners[i][mi] = &v;
                }
            }
            const auto& v = *winners[i][mi];
            [measurements addObject:@{@"shape": @(s.name), @"M": @(v.m), @"N": @(s.n), @"K": @(s.k),
                                      @"multiplicity": @(s.mult), @"weight_bytes": @(bytes(s)), @"rotation": rotation,
                                      @"variants": runs, @"winner": @(v.label().c_str())}];
            linear_ms[mi] += s.mult * best;
            wall_ms += s.mult * best_wall;
            std::fprintf(stderr, "M%u %-12s %-22s  %8.4f ms GPU  %8.4f ms wall\n", v.m, s.name, v.label().c_str(), best, best_wall);
        }
        const auto m = Ms[mi];
        bw[mi] = totals[2] / (linear_ms[mi] * 1e6);
        flop[mi] = 2.0 * m * totals[1] / (linear_ms[mi] * 1e9);
        weighted[@(std::to_string(m).c_str())] = @{@"T_linear_ms": @(linear_ms[mi]), @"effective_GB_s": @(bw[mi]),
            @"useful_TFLOP_s": @(flop[mi]), @"wall_T_linear_ms": @(wall_ms),
            @"wall_effective_GB_s": @(totals[2] / (wall_ms * 1e6)),
            @"wall_useful_TFLOP_s": @(2.0 * m * totals[1] / (wall_ms * 1e9))};
    }
    // Confirm each selected pipeline on every actual tensor it timed, including paired projections.
    NSMutableArray* verified = [NSMutableArray array];
    for (size_t i = 0; i < work.size(); ++i) {
        const auto& w = work[i];
        const auto& s = shapes[i];
        std::fprintf(stderr, "Checking winners on all %zu %s tensors\n", w.layers.size(), s.name);
        for (const auto& p : w.layers) {
            const auto ref = &p == &w.layers.front() ? w.reference : reference(w, s, p);
            for (const auto* v : winners[i]) {
                const auto c = validate(ctx, s, w, p, *v, ref);
                require_pass(c, p, *v);
                [verified addObject:@{@"M": @(v->m), @"shape": @(s.name), @"variant": @(v->label().c_str()),
                                      @"tensor": @(p.name.c_str()), @"check": c.json()}];
            }
        }
    }
    const bool m1 = bw[0] >= 128 && linear_ms[0] <= 106.8;
    const bool m8 = flop[1] >= 3.07 && linear_ms[1] <= 138;
    const bool m12 = flop[2] >= 4.03 && linear_ms[2] <= 158;
    const bool m16 = flop[3] >= 5.05 && linear_ms[3] <= 168;
    const auto* verdict = m1 && m8 && (m12 || m16) ? @"GREEN" : m1 && m8 ? @"YELLOW" :
                          bw[0] < 120 || linear_ms[1] > 155 ? @"RED" : @"INCONCLUSIVE";
    const auto final_swap = swap_used();
    NSMutableArray* files = [NSMutableArray array];
    for (const auto& f : model.mapped_files()) [files addObject:@(f.c_str())];
    save(out, @{@"device": ctx.device().name, @"os": NSProcessInfo.processInfo.operatingSystemVersionString,
        @"model": @(dir), @"mapped_shards": files, @"projection_count": @(totals[0]), @"total_weights": @(totals[1]),
        @"total_weight_bytes": @(totals[2]), @"warmups": @(warmups), @"timed_reps": @(reps), @"bytes_per_eviction": @(eviction_bytes),
        @"gpu_clock": @"MTL4CommitFeedback GPUStartTime to GPUEndTime; one projection per command buffer",
        @"wall_clock": @"steady_clock from allocator reset through completion feedback; excludes eviction",
        @"swap_used_before_bytes": @(initial_swap), @"swap_used_after_bytes": @(final_swap),
        @"swap_used_delta_bytes": @(int64_t(final_swap) - int64_t(initial_swap)),
        @"correctness_preflight": preflight, @"winner_rechecks": verified, @"measurements": measurements, @"weighted": weighted,
        @"gate": @{@"verdict": verdict, @"M1_pass": @(m1), @"M8_pass": @(m8), @"M12_pass": @(m12), @"M16_pass": @(m16)}});
    std::fprintf(stderr, "Astra gate: %s (%s)\n", verdict.UTF8String, out);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            const char *dir = nullptr, *out = nullptr;
            for (int i = 1; i + 1 < argc; i += 2) {
                const std::string_view flag(argv[i]);
                if (flag == "--model" && !dir) dir = argv[i+1];
                else if (flag == "--out" && !out) out = argv[i+1];
                else throw std::runtime_error("unknown or duplicate CLI option");
            }
            if (argc != 5 || !dir || !out) throw std::runtime_error("usage: bench_frac_q4 --model DIR --out FILE.json");
            return run(dir, out);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
