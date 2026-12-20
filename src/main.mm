#import <Foundation/Foundation.h>
#include "engine.h"
#include "model.h"
#include "prefix_cache.h"
#include "scheduler.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <mach/mach.h>
#include <numeric>
#include <sys/sysctl.h>

namespace {
using namespace glimmer;
using Clock = std::chrono::steady_clock;
constexpr double mib = 1024.0*1024;
unsigned integer(std::string_view value) {
    unsigned n;
    auto [end, ec] = std::from_chars(value.data(), value.data()+value.size(), n);
    if (ec != std::errc{} || end != value.data()+value.size())
        throw std::invalid_argument("invalid unsigned integer: " + std::string(value));
    return n;
}
std::vector<uint32_t> parse_tokens(std::string_view csv) {
    std::vector<uint32_t> ids;
    for (;;) {
        auto comma = csv.find(',');
        auto id = integer(csv.substr(0, comma));
        if (id >= vocab) throw std::invalid_argument("token ID out of range");
        ids.push_back(id);
        if (comma == csv.npos) return ids;
        csv.remove_prefix(comma+1);
    }
}
uint64_t swap_used() {
    struct xsw_usage usage{};
    size_t bytes = sizeof(usage);
    if (sysctlbyname("vm.swapusage", &usage, &bytes, nullptr, 0) || bytes != sizeof(usage))
        throw std::runtime_error("cannot read vm.swapusage");
    return usage.xsu_used;
}
task_vm_info_data_t vm_info() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
        throw std::runtime_error("cannot read process memory usage");
    return info;
}
double elapsed(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }
double rate(size_t count, double ms) { return ms > 0 ? 1000*count/ms : 0; }
template<class T>
void write_tensor(const std::filesystem::path& path, const std::vector<T>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), data.size()*sizeof(T));
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path.string());
}
struct ARTeacher {
    static constexpr size_t top_k = 32;
    std::vector<int32_t> top_ids;
    std::vector<float> top_logits, tail_mass;
    std::vector<int32_t> order;

    void append(std::span<const float> logits, uint32_t emitted) {
        if (logits.size() != vocab || !std::all_of(logits.begin(),logits.end(),[](float x){ return std::isfinite(x); }))
            throw std::runtime_error("invalid AR teacher logits");
        order.resize(logits.size());
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+top_k,order.end(),[&](int32_t a, int32_t b) {
            return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
        });
        if (uint32_t(order.front()) != emitted) throw std::logic_error("AR teacher argmax mismatch");
        const double max_logit = logits[emitted];
        const auto mass = [&](int32_t id) { return std::exp(double(logits[id])-max_logit); };
        double top = 0, tail = 0;
        for (auto id : std::span(order).first(top_k)) {
            top_ids.push_back(id);
            top_logits.push_back(logits[id]);
            top += mass(id);
        }
        // partial_sort leaves every non-top-k ID in the suffix. Sum it directly
        // to retain precision when the tail is small.
        for (auto id : std::span(order).subspan(top_k)) tail += mass(id);
        tail_mass.push_back(float(tail/(top+tail)));
    }
};
int run(int argc, char** argv) {
    const char* home = std::getenv("HOME");
    std::string base = std::string(home ? home : ".") + "/Models/";
    std::string model = base + "muse-glimmer-1.5-int4";
    std::string assistant = base + "muse-glimmer-1.5-int4-assistant";
    unsigned ctx = 8192, max_tokens = 0, bench = 0, split = 0, draft_k = 0;
    bool dflash = false, fixed16 = false;
    std::vector<uint32_t> test_proposals, warmup;
    bool bench_mode = false, token_mode = false, explicit_max = false, ignore_eos = false;
    std::vector<uint32_t> ids;
    std::filesystem::path dump_dir, trace_dir;
    Capture capture;
    ARTeacher teacher;
    PrefixCacheConfig prefix_config;
    bool kv_digest = false, canonical_prefill = false, ar_trace_native_draft = false;
    KVMode kv_mode = KVMode::fp16;
    for (int i = 1; i < argc; ++i) {
        std::string_view flag = argv[i];
        if (flag == "--help") {
            std::cout << "glimmer15_cli (--tokens CSV | --bench-prefill N) [--model DIR] [--ctx N] [--kv-mode fp16|q4_qat]\n"
                         "  [--max-tokens N] [--ignore-eos] [--prefill-split N]\n"
                         "  [--dump-golden DIR | --dump-logits DIR | --dump-layer-inputs DIR | --dump-ar-trace DIR]\n"
                         "  [--ar-trace-native-draft] [--assistant DIR] [--spec-mode none|dflash] [--draft-k 7|15|adaptive]\n"
                         "  [--prefix-cache-dir DIR] [--prefix-min-tokens N] [--prefix-max-gb GiB] [--prefix-ram-mib MiB]\n"
                         "  [--kv-state-digest] [--canonical-prefill]\n"
                         "  [--dflash-fixed-block16] [--warmup-tokens CSV]\n";
            return 0;
        }
        if (flag == "--canonical-prefill") { canonical_prefill = true; continue; }
        if (flag == "--ar-trace-native-draft") { ar_trace_native_draft = true; continue; }
        if (flag == "--kv-state-digest") { kv_digest = true; continue; }
        if (flag == "--ignore-eos") { ignore_eos = true; continue; }
        if (flag == "--dflash-fixed-block16") { fixed16 = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing value for " + std::string(flag));
        std::string_view val = argv[i];
        if (flag == "--model") model = val;
        else if (flag == "--assistant") { if (val.empty()) throw std::invalid_argument("empty assistant path"); assistant = val; }
        else if (flag == "--spec-mode") {
            if (val != "none" && val != "dflash") throw std::invalid_argument("expected --spec-mode none|dflash");
            dflash = val == "dflash";
        } else if (flag == "--draft-k") {
            if (val != "7" && val != "15" && val != "adaptive") throw std::invalid_argument("expected --draft-k 7|15|adaptive");
            draft_k = val == "adaptive" ? 0 : integer(val);
        } else if (flag == "--test-proposals") test_proposals = parse_tokens(val);
        else if (flag == "--warmup-tokens") warmup = parse_tokens(val);
        else if (flag == "--tokens") { token_mode = true; ids = parse_tokens(val); }
        else if (flag == "--prefix-cache-dir") prefix_config.directory = val;
        else if (flag == "--prefix-min-tokens") prefix_config.min_tokens = integer(val);
        else if (flag == "--prefix-max-gb") {
            double n = 0;
            auto [p,e] = std::from_chars(val.data(),val.data()+val.size(),n);
            if (e != std::errc{} || p != val.data()+val.size() || !std::isfinite(n) || n < 0 || n > 1048576)
                throw std::invalid_argument("invalid --prefix-max-gb");
            prefix_config.disk_bytes = size_t(n*(1ull<<30));
        } else if (flag == "--prefix-ram-mib") prefix_config.ram_bytes = size_t(integer(val)) << 20;
        else if (flag == "--kv-mode") kv_mode = parse_kv_mode(val);
        else if (flag == "--ctx") ctx = integer(val);
        else if (flag == "--max-tokens") { max_tokens = integer(val); explicit_max = true; }
        else if (flag == "--bench-prefill") { bench_mode = true; bench = integer(val); }
        else if (flag == "--prefill-split") split = integer(val);
        else if (flag == "--dump-ar-trace") {
            if (val.empty()) throw std::invalid_argument("empty AR trace directory");
            trace_dir = val;
        } else if (flag == "--dump-golden" || flag == "--dump-logits" || flag == "--dump-layer-inputs") {
            if (val.empty() || (!dump_dir.empty() && dump_dir != val)) throw std::invalid_argument("use one dump directory");
            dump_dir = val;
            capture.golden |= flag == "--dump-golden";
            capture.logits |= flag == "--dump-logits";
            capture.layer_inputs |= flag == "--dump-layer-inputs";
        } else throw std::invalid_argument("unknown option: " + std::string(flag));
    }
    if (token_mode == bench_mode || (bench_mode && !bench))
        throw std::invalid_argument("provide --tokens CSV or --bench-prefill N with N > 0");
    // Benchmarks count actual one-token forward passes, excluding the token predicted by prefill.
    if (bench_mode && !explicit_max) max_tokens = 16;
    if (test_proposals.size() > 15 || (fixed16 && !dflash) || (bench_mode && (dflash || !test_proposals.empty())))
        throw std::invalid_argument("invalid speculative benchmark options");
    const size_t prompt_count = bench_mode ? bench : ids.size();
    const size_t decode_count = bench_mode ? max_tokens : max_tokens ? max_tokens-1 : 0;
    const bool ar_trace = !trace_dir.empty();
    if (ar_trace && (!token_mode || dflash || !test_proposals.empty() || !prefix_config.directory.empty() || !dump_dir.empty()))
        throw std::invalid_argument("--dump-ar-trace requires --tokens and AR mode, without prefix caching or other dumps");
    if (ar_trace_native_draft && (!ar_trace || !max_tokens || !warmup.empty()))
        throw std::invalid_argument("--ar-trace-native-draft requires AR trace generation without warmup");
    capture.ar_taps = ar_trace;
    const size_t final_tap_step = ar_trace && max_tokens;
    if (prompt_count + decode_count + final_tap_step > ctx || !ctx || ctx > 1048576 || split >= prompt_count)
        throw std::invalid_argument("invalid --ctx, --prefill-split, or total token count");
    if (bench_mode) {
        ids.resize(bench);
        ids[0] = 200000;
        for (unsigned i = 1; i < bench; ++i) ids[i] = 256+(i*997u)%16384;
    }
    const auto swap_start = swap_used();
    const auto init_begin = Clock::now();
    Engine engine(model, ctx, dflash || ar_trace_native_draft ? assistant : "", kv_mode,
                  canonical_prefill || !prefix_config.directory.empty(), ar_trace);
    std::unique_ptr<PrefixCache> prefix;
    if (!prefix_config.directory.empty()) {
        if (capture.golden || capture.layer_inputs) throw std::invalid_argument("full tensor capture requires cold prefill");
        prefix = std::make_unique<PrefixCache>(prefix_config,prefix_fingerprint(model,dflash ? assistant : "",kv_mode));
    }
    const double init_ms = elapsed(init_begin);
    const auto is_eos = [&](uint32_t t) { return t == engine.eos() || t == 200001 || t == 200008; };
    if (!warmup.empty()) {
        if (warmup.size()+16 > ctx) throw std::invalid_argument("warmup exceeds context");
        auto token = engine.prefill(warmup).next_token.value();
        for (unsigned i=1; i<16 && !is_eos(token);) {
            std::vector<uint32_t> proposals;
            if (dflash) proposals = engine.draft_block(token, fixed16 || draft_k == 15 ? 15 : 7).tokens;
            if (fixed16 && draft_k != 15) proposals.resize(7);
            auto r = engine.verify(token, proposals, 16-i);
            i += unsigned(r.emitted.size()); token = r.emitted.back();
        }
        engine.reset();
    }
    Capture* capture_ptr = ar_trace || !dump_dir.empty() ? &capture : nullptr;
    auto prompt = std::span<const uint32_t>(ids);
    const auto prefill_begin = Clock::now();
    double prefill_gpu_ms = 0;
    auto match = prefix ? prefix->reuse(engine,prompt) : PrefixMatch{};
    const double restore_ms = match.source == PrefixSource::ssd || match.source == PrefixSource::ram ? elapsed(prefill_begin) : 0;
    if (split > match.length) {
        prompt = prompt.subspan(match.length);
        split -= match.length;
        prefill_gpu_ms += engine.prefill(prompt.first(split), false, capture_ptr).gpu_ms;
        prompt = prompt.subspan(split);
    } else prompt = prompt.subspan(match.length);
    Inference result{engine.pending_anchor(),0};
    if (!prompt.empty()) result = engine.prefill(prompt, true, capture_ptr);
    else if (capture_ptr && capture.logits) {
        auto logits = engine.next_logits();
        capture.tensors["final_logits"] = {logits.begin(),logits.end()};
    }
    prefill_gpu_ms += result.gpu_ms;
    const double prefill_ms = elapsed(prefill_begin);
    const auto first = result.next_token.value();
    if (prefix && max_tokens > 1) prefix->save(engine);
    std::vector<uint32_t> generated;
    generated.reserve(size_t(max_tokens)+bench_mode);
    if (max_tokens) {
        generated.push_back(first);
        if (ar_trace) teacher.append(engine.next_logits(), first);
    }
    std::vector<uint32_t> first_draft;
    if (ar_trace_native_draft) {
        first_draft = engine.draft_block(first, 7).tokens;
        engine.stop_drafting();
    }
    const auto decode_begin = Clock::now();
    double draft_ms = 0, verify_ms = 0, draft_gpu_ms = 0, verify_gpu_ms = 0;
    unsigned steps = 0, rounds = 0, drafted = 0, proposed_count = 0, accepted = 0, spec_rounds = 0;
    std::array<unsigned,16> survival{};
    struct WidthStats { unsigned rounds=0, tokens=0; double draft_ms=0, verify_ms=0; };
    std::array<WidthStats,3> stats{};
    WidthController controller;
    while (steps < decode_count && (bench_mode || ignore_eos || !is_eos(generated.back()))) {
        const auto start = Clock::now();
        std::vector<uint32_t> proposals;
        const bool forced = rounds == 0 && !test_proposals.empty();
        unsigned width = dflash ? (draft_k ? draft_k+1 : controller.choose()) : 1;
        if (forced) width = unsigned(test_proposals.size())+1;
        const unsigned available = ctx-engine.seq_len();
        width = std::min(width,available);
        double d_ms = 0;
        if (forced) {
            proposals.assign(test_proposals.begin(),test_proposals.begin()+width-1);
            drafted += unsigned(proposals.size());
            first_draft = proposals;
        } else if (width > 1) {
            auto draft = engine.draft_block(generated.back(), fixed16 ? 15 : width-1);
            d_ms = elapsed(start); draft_gpu_ms += draft.gpu_ms;
            drafted += unsigned(draft.tokens.size());
            proposals = std::move(draft.tokens);
            if (first_draft.empty()) first_draft = proposals;
            proposals.resize(width-1);
        }
        const auto verify_start = Clock::now();
        Verification step;
        if (ar_trace) {
            auto ar = engine.decode_step(generated.back(), capture_ptr);
            step = {{ar.next_token.value()}, 0, ar.gpu_ms};
        } else {
            step = engine.verify(generated.back(), proposals, unsigned(decode_count-steps), !(bench_mode || ignore_eos), forced);
        }
        const double v_ms = elapsed(verify_start);
        if (ar_trace) teacher.append(engine.next_logits(), step.emitted.front());
        draft_ms += d_ms; verify_ms += v_ms; verify_gpu_ms += step.gpu_ms;
        ++rounds;
        proposed_count += unsigned(proposals.size()); accepted += step.accepted;
        if (!proposals.empty()) ++spec_rounds;
        for (unsigned i=0; i<step.accepted; ++i) ++survival[i];
        const unsigned committed = unsigned(step.emitted.size());
        if (dflash && !draft_k && !forced) controller.observe(committed, elapsed(start));
        auto& bucket = stats[width == 1 ? 0 : width <= 8 ? 1 : 2];
        ++bucket.rounds; bucket.tokens += committed; bucket.draft_ms += d_ms; bucket.verify_ms += v_ms;
        steps += committed;
        generated.insert(generated.end(),step.emitted.begin(),step.emitted.end());
    }
    const double decode_ms = steps ? elapsed(decode_begin) : 0;
    std::string digest;
    if (kv_digest) digest = prefix_digest(engine.snapshot().payload);
    if (prefix && max_tokens <= 1) prefix->save(engine);
    if (ar_trace && !generated.empty()) engine.decode_step(generated.back(), capture_ptr, false);
    auto mem = vm_info();
    const double swap_delta = (int64_t(swap_used()) - int64_t(swap_start))/mib;
    if (ar_trace) {
        const size_t token_count = ids.size()+generated.size();
        if (capture.taps_f16.size() != token_count*tap_layers.size()*hidden || teacher.tail_mass.size() != generated.size())
            throw std::logic_error("incomplete AR trace");
        std::filesystem::create_directories(trace_dir);
        write_tensor(trace_dir/"top_ids.i32", teacher.top_ids);
        write_tensor(trace_dir/"top_logits.f32", teacher.top_logits);
        write_tensor(trace_dir/"tail_mass.f32", teacher.tail_mass);
        write_tensor(trace_dir/"taps.f16", capture.taps_f16);
    } else if (capture_ptr) {
        std::filesystem::create_directories(dump_dir);
        for (const auto& [name, data] : capture.tensors) write_tensor(dump_dir/(name+".f32"), data);
    }
    std::cout << "{\"generated_ids\":[";
    for (size_t i = 0; i < generated.size(); ++i) std::cout << (i ? "," : "") << generated[i];
    std::cout << "],\"next_token_id\":" << first << ",\"prompt_tokens\":" << ids.size()
              << ",\"decode_steps\":" << steps << ",\"init_ms\":" << init_ms
              << ",\"prefill_ms\":" << prefill_ms << ",\"prefill_gpu_ms\":" << prefill_gpu_ms
              << ",\"prefill_tok_s\":" << rate(ids.size(),prefill_ms) << ",\"ttft_s\":" << prefill_ms/1000
              << ",\"prefix_source\":\"" << prefix_source_name(match.source) << "\",\"prefix_tokens\":" << match.length
              << ",\"restore_ms\":" << restore_ms << ",\"kv_state_digest\":\"" << digest << '"'
              << ",\"decode_ms\":" << decode_ms << ",\"decode_gpu_ms\":" << draft_gpu_ms+verify_gpu_ms
              << ",\"decode_tok_s\":" << rate(steps,decode_ms)
              << ",\"rounds\":" << rounds << ",\"spec_rounds\":" << spec_rounds
              << ",\"n_drafted\":" << drafted << ",\"n_proposed\":" << proposed_count << ",\"n_accepted\":" << accepted;
    const auto avg = [](double n, unsigned d) { return d ? n/d : 0; };
    std::cout << ",\"tau_draft\":" << avg(accepted,spec_rounds) << ",\"committed_per_round\":" << avg(steps,rounds)
              << ",\"avg_draft_ms\":" << avg(draft_ms,rounds) << ",\"avg_verify_ms\":" << avg(verify_ms,rounds)
              << ",\"avg_round_ms\":" << avg(decode_ms,rounds)
              << ",\"avg_draft_gpu_ms\":" << avg(draft_gpu_ms,rounds) << ",\"avg_verify_gpu_ms\":" << avg(verify_gpu_ms,rounds)
              << ",\"survival_per_pos\":{";
    if (spec_rounds) for (unsigned i=0, k = dflash ? (draft_k ? draft_k : 15) : unsigned(test_proposals.size()); i<=k; ++i)
        std::cout << (i ? "," : "") << "\"S_" << i << "\":" << avg(survival[i],spec_rounds);
    std::cout << "},\"width_stats\":{";
    for (unsigned i=0; i<stats.size(); ++i) {
        const auto& s = stats[i];
        std::cout << (i ? "," : "") << '"' << WidthController::widths[i] << "\":{\"rounds\":" << s.rounds
                  << ",\"tokens\":" << s.tokens << ",\"draft_ms\":" << s.draft_ms << ",\"verify_ms\":" << s.verify_ms << '}';
    }
    std::cout << "},\"first_draft_ids\":[";
    for (unsigned i=0; i<first_draft.size(); ++i) std::cout << (i ? "," : "") << first_draft[i];
    std::cout << "],\"rss_mib\":" << mem.resident_size/mib << ",\"peak_rss_mib\":" << mem.resident_size_peak/mib
              << ",\"global_kv_mib\":" << engine.global_kv_bytes()/mib
              << ",\"metal_allocated_mib\":" << engine.metal_allocated_bytes()/mib
              << ",\"kv_mode\":\"" << kv_mode_name(kv_mode) << '"'
              << ",\"swap_delta_mib\":" << swap_delta << "}\n";
    return 0;
}
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try { return run(argc,argv); }
        catch (const std::exception& e) { std::cerr << "glimmer15_cli: " << e.what() << '\n'; return 1; }
    }
}
