#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace glimmer {
enum class KVMode { fp16, q4_qat };
KVMode parse_kv_mode(std::string_view mode);
const char* kv_mode_name(KVMode mode);

struct PrefixState {
    std::vector<uint32_t> tokens;
    std::vector<uint8_t> payload;
    std::optional<uint32_t> anchor;
    bool prefill_only = true;
};

struct DraftResult {
    std::vector<uint32_t> tokens;
    double gpu_ms;
};
struct Verification {
    std::vector<uint32_t> emitted;
    unsigned accepted;
    double gpu_ms;
};
struct Capture {
    bool golden = false;
    bool logits = false; // Dump logits without retaining all hidden states.
    bool layer_inputs = false; // Layer-major, then absolute token order across prefill chunks.
    bool ar_taps = false;
    std::map<std::string, std::vector<float>> tensors;
    std::vector<uint16_t> taps_f16; // Raw FP16 bits, token-major [tokens, tap_layers, hidden].
};
struct Inference {
    std::optional<uint32_t> next_token;
    double gpu_ms;
};
class Engine {
public:
    Engine(const std::string& model_dir, unsigned ctx, const std::string& assistant_dir = {},
           KVMode mode = KVMode::fp16, bool canonical_prefill = false, bool read_ahead = false);
    ~Engine();
    void reset();
    unsigned seq_len() const;
    unsigned eos() const;
    size_t global_kv_bytes() const;
    size_t metal_allocated_bytes() const;
    std::span<const uint32_t> committed_tokens() const;
    bool prompt_only() const; // State produced by prefill, not by a mixed decode history.
    std::optional<uint32_t> pending_anchor() const;
    std::span<const float> next_logits() const;
    PrefixState snapshot(); // Flush committed taps before copying the assistant ring.
    void restore(const PrefixState& state);
    // Append to the cache. Set last=false on non-final prompt segments to skip lm_head.
    Inference prefill(std::span<const uint32_t> tokens, bool last = true, Capture* capture = nullptr);
    // Set predict_next=false for a final tap-only step (skip the output head).
    Inference decode_step(uint32_t token, Capture* capture = nullptr, bool predict_next = true);
    DraftResult draft_block(uint32_t anchor, unsigned draft_len);
    void stop_drafting(); // Continue with the committed target state only.
    // The last emitted token is the next pending anchor, even on a budget/EOS stop.
    Verification verify(uint32_t anchor, std::span<const uint32_t> proposed, unsigned budget, bool stop_eos = true,
                        bool audit_kv = false);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace glimmer
