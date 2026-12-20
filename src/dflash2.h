#pragma once
#include "engine.h"
#include "metal_ctx.h"
#include <memory>
#include <vector>

namespace glimmer {
constexpr unsigned draft_window = 2048, draft_block_max = 16, draft_tap_width = 5 * 6656;
struct PackedGPU {
    std::array<uint64_t,3> ptr;
    uint64_t shape;
};
class Safetensors;
class DFlash2 {
public:
    // The mapping owner must outlive the queue and its resident buffer views.
    DFlash2(MetalCtx&, Safetensors&, const std::string& dir, PackedGPU embed, PackedGPU head);
    ~DFlash2();
    void reset();
    unsigned context_len() const;
    static size_t snapshot_bytes(unsigned len);
    void save(std::span<uint8_t>) const;
    void load(unsigned len, std::span<const uint8_t>);
    // Only committed target taps may be injected. A nonzero width also drafts a noise block
    // in the same submission, starting immediately after these context rows.
    DraftResult run(uint64_t taps, unsigned count, unsigned anchor = 0, unsigned width = 0, bool stable = false);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace glimmer
