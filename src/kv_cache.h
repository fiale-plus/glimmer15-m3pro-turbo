#pragma once
#include "engine.h"
#include "metal_ctx.h"
#include "model.h"

namespace glimmer {
// FP16 [slot][K/V][KV head][head dim]. Logical positions are independent of
// allocation and ring indices. Verification uses a separate per-layer staging area.
class KVCache {
public:
    KVCache(MetalCtx& gpu, const Model& model, unsigned max_ctx, KVMode mode);
    bool q4(unsigned layer) const { return !windows_[layer] && mode_ == KVMode::q4_qat; }
    size_t row_bytes(unsigned layer) const { return q4(layer) ? 320 : 2*kv_width*2; }
    size_t global_bytes() const;
    size_t snapshot_bytes(unsigned len) const;
    void save(std::span<uint8_t> data) const;
    void load(unsigned len, std::span<const uint8_t> data);
    uint64_t address(unsigned layer) const { return storage_.gpuAddress + offsets_.at(layer); }
    unsigned seq_len() const { return seq_len_; }
    unsigned capacity() const { return capacity_; }
    void reset() { seq_len_ = 0; } // Stale storage is never read by the absolute-position mask.
    void advance(unsigned count);
    // Publish a prefix from a completed GPU batch. No discarded slot has been touched.
    void commit_prefix(const void* staged, size_t layer_stride, unsigned count);
    // Test-only byte snapshot, including occupied SWA slots about to be reused.
    std::vector<uint8_t> snapshot_slots(unsigned pos, unsigned count) const;
private:
    id<MTLBuffer> storage_;
    std::array<size_t, layer_count> offsets_;
    std::array<unsigned, layer_count> windows_;
    unsigned seq_len_ = 0, capacity_;
    KVMode mode_;
};
} // namespace glimmer
