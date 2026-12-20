#include "kv_cache.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace glimmer {
KVMode parse_kv_mode(std::string_view mode) {
    if (mode == "fp16") return KVMode::fp16;
    if (mode == "q4_qat") return KVMode::q4_qat;
    throw std::invalid_argument("expected --kv-mode fp16|q4_qat");
}
const char* kv_mode_name(KVMode mode) { return mode == KVMode::q4_qat ? "q4_qat" : "fp16"; }
KVCache::KVCache(MetalCtx& gpu, const Model& model, unsigned max_ctx, KVMode mode)
    : capacity_(max_ctx), mode_(mode) {
    if (!max_ctx || max_ctx > model.max_positions) throw std::invalid_argument("invalid KV context capacity");
    size_t bytes = 0;
    for (unsigned i = 0; i < layer_count; ++i) {
        offsets_[i] = bytes;
        windows_[i] = model.layers[i].is_swa ? model.sliding_window : 0;
        bytes += size_t(windows_[i] ? windows_[i] : max_ctx) * row_bytes(i);
    }
    storage_ = gpu.buffer(bytes);
}
void KVCache::advance(unsigned count) {
    if (count > capacity_ - seq_len_) throw std::out_of_range("KV context capacity exceeded");
    seq_len_ += count;
}
void KVCache::commit_prefix(const void* staged, size_t layer_stride, unsigned count) {
    if (count > capacity_ - seq_len_ || count * row_bytes(0) > layer_stride || count > 16)
        throw std::out_of_range("invalid staged KV prefix");
    const auto* src = static_cast<const char*>(staged);
    auto* dst = static_cast<char*>(storage_.contents);
    for (unsigned i = 0; i < layer_count; ++i) {
        const size_t row = row_bytes(i);
        const unsigned window = windows_[i], slot = window ? seq_len_ % window : seq_len_;
        const unsigned first = window ? std::min(count, window-slot) : count;
        std::memcpy(dst+offsets_[i]+slot*row, src+i*layer_stride, first*row);
        if (first < count)
            std::memcpy(dst+offsets_[i], src+i*layer_stride+first*row, (count-first)*row);
    }
    advance(count);
}
std::vector<uint8_t> KVCache::snapshot_slots(unsigned pos, unsigned count) const {
    if (pos > capacity_ || count > capacity_-pos || count > 16)
        throw std::out_of_range("invalid KV snapshot extent");
    const auto* base = static_cast<const uint8_t*>(storage_.contents);
    std::vector<uint8_t> snapshot;
    for (unsigned l=0; l<layer_count; ++l) for (unsigned r=0; r<count; ++r) {
        unsigned slot = windows_[l] ? (pos+r) % windows_[l] : pos+r;
        const auto* ptr = base+offsets_[l]+slot*row_bytes(l);
        snapshot.insert(snapshot.end(), ptr, ptr+row_bytes(l));
    }
    return snapshot;
}
size_t KVCache::global_bytes() const {
    size_t size=0;
    for (unsigned l=0; l<layer_count; ++l) if (!windows_[l]) size += capacity_*row_bytes(l);
    return size;
}
size_t KVCache::snapshot_bytes(unsigned len) const {
    size_t size=0;
    for (unsigned l=0; l<layer_count; ++l) size += row_bytes(l)*std::min(len, windows_[l] ? windows_[l] : len);
    return size;
}
void KVCache::save(std::span<uint8_t> data) const {
    auto* base = static_cast<const uint8_t*>(storage_.contents);
    if (data.size() != snapshot_bytes(seq_len_)) throw std::invalid_argument("wrong target snapshot size");
    for (unsigned l=0; l<layer_count; ++l) {
        size_t bytes = row_bytes(l)*std::min(seq_len_, windows_[l] ? windows_[l] : seq_len_);
        std::memcpy(data.data(), base+offsets_[l], bytes);
        data = data.subspan(bytes);
    }
}
void KVCache::load(unsigned len, std::span<const uint8_t> data) {
    auto* base = static_cast<uint8_t*>(storage_.contents);
    if (len > capacity_ || data.size() != snapshot_bytes(len)) throw std::invalid_argument("invalid target snapshot");
    for (unsigned l=0; l<layer_count; ++l) {
        size_t bytes = row_bytes(l)*std::min(len, windows_[l] ? windows_[l] : len);
        std::memcpy(base+offsets_[l], data.data(), bytes);
        data = data.subspan(bytes);
    }
    seq_len_ = len;
}
} // namespace glimmer
