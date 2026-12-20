#pragma once
#include "engine.h"
#include <array>
#include <filesystem>

namespace glimmer {
using Digest = std::array<uint8_t,32>;
Digest prefix_fingerprint(const std::string& model, const std::string& assistant, KVMode mode);
std::string prefix_digest(std::span<const uint8_t> bytes);

struct PrefixCacheConfig {
    std::filesystem::path directory;
    unsigned min_tokens = 256;
    size_t ram_bytes = 256ull << 20;
    size_t disk_bytes = 4ull << 30;
};
enum class PrefixSource { miss, live, ram, ssd };
const char* prefix_source_name(PrefixSource source);
struct PrefixMatch { unsigned length = 0; PrefixSource source = PrefixSource::miss; };
class PrefixCache {
public:
    PrefixCache(PrefixCacheConfig config, Digest fingerprint);
    ~PrefixCache();
    // Returns a committed prefix, or resets the engine on a miss. Never truncates a live SWA ring.
    PrefixMatch reuse(Engine& engine, std::span<const uint32_t> prompt);
    void save(Engine& engine);
    uint64_t hits() const;
    uint64_t restores() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace glimmer
