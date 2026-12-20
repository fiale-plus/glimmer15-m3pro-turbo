#include "prefix_cache.h"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sys/stat.h>
#include <unistd.h>

namespace glimmer {
namespace {
namespace fs = std::filesystem;
// Native little-endian v1 (Apple Silicon). Hash covers the header up to checksum and all body bytes.
struct Header {
    char magic[8];
    uint32_t version, position, anchor, pending_taps;
    uint64_t payload_size;
    Digest fingerprint, checksum;
};
static_assert(sizeof(Header)==96 && offsetof(Header,checksum)==64 && std::endian::native==std::endian::little);
constexpr uint32_t no_anchor = UINT32_MAX;
constexpr unsigned max_positions = 1048576;
class Sha256 {
    CC_SHA256_CTX ctx_;
public:
    Sha256() { CC_SHA256_Init(&ctx_); }
    void add(const void* ptr, size_t size) {
        auto bytes = static_cast<const uint8_t*>(ptr);
        while (size) {
            auto n = CC_LONG(std::min<size_t>(size, 1ull<<30));
            CC_SHA256_Update(&ctx_,bytes,n);
            bytes+=n; size-=n;
        }
    }
    void add(const std::string& str) { add(str.c_str(),str.size()+1); }
    Digest finish() { Digest out; CC_SHA256_Final(out.data(),&ctx_); return out; }
};
std::string hex(const Digest& digest) {
    constexpr char alphabet[] = "0123456789abcdef";
    std::string out;
    for (auto c : digest) { out += alphabet[c>>4]; out += alphabet[c&15]; }
    return out;
}
std::string key(std::span<const uint32_t> tokens, const Digest& fingerprint) {
    Sha256 sha;
    sha.add(fingerprint.data(), fingerprint.size());
    sha.add(tokens.data(),tokens.size_bytes());
    return hex(sha.finish());
}
Digest checksum(const Header& h, const PrefixState& s) {
    Sha256 sha;
    sha.add(&h,offsetof(Header,checksum));
    sha.add(s.tokens.data(),s.tokens.size()*sizeof(uint32_t));
    sha.add(s.payload.data(),s.payload.size());
    return sha.finish();
}
void hash_file(Sha256& sha, const fs::path& path) {
    std::ifstream in(path,std::ios::binary);
    if (!in) throw std::runtime_error("cannot fingerprint " + path.string());
    std::array<char, 16384> buf;
    sha.add(path.filename().string());
    while (in.read(buf.data(),buf.size()) || in.gcount()) sha.add(buf.data(),size_t(in.gcount()));
    if (!in.eof()) throw std::runtime_error("cannot fingerprint " + path.string());
}
void hash_checkpoint(Sha256& sha, const std::string& dir) {
    if (dir.empty()) { sha.add("no checkpoint"); return; }
    std::vector<fs::path> files;
    for (auto& f : fs::directory_iterator(dir))
        if (f.is_regular_file() && (f.path().extension()==".safetensors" || f.path().extension()==".json")) files.push_back(f.path());
    std::sort(files.begin(),files.end());
    for (const auto& p : files) {
        if (p.extension() != ".safetensors") { hash_file(sha,p); continue; }
        struct stat st{};
        if (stat(p.c_str(),&st)) throw std::runtime_error("cannot stat " + p.string());
        // Identity, size and ctime invalidate replaced or modified multi-GiB local weights
        // without reading them at every server start. This is not a content signature.
        sha.add(p.filename().string());
        sha.add(std::to_string(st.st_dev)); sha.add(std::to_string(st.st_ino)); sha.add(std::to_string(st.st_size));
        sha.add(std::to_string(st.st_ctimespec.tv_sec)); sha.add(std::to_string(st.st_ctimespec.tv_nsec));
    }
}
bool matches(std::span<const uint32_t> prefix, std::span<const uint32_t> prompt) {
    return prompt.size() >= prefix.size() && std::equal(prefix.begin(),prefix.end(),prompt.begin());
}
bool read_exact(std::istream& in, void* data, size_t size) {
    return bool(in.read(static_cast<char*>(data),std::streamsize(size)));
}
bool read_meta(std::ifstream& in, Header& h, std::vector<uint32_t>& tokens, uint64_t bytes, const Digest& fingerprint) {
    if (!read_exact(in,&h,sizeof(h)) || std::memcmp(h.magic,"GLPC0001",8) || h.version!=1 ||
        h.fingerprint!=fingerprint || !h.position || h.position>max_positions || h.pending_taps ||
        bytes < sizeof(h)+uint64_t(h.position)*4 || h.payload_size!=bytes-sizeof(h)-uint64_t(h.position)*4) return false;
    tokens.resize(h.position);
    return read_exact(in,tokens.data(),tokens.size()*4);
}
void write_atomic(const fs::path& path, const Digest& fingerprint, const PrefixState& state) {
    Header h{{'G','L','P','C','0','0','0','1'},1,uint32_t(state.tokens.size()),state.anchor.value_or(no_anchor),0,
             state.payload.size(),fingerprint,{}};
    h.checksum = checksum(h,state);
    std::string temp = path.string()+".tmp.XXXXXX";
    int fd = mkstemp(temp.data());
    if (fd < 0) throw std::runtime_error("cannot create prefix cache temporary file");
    FILE* out = fdopen(fd,"wb");
    bool ok = out && fwrite(&h,sizeof(h),1,out)==1 &&
              fwrite(state.tokens.data(),4,state.tokens.size(),out)==state.tokens.size() &&
              fwrite(state.payload.data(),1,state.payload.size(),out)==state.payload.size() &&
              fflush(out)==0 && fsync(fd)==0;
    if (out) ok = fclose(out)==0 && ok; else close(fd);
    if (ok && rename(temp.c_str(),path.c_str())==0) return;
    unlink(temp.c_str());
    throw std::runtime_error("cannot atomically publish prefix snapshot");
}
}

Digest prefix_fingerprint(const std::string& model, const std::string& assistant, KVMode mode) {
    Sha256 sha;
    sha.add("glimmer-engine-prefix-v1-stable-tiles");
    sha.add(kv_mode_name(mode));
    hash_checkpoint(sha,model); hash_checkpoint(sha,assistant);
    for (auto p : {GLIMMER_FQ4,GLIMMER_NORM,GLIMMER_KVQ4,GLIMMER_ATTN,GLIMMER_DFLASH,GLIMMER_SELECT}) hash_file(sha,p);
    return sha.finish();
}
std::string prefix_digest(std::span<const uint8_t> bytes) {
    Sha256 sha; sha.add(bytes.data(),bytes.size()); return hex(sha.finish());
}
const char* prefix_source_name(PrefixSource s) {
    switch (s) {
        case PrefixSource::live: return "live";
        case PrefixSource::ram: return "ram";
        case PrefixSource::ssd: return "ssd";
        default: return "miss";
    }
}
struct PrefixCache::Impl {
    struct Entry {
        std::vector<uint32_t> tokens;
        std::shared_ptr<const PrefixState> ram;
        size_t disk_size = 0;
        uint64_t ram_at = 0;
        fs::file_time_type disk_at{};
    };
    PrefixCacheConfig config;
    Digest fingerprint;
    std::map<std::string,Entry> entries;
    uint64_t clock=0, hit_count=0, restore_count=0;
    fs::path path(const std::string& id) const { return config.directory/(id+".glpc"); }
    Impl(PrefixCacheConfig cfg, Digest fp) : config(std::move(cfg)),fingerprint(fp) {
        if (config.directory.empty()) return;
        fs::create_directories(config.directory);
        for (auto& f : fs::directory_iterator(config.directory)) {
            std::error_code ec;
            if (f.path().extension()!=".glpc" || !f.is_regular_file(ec)) continue;
            auto id = f.path().stem().string();
            if (id.size()!=64 || id.find_first_not_of("0123456789abcdef")!=id.npos) continue;
            auto bytes = f.file_size(ec);
            if (ec) continue;
            auto mtime = f.last_write_time(ec);
            if (ec) continue;
            // Count even incompatible/corrupt cache files against the directory quota.
            auto& e = entries[id];
            e.disk_size=bytes; e.disk_at=mtime;
            std::ifstream in(f.path(),std::ios::binary);
            Header h{};
            if (!read_meta(in,h,e.tokens,bytes,fingerprint) || key(e.tokens,fingerprint)!=id) e.tokens.clear();
        }
        evict();
    }
    void evict() {
        size_t ram=0,disk=0;
        for (auto& [_,e] : entries) {
            if (e.ram) ram+=e.ram->payload.size()+e.ram->tokens.size()*4;
            disk+=e.disk_size;
        }
        while (ram>config.ram_bytes) {
            Entry* oldest=nullptr;
            for (auto& [_,e] : entries) if (e.ram && (!oldest || e.ram_at<oldest->ram_at)) oldest=&e;
            ram-=oldest->ram->payload.size()+oldest->ram->tokens.size()*4;
            oldest->ram.reset();
        }
        while (disk>config.disk_bytes) {
            auto oldest=entries.end();
            for (auto it=entries.begin(); it!=entries.end(); ++it)
                if (it->second.disk_size && (oldest==entries.end() || it->second.disk_at<oldest->second.disk_at)) oldest=it;
            std::error_code ec;
            fs::remove(path(oldest->first),ec);
            if (ec) { std::cerr << "prefix eviction failed: " << ec.message() << '\n'; break; }
            disk-=oldest->second.disk_size; oldest->second.disk_size=0;
        }
        std::erase_if(entries,[](const auto& pair){ return !pair.second.ram && !pair.second.disk_size; });
    }
    std::shared_ptr<const PrefixState> read(const std::string& id, const Entry& e) {
        std::ifstream in(path(id),std::ios::binary);
        Header h{};
        auto s = std::make_shared<PrefixState>();
        if (!read_meta(in,h,s->tokens,e.disk_size,fingerprint) || s->tokens!=e.tokens || h.payload_size>config.disk_bytes)
            throw std::runtime_error("snapshot metadata mismatch");
        if (h.anchor!=no_anchor) s->anchor=h.anchor;
        s->payload.resize(h.payload_size);
        if (!read_exact(in,s->payload.data(),s->payload.size()) || in.peek()!=EOF || checksum(h,*s)!=h.checksum)
            throw std::runtime_error("snapshot checksum mismatch");
        return s;
    }
};
PrefixCache::PrefixCache(PrefixCacheConfig c, Digest f) : impl_(std::make_unique<Impl>(std::move(c),f)) {}
PrefixCache::~PrefixCache() = default;
uint64_t PrefixCache::hits() const { return impl_->hit_count; }
uint64_t PrefixCache::restores() const { return impl_->restore_count; }
PrefixMatch PrefixCache::reuse(Engine& engine, std::span<const uint32_t> prompt) {
    auto& d=*impl_;
    unsigned live = engine.seq_len();
    if (!matches(engine.committed_tokens(),prompt) || (live==prompt.size() && !engine.pending_anchor())) live=0;
    std::vector<decltype(d.entries.begin())> candidates;
    for (auto it=d.entries.begin(); it!=d.entries.end(); ++it)
        if (it->second.tokens.size()>live && matches(it->second.tokens,prompt)) candidates.push_back(it);
    std::sort(candidates.begin(),candidates.end(),[](auto a,auto b){return a->second.tokens.size()>b->second.tokens.size();});
    for (auto it : candidates) {
        auto& [id,e]=*it;
        auto source=e.ram ? PrefixSource::ram : PrefixSource::ssd;
        try {
            auto s=e.ram ? e.ram : d.read(id,e);
            if (s->tokens.size()==prompt.size() && !s->anchor) continue;
            engine.restore(*s);
            e.ram=std::move(s); e.ram_at=++d.clock;
            if (e.disk_size) {
                std::error_code ec;
                auto now=fs::file_time_type::clock::now();
                fs::last_write_time(d.path(id),now,ec);
                if (!ec) e.disk_at=now;
            }
            unsigned len=engine.seq_len();
            ++d.hit_count; ++d.restore_count;
            d.evict();
            return {len,source};
        } catch (const std::exception& ex) {
            std::cerr << "ignoring prefix " << id << ": " << ex.what() << '\n';
            e.tokens.clear(); e.ram.reset();
        }
    }
    if (live) { ++d.hit_count; return {live,PrefixSource::live}; }
    engine.reset();
    return {};
}
void PrefixCache::save(Engine& engine) {
    auto& d=*impl_;
    if (!engine.prompt_only() || !engine.seq_len() || engine.seq_len()<d.config.min_tokens ||
        (!d.config.ram_bytes && (!d.config.disk_bytes || d.config.directory.empty()))) return;
    auto id=key(engine.committed_tokens(),d.fingerprint);
    auto& e=d.entries[id];
    if ((e.ram || e.disk_size) && !e.tokens.empty()) return;
    auto s=std::make_shared<PrefixState>(engine.snapshot());
    e.tokens=s->tokens; e.ram=s; e.ram_at=++d.clock;
    size_t bytes=sizeof(Header)+s->tokens.size()*4+s->payload.size();
    if (!d.config.directory.empty() && bytes<=d.config.disk_bytes) {
        try {
            write_atomic(d.path(id),d.fingerprint,*s);
            e.disk_size=bytes; e.disk_at=fs::file_time_type::clock::now();
        } catch (const std::exception& ex) { std::cerr << "prefix save failed: " << ex.what() << '\n'; }
    }
    d.evict();
}
} // namespace glimmer
