#include "safetensors.h"
#include "json_mini.h"
#include <cstring>
#include <fstream>
#include <sstream>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace glimmer {
static jm::Value json_file(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream s;
    s << file.rdbuf();
    return jm::parse(s.str());
}

Safetensors::~Safetensors() {
    for (const auto& m : maps_) munmap(const_cast<uint8_t*>(m.base), m.size);
}

void Safetensors::open(const std::filesystem::path& dir, const std::vector<std::string>& names, bool single) {
    if (!maps_.empty()) throw std::runtime_error("model already opened");
    const auto config = json_file(dir / "packed_quant_config.json");
    const auto& q = single ? config : config.get("language_model");
    if (!(single ? q.get("format").as_str() : q.get("scheme").as_str()).starts_with("fractional_q4") ||
        q.get("group_size").as_int() != 256 || q.get("quant_axis").as_int() != -1 ||
        q.get("packing_order").as_str() != "low_nibble_even_col" || q.get("code_dtype").as_str() != "uint4")
        throw std::runtime_error("expected fractional_q4, gs=256, low nibble even column");
    std::map<std::string, std::vector<std::string>> files;
    if (single) {
        files.emplace("model.safetensors", names);
    } else {
        const auto index = json_file(dir / "model.safetensors.index.json");
        const auto& wm = index.get("weight_map");
        // Resolve only the requested language tensors, and allowlist text shards BEFORE any open().
        for (const auto& name : names) {
            if (name.starts_with("model.vision_")) throw std::runtime_error("vision tensor rejected: " + name);
            const auto& file = wm.get(name).as_str();
            if (file != "model-00001-of-00004.safetensors" && file != "model-00002-of-00004.safetensors" &&
                file != "model-00003-of-00004.safetensors") throw std::runtime_error("non-text shard rejected: " + file);
            files[file].push_back(name);
        }
    }
    maps_.reserve(files.size());
    for (const auto& [file, tensors] : files) {
        const auto path = dir / file;
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("open failed: " + path.string());
        struct stat st{};
        if (fstat(fd, &st) || st.st_size < 8) {
            ::close(fd);
            throw std::runtime_error("invalid shard: " + path.string());
        }
        const size_t size = st.st_size;
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed: " + path.string());
        const auto* base = static_cast<const uint8_t*>(p);
        maps_.push_back({file, base, size});
        uint64_t len;
        std::memcpy(&len, base, 8);
        if (len > size - 8 || len > 100'000'000) throw std::runtime_error("invalid safetensors header: " + file);
        const auto header = jm::parse(reinterpret_cast<const char*>(base + 8), len);
        const size_t start = 8 + len;
        for (const auto& name : tensors) {
            const auto& t = header.get(name);
            const auto& range = t.get("data_offsets");
            const auto b = range.at(0).as_int(), e = range.at(1).as_int();
            if (b < 0 || e < b || uint64_t(e) > size - start) throw std::runtime_error("invalid offsets: " + name);
            Tensor tensor{base + start + b, size_t(e-b), t.get("dtype").as_str(), {}};
            for (const auto& dim : t.get("shape").arr) tensor.shape.push_back(dim.as_int());
            tensors_.emplace(name, std::move(tensor));
        }
    }
}

const Tensor& Safetensors::at(const std::string& name) const { return tensors_.at(name); }
std::vector<std::string> Safetensors::mapped_files() const {
    std::vector<std::string> files;
    for (const auto& m : maps_) files.push_back(m.file);
    return files;
}
} // namespace glimmer
