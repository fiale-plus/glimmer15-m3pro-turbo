#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace glimmer {
struct Tensor {
    const uint8_t* data;
    size_t bytes;
    std::string dtype;
    std::vector<int64_t> shape;
};

// Owns the read-only mappings. Keep alive until all Metal views are released.
class Safetensors {
public:
    Safetensors() = default;
    ~Safetensors();
    Safetensors(const Safetensors&) = delete;
    Safetensors& operator=(const Safetensors&) = delete;
    void open(const std::filesystem::path& dir, const std::vector<std::string>& names, bool single = false);
    const Tensor& at(const std::string& name) const;
    std::vector<std::string> mapped_files() const;
private:
    struct Mapping { std::string file; const uint8_t* base; size_t size; };
    std::vector<Mapping> maps_;
    std::map<std::string, Tensor> tensors_;
};
} // namespace glimmer
