#pragma once
#import <Metal/Metal.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <span>
#include <initializer_list>
#include <unordered_map>

namespace glimmer {
struct GpuView {
    id<MTLBuffer> buffer;
    uint64_t address;
};
struct Timing { double gpu_ms, wall_ms; };
struct Dispatch {
    id<MTLComputePipelineState> pso;
    std::array<uint64_t, 6> bindings;
    unsigned groups, threads, scratch;
    bool barrier_before = true;
};

// A synchronous, single-in-flight Metal 4 queue. Buffer views must outlive dispatch.
class MetalCtx {
public:
    explicit MetalCtx(const char* shader);
    MetalCtx(std::initializer_list<const char*> shaders);
    id<MTLDevice> device() const { return device_; }
    GpuView wrap(const void* ptr, size_t bytes);
    id<MTLBuffer> buffer(size_t bytes);
    void commit_residency();
    id<MTLComputePipelineState> pipeline(const std::string& entry,
                                         const std::initializer_list<uint32_t>& constants = {});
    Timing run(const Dispatch& d);
    Timing run(std::span<const Dispatch> commands);
private:
    id<MTLDevice> device_;
    id<MTL4CommandQueue> queue_;
    id<MTL4CommandAllocator> allocator_;
    id<MTL4CommandBuffer> cb_;
    id<MTL4ArgumentTable> table_;
    id<MTLResidencySet> residency_;
    id<MTL4Compiler> compiler_;
    id<MTLLibrary> library_;
    dispatch_semaphore_t done_;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos_;
};
} // namespace glimmer
