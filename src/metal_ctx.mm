#import <Foundation/Foundation.h>
#include "metal_ctx.h"
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unistd.h>

namespace glimmer {
static std::runtime_error error(const std::string& msg, NSError* detail = nil) {
    return std::runtime_error(detail ? msg + ": " + detail.localizedDescription.UTF8String : msg);
}

MetalCtx::MetalCtx(const char* shader) : MetalCtx({shader}) {}

MetalCtx::MetalCtx(std::initializer_list<const char*> shaders) {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_.hasUnifiedMemory || ![device_ supportsFamily:MTLGPUFamilyMetal4])
        throw error("a unified-memory Metal 4 GPU is required");
    queue_ = [device_ newMTL4CommandQueue];
    allocator_ = [device_ newCommandAllocator];
    cb_ = [device_ newCommandBuffer];
    done_ = dispatch_semaphore_create(0);
    NSError* e = nil;
    auto* td = [MTL4ArgumentTableDescriptor new];
    td.maxBufferBindCount = 6;
    td.initializeBindings = YES;
    table_ = [device_ newArgumentTableWithDescriptor:td error:&e];
    if (!queue_ || !allocator_ || !cb_ || !table_) throw error("Metal 4 initialization failed", e);
    residency_ = [device_ newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
    if (!residency_) throw error("residency set creation failed", e);
    [queue_ addResidencySet:residency_];
    compiler_ = [device_ newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
    if (!compiler_) throw error("Metal 4 compiler creation failed", e);
    auto* source = [NSMutableString new];
    for (auto shader : shaders) {
        NSString* part = [NSString stringWithContentsOfFile:@(shader) encoding:NSUTF8StringEncoding error:&e];
        if (!part) throw error(std::string("cannot read MSL source: ") + shader, e);
        [source appendFormat:@"\n#line 1 \"%s\"\n%@\n", shader, part];
    }
    auto* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_0;
    opts.mathMode = MTLMathModeFast;
    auto* ld = [MTL4LibraryDescriptor new];
    ld.source = source;
    ld.options = opts;
    library_ = [compiler_ newLibraryWithDescriptor:ld error:&e];
    if (!library_) throw error("MSL compilation failed", e);
}

id<MTLComputePipelineState> MetalCtx::pipeline(const std::string& entry,
                                               const std::initializer_list<uint32_t>& constants) {
    std::string key = entry;
    for (auto v : constants) key += ":" + std::to_string(v);
    if (const auto i = psos_.find(key); i != psos_.end()) return i->second;
    auto* fn = [MTL4LibraryFunctionDescriptor new];
    fn.name = @(entry.c_str());
    fn.library = library_;
    auto* pd = [MTL4ComputePipelineDescriptor new];
    pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    pd.label = @(key.c_str());
    pd.computeFunctionDescriptor = fn;
    if (constants.size()) {
        auto* cv = [MTLFunctionConstantValues new];
        unsigned index = 0;
        for (auto v : constants) [cv setConstantValue:&v type:MTLDataTypeUInt atIndex:index++];
        auto* spec = [MTL4SpecializedFunctionDescriptor new];
        spec.functionDescriptor = fn;
        spec.constantValues = cv;
        pd.computeFunctionDescriptor = spec;
    }
    NSError* e = nil;
    auto pso = [compiler_ newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&e];
    if (!pso || pso.threadExecutionWidth != 32) throw error("pipeline failed: " + key, e);
    return psos_.emplace(key, pso).first->second;
}

GpuView MetalCtx::wrap(const void* ptr, size_t bytes) {
    const size_t page = getpagesize(), offset = uintptr_t(ptr) % page;
    const size_t length = ((offset + bytes + page - 1) / page) * page;
    auto buf = [device_ newBufferWithBytesNoCopy:const_cast<char*>(static_cast<const char*>(ptr) - offset)
                                         length:length options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf) throw error("cannot wrap mmap tensor without copying");
    [residency_ addAllocation:buf];
    return {buf, buf.gpuAddress + offset};
}

id<MTLBuffer> MetalCtx::buffer(size_t bytes) {
    auto buf = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) throw error("cannot allocate shared buffer");
    [residency_ addAllocation:buf];
    return buf;
}

void MetalCtx::commit_residency() { [residency_ commit]; }

Timing MetalCtx::run(const Dispatch& d) { return run(std::span(&d, 1)); }

Timing MetalCtx::run(std::span<const Dispatch> commands) {
    if (commands.empty()) throw error("empty command buffer");
    @autoreleasepool {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        [allocator_ reset];
        [cb_ beginCommandBufferWithAllocator:allocator_];
        auto enc = [cb_ computeCommandEncoder];
        std::array<uint64_t, 6> bound{};
        for (const auto& d : commands) {
            if (&d != commands.data() && d.barrier_before)
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionDevice];
            for (unsigned i = 0; i < d.bindings.size(); ++i)
                if (d.bindings[i] && d.bindings[i] != bound[i]) {
                    [table_ setAddress:d.bindings[i] atIndex:i];
                    bound[i] = d.bindings[i];
                }
            [enc setComputePipelineState:d.pso];
            [enc setArgumentTable:table_];
            if (d.scratch) [enc setThreadgroupMemoryLength:d.scratch atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(d.groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(d.threads, 1, 1)];
        }
        [enc endEncoding];
        [cb_ endCommandBuffer];
        auto* opts = [MTL4CommitOptions new];
        auto sem = done_;
        __block double gpu = 0;
        __block NSError* problem;
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            problem = feedback.error;
            gpu = 1000 * (feedback.GPUEndTime - feedback.GPUStartTime);
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> batch[] = {cb_};
        [queue_ commit:batch count:1 options:opts];
        if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 60ll * NSEC_PER_SEC))) {
            // Resources including read-only mappings may still be in use; don't unwind them.
            std::fputs("Metal 4 completion timeout\n", stderr);
            std::_Exit(2);
        }
        const double wall = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (problem) throw error("Metal 4 dispatch failed", problem);
        if (!std::isfinite(gpu) || gpu <= 0) throw error("Metal 4 returned invalid GPU timestamps");
        return {gpu, wall};
    }
}
} // namespace glimmer
