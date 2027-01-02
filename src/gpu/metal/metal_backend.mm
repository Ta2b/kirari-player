// Native Metal 3/4 context, pipeline cache, and indirect command graph implementation (Apple Silicon).
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu/metal/metal_backend.h"

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace kirari::gpu::metal {
namespace {

std::string pipeline_cache_key(std::string_view name, std::span<const MetalFunctionConstant> constants) {
  std::string key(name);
  for (const auto& c : constants) {
    key.push_back('|');
    key += std::to_string(c.index);
    key.push_back('=');
    key += std::to_string(c.u32_value);
  }
  return key;
}

}  // namespace

struct MetalContext::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLSharedEvent> timeline = nil;
  id<MTLHeap> heap = nil;
  CVMetalTextureCacheRef texture_cache = nullptr;
  std::atomic<std::uint64_t> ticket{0};
  std::mutex pipeline_mutex;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
};

std::expected<MetalContext*, Refusal> MetalContext::create(std::string_view metallib_path) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      return std::unexpected(
          Refusal{.code = RefusalCode::DeviceMismatch, .detail = "No Metal device available"});
    }
    auto* ctx = new MetalContext();
    ctx->impl_ = new Impl();
    ctx->impl_->device = device;
    ctx->impl_->queue = [device newCommandQueue];
    ctx->impl_->timeline = [device newSharedEvent];

    if (!metallib_path.empty()) {
      NSString* path = [[NSString alloc] initWithBytes:metallib_path.data()
                                                length:metallib_path.size()
                                              encoding:NSUTF8StringEncoding];
      NSURL* url = [NSURL fileURLWithPath:path];
      NSError* err = nil;
      ctx->impl_->library = [device newLibraryWithURL:url error:&err];
      if (ctx->impl_->library == nil) {
        std::string msg = err != nil ? [[err localizedDescription] UTF8String] : "metallib load failed";
        delete ctx;
        return std::unexpected(Refusal{.code = RefusalCode::LibraryUnavailable, .detail = std::move(msg)});
      }
    }

    CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, device, nullptr, &ctx->impl_->texture_cache);

    MTLHeapDescriptor* hd = [[MTLHeapDescriptor alloc] init];
    hd.storageMode = MTLStorageModePrivate;
    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    hd.size = 64ULL * 1024ULL * 1024ULL;
    ctx->impl_->heap = [device newHeapWithDescriptor:hd];

    ctx->caps_.device_name = [[device name] UTF8String];
    ctx->caps_.simdgroup_half8x8 = [device supportsFamily:MTLGPUFamilyApple7];
    ctx->caps_.indirect_command_buffers = [device supportsFamily:MTLGPUFamilyApple7];
    ctx->caps_.metal4_tensors = [device supportsFamily:MTLGPUFamilyApple10];
    ctx->caps_.recommended_working_set_bytes =
        static_cast<std::uint64_t>([device recommendedMaxWorkingSetSize]);
    return ctx;
  }
}

MetalContext::~MetalContext() {
  if (impl_ != nullptr) {
    if (impl_->texture_cache != nullptr) CFRelease(impl_->texture_cache);
    delete impl_;
  }
}

std::expected<void*, Refusal> MetalContext::alloc_ring_buffer(std::size_t bytes, bool host_visible) {
  @autoreleasepool {
    const MTLResourceOptions opts = host_visible ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
    id<MTLBuffer> buf = host_visible || impl_->heap == nil
                            ? [impl_->device newBufferWithLength:bytes options:opts]
                            : [impl_->heap newBufferWithLength:bytes options:opts];
    if (buf == nil) {
      return std::unexpected(
          Refusal{.code = RefusalCode::GpuMemoryExhausted, .detail = "MTLBuffer allocation failed"});
    }
    return (__bridge_retained void*)buf;
  }
}

std::uint64_t MetalContext::next_ticket() {
  return impl_->ticket.fetch_add(1, std::memory_order_relaxed) + 1;
}

bool MetalContext::wait_ticket(std::uint64_t ticket, std::uint64_t timeout_ns) {
  return [impl_->timeline waitUntilSignaledValue:ticket timeoutMS:timeout_ns / 1000000ULL];
}

std::expected<void*, Refusal> MetalContext::pipeline_for(std::string_view kernel_name,
                                                         std::span<const MetalFunctionConstant> constants) {
  @autoreleasepool {
    if (impl_->library == nil) {
      return std::unexpected(
          Refusal{.code = RefusalCode::LibraryUnavailable, .detail = "Metal library not loaded"});
    }
    const std::string key = pipeline_cache_key(kernel_name, constants);
    {
      std::lock_guard lock(impl_->pipeline_mutex);
      if (auto it = impl_->pipelines.find(key); it != impl_->pipelines.end()) {
        return (__bridge void*)it->second;
      }
    }

    NSString* ns_name = [[NSString alloc] initWithBytes:kernel_name.data()
                                                 length:kernel_name.size()
                                               encoding:NSUTF8StringEncoding];
    id<MTLFunction> fn = nil;
    NSError* err = nil;
    if (constants.empty()) {
      fn = [impl_->library newFunctionWithName:ns_name];
    } else {
      MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
      for (const auto& c : constants) {
        [cv setConstantValue:&c.u32_value type:MTLDataTypeUInt atIndex:c.index];
      }
      fn = [impl_->library newFunctionWithName:ns_name constantValues:cv error:&err];
    }
    if (fn == nil) {
      std::string msg = err != nil ? [[err localizedDescription] UTF8String]
                                   : ("Metal function not found: " + std::string(kernel_name));
      return std::unexpected(Refusal{.code = RefusalCode::ShaderFailed, .detail = std::move(msg)});
    }

    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.supportIndirectCommandBuffers = YES;
    id<MTLComputePipelineState> pso = [impl_->device newComputePipelineStateWithDescriptor:desc
                                                                                   options:MTLPipelineOptionNone
                                                                                reflection:nil
                                                                                     error:&err];
    if (pso == nil) {
      std::string msg = err != nil ? [[err localizedDescription] UTF8String] : "Metal pipeline failed";
      return std::unexpected(Refusal{.code = RefusalCode::ShaderFailed, .detail = std::move(msg)});
    }

    std::lock_guard lock(impl_->pipeline_mutex);
    impl_->pipelines.emplace(key, pso);
    return (__bridge void*)pso;
  }
}

std::expected<void*, Refusal> MetalContext::create_indirect_graph(std::uint32_t max_dispatches) {
  @autoreleasepool {
    MTLIndirectCommandBufferDescriptor* desc = [[MTLIndirectCommandBufferDescriptor alloc] init];
    desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    desc.inheritBuffers = NO;
    desc.inheritPipelineState = NO;
    desc.maxKernelBufferBindCount = 8;
    id<MTLIndirectCommandBuffer> icb =
        [impl_->device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:max_dispatches options:0];
    if (icb == nil) {
      return std::unexpected(
          Refusal{.code = RefusalCode::FeatureUnavailable, .detail = "MTLIndirectCommandBuffer unavailable"});
    }
    return (__bridge_retained void*)icb;
  }
}

std::expected<void, Refusal> MetalContext::encode_indirect_graph(
    void* icb_ptr, std::span<const MetalDispatchSpec> dispatches) {
  @autoreleasepool {
    id<MTLIndirectCommandBuffer> icb = (__bridge id<MTLIndirectCommandBuffer>)icb_ptr;
    if (icb == nil) {
      return std::unexpected(
          Refusal{.code = RefusalCode::InputMismatch, .detail = "Null MTLIndirectCommandBuffer"});
    }
    [icb resetWithRange:NSMakeRange(0, dispatches.size())];
    for (std::size_t i = 0; i < dispatches.size(); ++i) {
      const auto& d = dispatches[i];
      auto pso_res = pipeline_for(d.kernel_name);
      if (!pso_res) return std::unexpected(pso_res.error());
      id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_res.value();
      id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:i];
      [cmd setComputePipelineState:pso];
      for (std::size_t b = 0; b < d.buffers.size(); ++b) {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)d.buffers[b];
        [cmd setKernelBuffer:buf offset:0 atIndex:b];
      }
      if (d.push_bytes != nullptr && d.push_size > 0) {
        id<MTLBuffer> param_buf = [impl_->device newBufferWithBytes:d.push_bytes
                                                             length:d.push_size
                                                            options:MTLResourceStorageModeShared];
        [cmd setKernelBuffer:param_buf offset:0 atIndex:d.buffers.size()];
      }
      [cmd setBarrier];
      [cmd concurrentDispatchThreadgroups:MTLSizeMake(d.grid_x, d.grid_y, d.grid_z)
                    threadsPerThreadgroup:MTLSizeMake(d.tg_x, d.tg_y, d.tg_z)];
    }
    return {};
  }
}

std::expected<std::uint64_t, Refusal> MetalContext::submit_indirect_graph(void* icb_ptr,
                                                                          std::uint32_t dispatch_count,
                                                                          std::uint64_t wait_value) {
  @autoreleasepool {
    id<MTLIndirectCommandBuffer> icb = (__bridge id<MTLIndirectCommandBuffer>)icb_ptr;
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    if (cb == nil || icb == nil) {
      return std::unexpected(
          Refusal{.code = RefusalCode::DeviceLost, .detail = "Metal command buffer unavailable"});
    }
    if (wait_value > 0) {
      [cb encodeWaitForEvent:impl_->timeline value:wait_value];
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, dispatch_count)];
    [enc endEncoding];
    const std::uint64_t sig = next_ticket();
    [cb encodeSignalEvent:impl_->timeline value:sig];
    [cb commit];
    return sig;
  }
}

}  // namespace kirari::gpu::metal
