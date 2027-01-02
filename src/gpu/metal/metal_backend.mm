// Native Metal 3/4 context implementation (Objective-C++, Apple Silicon only).
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu/metal/metal_backend.h"

#include <atomic>
#include <utility>

namespace kirari::gpu::metal {

struct MetalContext::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLSharedEvent> timeline = nil;
  id<MTLHeap> heap = nil;
  CVMetalTextureCacheRef texture_cache = nullptr;
  std::atomic<std::uint64_t> ticket{0};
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

}  // namespace kirari::gpu::metal
