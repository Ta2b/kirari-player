// Native Metal 3/4 context, pipeline cache, indirect command graph, KernelOps, Engine, and Backend
// implementation for Apple Silicon (M1-M5).
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include "gpu/metal/metal_backend.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/log.h"
#include "kernels/ref/frame_stats.h"
#include "kernels/ref/half.h"
#include "kernels/spec/color.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"
#include "lower/import.h"
#include "lower/ir.h"
#include "lower/passes.h"
#include "lower/shape.h"

namespace kirari::gpu::metal {
namespace {

// --- RAII wrapper for retained Objective-C objects stored in C++ structs (safe under ARC & MRC) ---
struct RetainedObj {
  void* ptr = nullptr;
  RetainedObj() = default;
  explicit RetainedObj(void* retained) : ptr(retained) {}
  ~RetainedObj() { reset(); }
  RetainedObj(const RetainedObj&) = delete;
  RetainedObj& operator=(const RetainedObj&) = delete;
  RetainedObj(RetainedObj&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
  RetainedObj& operator=(RetainedObj&& o) noexcept {
    if (this != &o) {
      reset();
      ptr = std::exchange(o.ptr, nullptr);
    }
    return *this;
  }
  void reset() {
    if (ptr != nullptr) {
      CFRelease(ptr);
      ptr = nullptr;
    }
  }
  id<MTLBuffer> as_buffer() const { return (__bridge id<MTLBuffer>)ptr; }
  id<MTLIndirectCommandBuffer> as_icb() const { return (__bridge id<MTLIndirectCommandBuffer>)ptr; }
};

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

std::filesystem::path locate_metallib_beside_plugin() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&create_metal_backend), &info) != 0 && info.dli_fname != nullptr) {
    const std::filesystem::path dir = std::filesystem::path(info.dli_fname).parent_path();
    const auto beside = dir / "kirari_metal.metallib";
    if (std::filesystem::exists(beside)) return beside;
    const auto resources = dir.parent_path() / "Resources" / "kirari_metal.metallib";
    if (std::filesystem::exists(resources)) return resources;
  }
  return {};
}

inline std::uint32_t div_up(std::uint32_t a, std::uint32_t b) { return (a + b - 1u) / b; }

inline std::uint32_t activation_code(lower::Activation act) {
  switch (act) {
    case lower::Activation::None:
      return 0u;
    case lower::Activation::Relu:
      return 1u;
    case lower::Activation::LeakyRelu:
      return 2u;
    case lower::Activation::PRelu:
      return 3u;
    case lower::Activation::Sigmoid:
      return 4u;
    case lower::Activation::Tanh:
      return 5u;
    case lower::Activation::Clip:
      return 6u;
  }
  return 0u;
}

inline std::uint16_t float_to_half_bits(float v) {
  __fp16 h = static_cast<__fp16>(v);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

inline std::int8_t quant_s8_host(float v, float inv_scale) {
  const float q = std::clamp(std::rint(v * inv_scale), -127.0F, 127.0F);
  return static_cast<std::int8_t>(q);
}

inline std::uint64_t hash_key(std::string_view a, std::string_view b, const Shape& s) {
  std::uint64_t h = 0xCBF2'9CE4'8422'2325ULL;
  auto mix = [&](std::uint64_t v) {
    h ^= v;
    h *= 0x0000'0100'0000'01B3ULL;
  };
  for (unsigned char c : a) mix(c);
  mix(0xFF);
  for (unsigned char c : b) mix(c);
  for (std::int64_t d : s.dims) mix(static_cast<std::uint64_t>(d));
  return h;
}

// --- Parameter structs (must match MSL structs identically) ---
struct ConvParams {
  std::uint32_t h_in, w_in, h_out, w_out, c_in, c_out, kh, kw, sh, sw, dh, dw, pt, pl, act;
  float alpha, lo, hi;
  std::uint32_t has_residual;
};
struct DepthwiseParams {
  std::uint32_t h_in, w_in, h_out, w_out, channels, kh, kw, sh, sw, dh, dw, pt, pl, act;
  float alpha, lo, hi;
  std::uint32_t has_residual;
};
struct WinogradParams {
  std::uint32_t h, w, c_in, c_out, act;
  float alpha, lo, hi;
  std::uint32_t has_residual;
};
struct DirectConvParams {
  std::uint32_t n, c_in, h_in, w_in, c_out, h_out, w_out, kh, kw, sh, sw, dh, dw, pt, pl, groups, act;
  float alpha, lo, hi, in_slope;
  std::uint32_t has_residual, has_gate, has_bias, space, space_mode, in_nhwc, out_nhwc;
};
struct ConvTransposeParams {
  std::uint32_t n, c_in, h_in, w_in, c_out, h_out, w_out, kh, kw, sh, sw, dh, dw, pt, pl, groups, has_bias;
};
struct MatMulParams {
  std::uint32_t batches, m, n, k, stride_a, stride_b, stride_c;
};
struct LayerNormParams {
  std::uint32_t rows, cols;
  float eps;
  std::uint32_t has_bias;
};
struct InstanceNormParams {
  std::uint32_t n, c, hw;
  float eps;
  std::uint32_t relu;
};
struct SoftmaxParams {
  std::uint32_t rows, cols;
};
struct ElementwiseParams {
  std::uint32_t count, op;
  float alpha;
};
struct BinaryParams {
  std::uint32_t count, op, b_stride_mode, c, hw;
};
struct UnaryParams {
  std::uint32_t count, op;
  float lo, hi;
  std::uint32_t c, hw;
};
struct CopySliceParams {
  std::uint32_t n, c_in, c_out, c_offset, hw;
};
struct SpaceBlockParams {
  std::uint32_t n, c_in, h_in, w_in, block, mode;
};
struct ResizeParams {
  std::uint32_t n, c, h_in, w_in, h_out, w_out, mode, coord;
};
struct PadParams {
  std::uint32_t n, c, h_in, w_in, h_out, w_out;
  std::int32_t pt, pl;
  std::uint32_t mode;
  float value;
};
struct GridSampleExParams {
  std::uint32_t n, c, h_in, w_in, h_out, w_out, mode, padding, align_corners, grid_nchw;
};
struct LayoutParams {
  std::uint32_t n, c_real, c_pad, h, w, to_nhwc;
};
struct CastParams {
  std::uint32_t count;
};
struct IngestParams {
  std::uint32_t src_w, src_h, dst_w, dst_h, y_stride_elems, c_stride_elems, matrix, range, is_10bit,
      is_planar;
};
struct ResampleParams {
  std::uint32_t in_w, in_h, out_w, out_h, channels;
};
struct RifeInputParams {
  std::uint32_t img_w, img_h, pad_w, pad_h, left, top, planes, mode;
  float t;
};
struct RifeCropParams {
  std::uint32_t img_w, img_h, pad_w, pad_h, left, top;
};
struct WarpBlendParams {
  std::uint32_t w, h, fw, fh;
  std::int32_t win_x, win_y, win_w, win_h;
  float t;
  std::uint32_t at_instant, catmull_rom;
};
struct RingParams {
  std::uint32_t w, h, stride_pixels;
};
struct SoftSplatParams {
  std::uint32_t c, h, w;
  float s;
};
struct PairDiffParams {
  std::uint32_t w, h, blocks_x;
  float kr, kb, levels;
};
struct FlowMaxParams {
  std::uint32_t plane_width, plane_height, area_x, area_y, area_width, area_height;
};

// Host weight packing helpers.
std::vector<std::uint16_t> pack_conv_weights_simdgroup_f16(const lower::Value& w, std::int64_t c_out,
                                                           std::int64_t c_in, std::int64_t kh,
                                                           std::int64_t kw) {
  const std::int64_t tiles_o = c_out / 8;
  const std::int64_t tiles_c = c_in / 8;
  const std::int64_t taps = kh * kw;
  std::vector<std::uint16_t> out(static_cast<std::size_t>(tiles_o * tiles_c * taps * 64), 0);
  for (std::int64_t ot = 0; ot < tiles_o; ++ot) {
    for (std::int64_t it = 0; it < tiles_c; ++it) {
      for (std::int64_t r = 0; r < kh; ++r) {
        for (std::int64_t c = 0; c < kw; ++c) {
          const std::int64_t tap = r * kw + c;
          const std::size_t dst_base = static_cast<std::size_t>((ot * tiles_c + it) * taps + tap) * 64;
          for (std::int64_t oc8 = 0; oc8 < 8; ++oc8) {
            const std::int64_t oc = ot * 8 + oc8;
            for (std::int64_t ic8 = 0; ic8 < 8; ++ic8) {
              const std::int64_t ic = it * 8 + ic8;
              const std::size_t src_idx =
                  static_cast<std::size_t>(((oc * c_in + ic) * kh + r) * kw + c);
              out[dst_base + static_cast<std::size_t>(oc8 * 8 + ic8)] =
                  float_to_half_bits(w.f[src_idx]);
            }
          }
        }
      }
    }
  }
  return out;
}

std::pair<std::vector<std::int8_t>, std::vector<float>> pack_conv_weights_dot4_i8(
    const lower::Value& w, std::int64_t c_out, std::int64_t c_in, std::int64_t kh, std::int64_t kw) {
  const std::int64_t tiles_o = c_out / 16;
  const std::int64_t tiles_c = c_in / 16;
  const std::int64_t taps = kh * kw;
  std::vector<float> scales(static_cast<std::size_t>(c_out), 1.0F / 127.0F);
  std::vector<std::int8_t> out(static_cast<std::size_t>(tiles_o * tiles_c * taps * 256), 0);
  for (std::int64_t oc = 0; oc < c_out; ++oc) {
    float mx = 1.0F / 256.0F;
    const std::size_t base = static_cast<std::size_t>(oc * c_in * taps);
    for (std::int64_t i = 0; i < c_in * taps; ++i) {
      mx = std::max(mx, std::fabs(w.f[base + static_cast<std::size_t>(i)]));
    }
    scales[static_cast<std::size_t>(oc)] = mx / 127.0F;
  }
  for (std::int64_t ot = 0; ot < tiles_o; ++ot) {
    for (std::int64_t it = 0; it < tiles_c; ++it) {
      for (std::int64_t tap = 0; tap < taps; ++tap) {
        const std::size_t dst_base = static_cast<std::size_t>((ot * tiles_c + it) * taps + tap) * 256;
        for (std::int64_t oc16 = 0; oc16 < 16; ++oc16) {
          const std::int64_t oc = ot * 16 + oc16;
          const float inv = 1.0F / scales[static_cast<std::size_t>(oc)];
          for (std::int64_t ic16 = 0; ic16 < 16; ++ic16) {
            const std::int64_t ic = it * 16 + ic16;
            const std::size_t src_idx = static_cast<std::size_t>((oc * c_in + ic) * taps + tap);
            out[dst_base + static_cast<std::size_t>(oc16 * 16 + ic16)] =
                quant_s8_host(w.f[src_idx], inv);
          }
        }
      }
    }
  }
  return {std::move(out), std::move(scales)};
}

// Winograd F(2x2, 3x3) filter transform G * W * G^T packed as [16][COUT/8][CIN/8][8 oc][8 ic] half.
std::vector<std::uint16_t> pack_winograd_f2x2_weights(const lower::Value& w, std::int64_t c_out,
                                                      std::int64_t c_in) {
  const std::int64_t tiles_o = c_out / 8;
  const std::int64_t tiles_c = c_in / 8;
  std::vector<std::uint16_t> out(static_cast<std::size_t>(16 * tiles_o * tiles_c * 64), 0);
  for (std::int64_t oc = 0; oc < c_out; ++oc) {
    const std::int64_t ot = oc / 8;
    const std::int64_t oc8 = oc % 8;
    for (std::int64_t ic = 0; ic < c_in; ++ic) {
      const std::int64_t it = ic / 8;
      const std::int64_t ic8 = ic % 8;
      float g[3][3];
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          const std::size_t idx = static_cast<std::size_t>(((oc * c_in + ic) * 3 + r) * 3 + c);
          g[r][c] = w.f[idx];
        }
      }
      // G * g (4 x 3)
      float gg[4][3];
      for (int c = 0; c < 3; ++c) {
        gg[0][c] = g[0][c];
        gg[1][c] = 0.5F * (g[0][c] + g[1][c] + g[2][c]);
        gg[2][c] = 0.5F * (g[0][c] - g[1][c] + g[2][c]);
        gg[3][c] = g[2][c];
      }
      // (G * g) * G^T (4 x 4)
      for (int r = 0; r < 4; ++r) {
        const float u[4] = {
            gg[r][0],
            0.5F * (gg[r][0] + gg[r][1] + gg[r][2]),
            0.5F * (gg[r][0] - gg[r][1] + gg[r][2]),
            gg[r][2],
        };
        for (int c = 0; c < 4; ++c) {
          const std::int64_t pt = r * 4 + c;
          const std::size_t dst_idx =
              static_cast<std::size_t>(((pt * tiles_o + ot) * tiles_c + it) * 64 + oc8 * 8 + ic8);
          out[dst_idx] = float_to_half_bits(u[c]);
        }
      }
    }
  }
  return out;
}

std::vector<std::uint16_t> pack_depthwise_weights_nhwc_f16(const lower::Value& w, std::int64_t c,
                                                           std::int64_t kh, std::int64_t kw) {
  std::vector<std::uint16_t> out(static_cast<std::size_t>(c * kh * kw), 0);
  for (std::size_t i = 0; i < out.size() && i < w.f.size(); ++i) {
    out[i] = float_to_half_bits(w.f[i]);
  }
  return out;
}

std::vector<std::uint16_t> float_vec_to_half(const std::vector<float>& src) {
  std::vector<std::uint16_t> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = float_to_half_bits(src[i]);
  return out;
}

}  // namespace

struct MetalContext::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLSharedEvent> timeline = nil;
  id<MTLHeap> heap = nil;
  id<MTLBuffer> dummy_buffer = nil;
  CVMetalTextureCacheRef texture_cache = nullptr;
  std::atomic<std::uint64_t> ticket{0};
  std::uint64_t last_submitted = 0;
  std::mutex pipeline_mutex;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

  id<MTLBuffer> make_private_or_shared_buffer(const void* data, std::size_t bytes) {
    const std::size_t actual = std::max<std::size_t>(bytes, 16);
    if (data != nullptr && bytes > 0) {
      return [device newBufferWithBytes:data length:actual options:MTLResourceStorageModeShared];
    }
    return [device newBufferWithLength:actual options:MTLResourceStorageModeShared];
  }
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
    ctx->impl_->dummy_buffer = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];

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
    const MTLResourceOptions opts =
        host_visible ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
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
      return std::unexpected(Refusal{.code = RefusalCode::VendorCallFailed, .detail = std::move(msg)});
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
      return std::unexpected(Refusal{.code = RefusalCode::VendorCallFailed, .detail = std::move(msg)});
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
    impl_->last_submitted = sig;
    return sig;
  }
}

// ===================================================================================================
// Full kirari::gpu::Backend implementation on top of MetalContext
// ===================================================================================================
namespace {

class MetalTensorBuffer final : public TensorBuffer {
 public:
  MetalTensorBuffer(Tensor tensor, RetainedObj buf) : tensor_(tensor), buf_(std::move(buf)) {}
  const Tensor& tensor() const override { return tensor_; }

 private:
  Tensor tensor_;
  RetainedObj buf_;
};

struct DispatchNode {
  std::string kernel;
  std::vector<void*> buffers;  // non-owning pointers into owned_buffers or IO sentinel slots
  std::vector<std::uint64_t> offsets;
  std::vector<std::byte> params;
  std::uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
  std::uint32_t tg_x = 32, tg_y = 1, tg_z = 1;
  bool use_threads_dispatch = false;
};

struct IoPatch {
  std::size_t dispatch_idx = 0;
  std::size_t arg_idx = 0;
  bool is_output = false;
  std::size_t io_slot = 0;
};

class MetalEngine final : public Engine {
 public:
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::vector<RetainedObj> owned_buffers;
  std::vector<DispatchNode> dispatches;
  std::vector<IoPatch> io_patches;
  RetainedObj icb;
  std::vector<std::uintptr_t> last_io_handles;
  bool icb_valid = false;

  std::span<const std::string> input_names() const override { return inputs; }
  std::span<const std::string> output_names() const override { return outputs; }
};

class VulkanRingBridge {
 public:
  explicit VulkanRingBridge(const VulkanDevice* vd) {
    if (vd == nullptr || vd->instance == nullptr || vd->physical_device == nullptr ||
        vd->device == nullptr || vd->get_instance_proc_addr == nullptr) {
      return;
    }
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(vd->get_instance_proc_addr);
    instance_ = static_cast<VkInstance>(vd->instance);
    phys_ = static_cast<VkPhysicalDevice>(vd->physical_device);
    device_ = static_cast<VkDevice>(vd->device);
    queue_family_ = vd->compute.family;
    queue_index_ = vd->compute.index;
    lock_queue_ = vd->lock_queue;
    unlock_queue_ = vd->unlock_queue;
    queue_ctx_ = vd->queue_context;

    auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(instance_, "vkGetDeviceProcAddr"));
    vkGetPhysicalDeviceMemoryProperties_ = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        gipa(instance_, "vkGetPhysicalDeviceMemoryProperties"));
    if (gdpa == nullptr || vkGetPhysicalDeviceMemoryProperties_ == nullptr) return;

    auto load = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(gdpa(device_, name));
      return fn != nullptr;
    };
    const bool ok = load(vkGetDeviceQueue_, "vkGetDeviceQueue") &&
                    load(vkCreateCommandPool_, "vkCreateCommandPool") &&
                    load(vkDestroyCommandPool_, "vkDestroyCommandPool") &&
                    load(vkAllocateCommandBuffers_, "vkAllocateCommandBuffers") &&
                    load(vkBeginCommandBuffer_, "vkBeginCommandBuffer") &&
                    load(vkEndCommandBuffer_, "vkEndCommandBuffer") &&
                    load(vkResetCommandBuffer_, "vkResetCommandBuffer") &&
                    load(vkCreateFence_, "vkCreateFence") &&
                    load(vkDestroyFence_, "vkDestroyFence") &&
                    load(vkWaitForFences_, "vkWaitForFences") &&
                    load(vkResetFences_, "vkResetFences") &&
                    load(vkCreateBuffer_, "vkCreateBuffer") &&
                    load(vkDestroyBuffer_, "vkDestroyBuffer") &&
                    load(vkGetBufferMemoryRequirements_, "vkGetBufferMemoryRequirements") &&
                    load(vkAllocateMemory_, "vkAllocateMemory") &&
                    load(vkFreeMemory_, "vkFreeMemory") &&
                    load(vkBindBufferMemory_, "vkBindBufferMemory") &&
                    load(vkMapMemory_, "vkMapMemory") &&
                    load(vkUnmapMemory_, "vkUnmapMemory") &&
                    load(vkCmdCopyBufferToImage_, "vkCmdCopyBufferToImage") &&
                    load(vkCmdCopyImageToBuffer_, "vkCmdCopyImageToBuffer") &&
                    load(vkQueueSubmit_, "vkQueueSubmit");
    if (!ok) return;

    vkGetDeviceQueue_(device_, queue_family_, queue_index_, &queue_);
    VkCommandPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queue_family_,
    };
    if (vkCreateCommandPool_(device_, &pool_info, nullptr, &pool_) != VK_SUCCESS) return;

    VkCommandBufferAllocateInfo cb_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool_,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers_(device_, &cb_info, &cmd_) != VK_SUCCESS) return;

    VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence_(device_, &fence_info, nullptr, &fence_) != VK_SUCCESS) return;

    vkGetPhysicalDeviceMemoryProperties_(phys_, &mem_props_);
    valid_ = true;
  }

  ~VulkanRingBridge() {
    if (device_ == nullptr) return;
    wait_idle();
    destroy_buffer();
    if (fence_ != VK_NULL_HANDLE && vkDestroyFence_ != nullptr) vkDestroyFence_(device_, fence_, nullptr);
    if (pool_ != VK_NULL_HANDLE && vkDestroyCommandPool_ != nullptr) {
      vkDestroyCommandPool_(device_, pool_, nullptr);
    }
  }

  VulkanRingBridge(const VulkanRingBridge&) = delete;
  VulkanRingBridge& operator=(const VulkanRingBridge&) = delete;

  bool valid() const { return valid_; }
  void* mapped() const { return mapped_; }

  template <typename Handle>
  static Handle handle_from_u64(std::uint64_t bits) {
    if constexpr (std::is_pointer_v<Handle>) {
      return reinterpret_cast<Handle>(static_cast<std::uintptr_t>(bits));
    } else {
      return static_cast<Handle>(bits);
    }
  }

  void wait_idle() {
    if (!submitted_ || fence_ == VK_NULL_HANDLE) return;
    vkWaitForFences_(device_, 1, &fence_, VK_TRUE, 5'000'000'000ULL);
    vkResetFences_(device_, 1, &fence_);
    submitted_ = false;
  }

  std::expected<void, Refusal> ensure_capacity(std::size_t bytes) {
    if (!valid_) return refuse(RefusalCode::DeviceMismatch, "metal vk_ring: bridge unavailable");
    if (capacity_ >= bytes && buffer_ != VK_NULL_HANDLE) return {};
    wait_idle();
    destroy_buffer();

    VkBufferCreateInfo bi{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer_(device_, &bi, nullptr, &buffer_) != VK_SUCCESS) {
      return refuse(RefusalCode::GpuMemoryExhausted, "metal vk_ring: vkCreateBuffer failed");
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements_(device_, buffer_, &req);
    const std::uint32_t mem_idx = find_memory_type(
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_idx == UINT32_MAX) {
      destroy_buffer();
      return refuse(RefusalCode::GpuMemoryExhausted, "metal vk_ring: no host-visible coherent memory");
    }
    VkMemoryAllocateInfo ai{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    if (vkAllocateMemory_(device_, &ai, nullptr, &memory_) != VK_SUCCESS) {
      destroy_buffer();
      return refuse(RefusalCode::GpuMemoryExhausted, "metal vk_ring: vkAllocateMemory failed");
    }
    if (vkBindBufferMemory_(device_, buffer_, memory_, 0) != VK_SUCCESS ||
        vkMapMemory_(device_, memory_, 0, bytes, 0, &mapped_) != VK_SUCCESS) {
      destroy_buffer();
      return refuse(RefusalCode::VulkanCallFailed, "metal vk_ring: bind/map staging buffer failed");
    }
    capacity_ = bytes;
    return {};
  }

  std::expected<void, Refusal> copy_to_image(VkImage image, std::uint32_t w, std::uint32_t h,
                                             VkSemaphore sem, std::uint64_t wait_val,
                                             std::uint64_t signal_val) {
    return submit_copy(true, image, w, h, sem, wait_val, signal_val);
  }

  std::expected<void, Refusal> copy_from_image(VkImage image, std::uint32_t w, std::uint32_t h,
                                               VkSemaphore sem, std::uint64_t wait_val,
                                               std::uint64_t signal_val) {
    return submit_copy(false, image, w, h, sem, wait_val, signal_val);
  }

 private:
  void destroy_buffer() {
    if (mapped_ != nullptr && memory_ != VK_NULL_HANDLE && vkUnmapMemory_ != nullptr) {
      vkUnmapMemory_(device_, memory_);
      mapped_ = nullptr;
    }
    if (buffer_ != VK_NULL_HANDLE && vkDestroyBuffer_ != nullptr) {
      vkDestroyBuffer_(device_, buffer_, nullptr);
      buffer_ = VK_NULL_HANDLE;
    }
    if (memory_ != VK_NULL_HANDLE && vkFreeMemory_ != nullptr) {
      vkFreeMemory_(device_, memory_, nullptr);
      memory_ = VK_NULL_HANDLE;
    }
    capacity_ = 0;
  }

  std::uint32_t find_memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags required) const {
    for (std::uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) != 0u &&
          (mem_props_.memoryTypes[i].propertyFlags & required) == required) {
        return i;
      }
    }
    return UINT32_MAX;
  }

  std::expected<void, Refusal> submit_copy(bool buf_to_img, VkImage image, std::uint32_t w, std::uint32_t h,
                                           VkSemaphore sem, std::uint64_t wait_val,
                                           std::uint64_t signal_val) {
    if (!valid_ || buffer_ == VK_NULL_HANDLE) {
      return refuse(RefusalCode::DeviceMismatch, "metal vk_ring: staging buffer not ready");
    }
    wait_idle();
    vkResetCommandBuffer_(cmd_, 0);
    VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer_(cmd_, &begin) != VK_SUCCESS) {
      return refuse(RefusalCode::VulkanCallFailed, "metal vk_ring: vkBeginCommandBuffer failed");
    }
    VkBufferImageCopy region{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0,
                             .layerCount = 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {w, h, 1},
    };
    if (buf_to_img) {
      vkCmdCopyBufferToImage_(cmd_, buffer_, image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    } else {
      vkCmdCopyImageToBuffer_(cmd_, image, VK_IMAGE_LAYOUT_GENERAL, buffer_, 1, &region);
    }
    if (vkEndCommandBuffer_(cmd_) != VK_SUCCESS) {
      return refuse(RefusalCode::VulkanCallFailed, "metal vk_ring: vkEndCommandBuffer failed");
    }

    const bool has_wait = (sem != VK_NULL_HANDLE && wait_val > 0);
    const bool has_sig = (sem != VK_NULL_HANDLE && signal_val > 0);
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkTimelineSemaphoreSubmitInfo tl{
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = has_wait ? 1u : 0u,
        .pWaitSemaphoreValues = has_wait ? &wait_val : nullptr,
        .signalSemaphoreValueCount = has_sig ? 1u : 0u,
        .pSignalSemaphoreValues = has_sig ? &signal_val : nullptr,
    };
    VkSubmitInfo submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = (has_wait || has_sig) ? &tl : nullptr,
        .waitSemaphoreCount = has_wait ? 1u : 0u,
        .pWaitSemaphores = has_wait ? &sem : nullptr,
        .pWaitDstStageMask = has_wait ? &wait_stage : nullptr,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd_,
        .signalSemaphoreCount = has_sig ? 1u : 0u,
        .pSignalSemaphores = has_sig ? &sem : nullptr,
    };
    if (lock_queue_ != nullptr) lock_queue_(queue_ctx_, queue_family_, queue_index_);
    const VkResult res = vkQueueSubmit_(queue_, 1, &submit, fence_);
    if (unlock_queue_ != nullptr) unlock_queue_(queue_ctx_, queue_family_, queue_index_);
    if (res != VK_SUCCESS) {
      return refuse(RefusalCode::VulkanCallFailed,
                    std::format("metal vk_ring: vkQueueSubmit failed ({})", static_cast<int>(res)));
    }
    submitted_ = true;
    return {};
  }

  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  void* mapped_ = nullptr;
  std::size_t capacity_ = 0;
  std::uint32_t queue_family_ = 0;
  std::uint32_t queue_index_ = 0;
  QueueLock lock_queue_ = nullptr;
  QueueLock unlock_queue_ = nullptr;
  void* queue_ctx_ = nullptr;
  VkPhysicalDeviceMemoryProperties mem_props_{};
  bool valid_ = false;
  bool submitted_ = false;

  PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties_ = nullptr;
  PFN_vkGetDeviceQueue vkGetDeviceQueue_ = nullptr;
  PFN_vkCreateCommandPool vkCreateCommandPool_ = nullptr;
  PFN_vkDestroyCommandPool vkDestroyCommandPool_ = nullptr;
  PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers_ = nullptr;
  PFN_vkBeginCommandBuffer vkBeginCommandBuffer_ = nullptr;
  PFN_vkEndCommandBuffer vkEndCommandBuffer_ = nullptr;
  PFN_vkResetCommandBuffer vkResetCommandBuffer_ = nullptr;
  PFN_vkCreateFence vkCreateFence_ = nullptr;
  PFN_vkDestroyFence vkDestroyFence_ = nullptr;
  PFN_vkWaitForFences vkWaitForFences_ = nullptr;
  PFN_vkResetFences vkResetFences_ = nullptr;
  PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
  PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
  PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
  PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
  PFN_vkFreeMemory vkFreeMemory_ = nullptr;
  PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
  PFN_vkMapMemory vkMapMemory_ = nullptr;
  PFN_vkUnmapMemory vkUnmapMemory_ = nullptr;
  PFN_vkCmdCopyBufferToImage vkCmdCopyBufferToImage_ = nullptr;
  PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer_ = nullptr;
  PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
};

class MetalKernelOps final : public KernelOps {
 public:
  MetalKernelOps(MetalContext* ctx, VulkanRingBridge* vk_ring) : ctx_(ctx), vk_ring_(vk_ring) {}

  std::expected<void, Refusal> dispatch_simple(std::string_view kernel,
                                               std::span<const std::pair<void*, std::uint64_t>> bufs,
                                               const void* params, std::size_t param_bytes,
                                               MTLSize threads, MTLSize tg, bool wait_done = false) {
    auto pso_res = ctx_->pipeline_for(kernel);
    if (!pso_res) return std::unexpected(pso_res.error());
    @autoreleasepool {
      id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_res.value();
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) return refuse(RefusalCode::DeviceLost, "Metal commandBuffer failed");
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      for (std::size_t i = 0; i < bufs.size(); ++i) {
        id<MTLBuffer> b = bufs[i].first != nullptr ? (__bridge id<MTLBuffer>)bufs[i].first
                                                   : ctx_->impl()->dummy_buffer;
        [enc setBuffer:b offset:bufs[i].second atIndex:i];
      }
      if (params != nullptr && param_bytes > 0) {
        [enc setBytes:params length:param_bytes atIndex:bufs.size()];
      }
      [enc dispatchThreads:threads threadsPerThreadgroup:tg];
      [enc endEncoding];
      const std::uint64_t sig = ctx_->next_ticket();
      [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
      [cb commit];
      ctx_->impl()->last_submitted = sig;
      if (wait_done) [cb waitUntilCompleted];
      return {};
    }
  }

  std::expected<void, Refusal> ingest(const DecodedFrame& frame, const IngestSpec& /*spec*/,
                                      const Tensor& rgb) override {
    if (frame.data == nullptr || rgb.handle == 0 || rgb.type != TensorType::F16) {
      return refuse(RefusalCode::InputMismatch, "metal ingest: invalid frame or rgb tensor");
    }
    const std::uint32_t dst_h = static_cast<std::uint32_t>(rgb.shape.dims[2]);
    const std::uint32_t dst_w = static_cast<std::uint32_t>(rgb.shape.dims[3]);
    const std::uint32_t src_w = static_cast<std::uint32_t>(frame.width);
    const std::uint32_t src_h = static_cast<std::uint32_t>(frame.height);
    if (src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0) {
      return refuse(RefusalCode::ShapeInvalid, "metal ingest: zero frame dimensions");
    }

    bool is_10bit = (frame.format == PixelFormat::P010 || frame.format == PixelFormat::Yuv420p10);
    bool is_planar = (frame.format == PixelFormat::Yuv420p || frame.format == PixelFormat::Yuv420p10);
    if (!is_10bit && frame.format != PixelFormat::Nv12 && frame.format != PixelFormat::Yuv420p) {
      return refuse(RefusalCode::FormatUnsupported, "metal ingest: unsupported pixel format");
    }

    const FrameMemory mem = frame.data->memory();
    if (mem != FrameMemory::Host && mem != FrameMemory::VideoToolbox) {
      return refuse(RefusalCode::FormatUnsupported,
                    "metal ingest: expected Host or VideoToolbox frame");
    }

    @autoreleasepool {
      id<MTLBuffer> b0 = nil;
      id<MTLBuffer> b1 = nil;
      id<MTLBuffer> b2 = ctx_->impl()->dummy_buffer;
      std::size_t y_stride_bytes = 0;
      std::size_t c_stride_bytes = 0;

      if (mem == FrameMemory::Host) {
        const auto p0 = frame.data->host_plane(0);
        const auto p1 = frame.data->host_plane(1);
        const auto p2 = is_planar ? frame.data->host_plane(2) : std::span<const std::byte>{};
        b0 = ctx_->impl()->make_private_or_shared_buffer(p0.data(), p0.size());
        b1 = ctx_->impl()->make_private_or_shared_buffer(p1.data(), p1.size());
        if (is_planar) b2 = ctx_->impl()->make_private_or_shared_buffer(p2.data(), p2.size());
        y_stride_bytes = frame.data->host_stride(0);
        c_stride_bytes = frame.data->host_stride(1);
      } else {
        CVPixelBufferRef pb = reinterpret_cast<CVPixelBufferRef>(frame.data->native_plane(0));
        if (pb == nullptr) {
          return refuse(RefusalCode::InputMismatch, "metal ingest: null CVPixelBuffer");
        }
        const OSType cv_fmt = CVPixelBufferGetPixelFormatType(pb);
        if (cv_fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
            cv_fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) {
          is_10bit = true;
          is_planar = false;
        } else if (cv_fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
                   cv_fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) {
          is_10bit = false;
          is_planar = false;
        }
        if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
          return refuse(RefusalCode::VendorCallFailed, "metal ingest: CVPixelBufferLockBaseAddress failed");
        }
        const std::size_t planes = CVPixelBufferGetPlaneCount(pb);
        if (planes < 2) {
          CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
          return refuse(RefusalCode::FormatUnsupported, "metal ingest: expected bi-planar CVPixelBuffer");
        }
        const void* p0_ptr = CVPixelBufferGetBaseAddressOfPlane(pb, 0);
        const void* p1_ptr = CVPixelBufferGetBaseAddressOfPlane(pb, 1);
        y_stride_bytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
        c_stride_bytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
        const std::size_t p0_bytes = y_stride_bytes * CVPixelBufferGetHeightOfPlane(pb, 0);
        const std::size_t p1_bytes = c_stride_bytes * CVPixelBufferGetHeightOfPlane(pb, 1);
        b0 = ctx_->impl()->make_private_or_shared_buffer(p0_ptr, p0_bytes);
        b1 = ctx_->impl()->make_private_or_shared_buffer(p1_ptr, p1_bytes);
        if (is_planar && planes >= 3) {
          const void* p2_ptr = CVPixelBufferGetBaseAddressOfPlane(pb, 2);
          const std::size_t p2_bytes =
              CVPixelBufferGetBytesPerRowOfPlane(pb, 2) * CVPixelBufferGetHeightOfPlane(pb, 2);
          b2 = ctx_->impl()->make_private_or_shared_buffer(p2_ptr, p2_bytes);
        }
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
      }

      IngestParams ip{};
      ip.src_w = src_w;
      ip.src_h = src_h;
      ip.dst_w = dst_w;
      ip.dst_h = dst_h;
      const std::size_t elem_bytes = is_10bit ? 2 : 1;
      ip.y_stride_elems = static_cast<std::uint32_t>(y_stride_bytes / elem_bytes);
      ip.c_stride_elems = static_cast<std::uint32_t>(c_stride_bytes / elem_bytes);
      ip.matrix = frame.color.matrix == ColorMatrix::Bt601
                      ? 0u
                      : (frame.color.matrix == ColorMatrix::Bt2020Ncl ? 2u : 1u);
      ip.range = frame.color.range == ColorRange::Full ? 1u : 0u;
      ip.is_10bit = is_10bit ? 1u : 0u;
      ip.is_planar = is_planar ? 1u : 0u;
      const kernels::Matrix km =
          frame.color.matrix == ColorMatrix::Bt601
              ? kernels::Matrix::Bt601
              : (frame.color.matrix == ColorMatrix::Bt2020Ncl ? kernels::Matrix::Bt2020Ncl
                                                             : kernels::Matrix::Bt709);
      const kernels::Range kr =
          frame.color.range == ColorRange::Full ? kernels::Range::Full : kernels::Range::Limited;
      pair_k_ = kernels::coefficients(km);
      pair_levels_ = kernels::pair_levels(kr);

      void* dum = (__bridge void*)ctx_->impl()->dummy_buffer;
      std::array<std::pair<void*, std::uint64_t>, 7> bufs{};
      if (is_10bit) {
        bufs = {{
            {dum, 0},
            {dum, 0},
            {dum, 0},
            {(__bridge void*)b0, 0},
            {(__bridge void*)b1, 0},
            {(__bridge void*)b2, 0},
            {reinterpret_cast<void*>(rgb.handle), rgb.offset},
        }};
      } else {
        bufs = {{
            {(__bridge void*)b0, 0},
            {(__bridge void*)b1, 0},
            {(__bridge void*)b2, 0},
            {dum, 0},
            {dum, 0},
            {dum, 0},
            {reinterpret_cast<void*>(rgb.handle), rgb.offset},
        }};
      }
      return dispatch_simple("ingest_yuv_to_rgb_f16", bufs, &ip, sizeof(ip),
                             MTLSizeMake(dst_w, dst_h, 1), MTLSizeMake(16, 16, 1));
    }
  }

  std::expected<void, Refusal> resample(const Tensor& in, kernels::Filter /*filter*/,
                                        const Tensor& out) override {
    if (in.handle == 0 || out.handle == 0 || in.type != TensorType::F16 || out.type != TensorType::F16) {
      return refuse(RefusalCode::FormatUnsupported, "metal resample: expects F16 tensors");
    }
    ResampleParams rp{
        .in_w = static_cast<std::uint32_t>(in.shape.dims[3]),
        .in_h = static_cast<std::uint32_t>(in.shape.dims[2]),
        .out_w = static_cast<std::uint32_t>(out.shape.dims[3]),
        .out_h = static_cast<std::uint32_t>(out.shape.dims[2]),
        .channels = static_cast<std::uint32_t>(in.shape.dims[1]),
    };
    const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
        {reinterpret_cast<void*>(in.handle), in.offset},
        {reinterpret_cast<void*>(out.handle), out.offset},
    }};
    return dispatch_simple("resample_f16", bufs, &rp, sizeof(rp),
                           MTLSizeMake(rp.out_w, rp.out_h, rp.channels), MTLSizeMake(16, 16, 1));
  }

  std::expected<void, Refusal> rife_crop(const Tensor& padded, const Tensor& out) override {
    const auto g = kernels::rife_window(static_cast<int>(out.shape.dims[3]),
                                        static_cast<int>(out.shape.dims[2]),
                                        static_cast<int>(padded.shape.dims[3]),
                                        static_cast<int>(padded.shape.dims[2]));
    RifeCropParams rp{
        .img_w = static_cast<std::uint32_t>(g.width),
        .img_h = static_cast<std::uint32_t>(g.height),
        .pad_w = static_cast<std::uint32_t>(g.padded_width),
        .pad_h = static_cast<std::uint32_t>(g.padded_height),
        .left = static_cast<std::uint32_t>(g.left),
        .top = static_cast<std::uint32_t>(g.top),
    };
    const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
        {reinterpret_cast<void*>(padded.handle), padded.offset},
        {reinterpret_cast<void*>(out.handle), out.offset},
    }};
    return dispatch_simple("rife_crop_f16", bufs, &rp, sizeof(rp),
                           MTLSizeMake(rp.img_w, rp.img_h, 3), MTLSizeMake(16, 16, 1));
  }

  std::expected<void, Refusal> run_rife_input(const Tensor& a, const Tensor& b, float t,
                                              const Tensor& input, std::uint32_t mode) {
    const auto g = kernels::rife_window(static_cast<int>(a.shape.dims[3]),
                                        static_cast<int>(a.shape.dims[2]),
                                        static_cast<int>(input.shape.dims[3]),
                                        static_cast<int>(input.shape.dims[2]));
    RifeInputParams rp{
        .img_w = static_cast<std::uint32_t>(g.width),
        .img_h = static_cast<std::uint32_t>(g.height),
        .pad_w = static_cast<std::uint32_t>(g.padded_width),
        .pad_h = static_cast<std::uint32_t>(g.padded_height),
        .left = static_cast<std::uint32_t>(g.left),
        .top = static_cast<std::uint32_t>(g.top),
        .planes = static_cast<std::uint32_t>(input.shape.dims[1]),
        .mode = mode,
        .t = t,
    };
    const std::array<std::pair<void*, std::uint64_t>, 3> bufs = {{
        {reinterpret_cast<void*>(a.handle), a.offset},
        {reinterpret_cast<void*>(b.handle), b.offset},
        {reinterpret_cast<void*>(input.handle), input.offset},
    }};
    return dispatch_simple("rife_input_f16", bufs, &rp, sizeof(rp),
                           MTLSizeMake(rp.pad_w, rp.pad_h, 1), MTLSizeMake(16, 16, 1));
  }

  std::expected<void, Refusal> rife_input(const Tensor& a, const Tensor& b, float t,
                                          const Tensor& input) override {
    return run_rife_input(a, b, t, input, 0u);
  }
  std::expected<void, Refusal> rife_pair(const Tensor& a, const Tensor& b, float t,
                                         const Tensor& input) override {
    return run_rife_input(a, b, t, input, 1u);
  }
  std::expected<void, Refusal> rife_time(const Tensor& input, float t) override {
    return run_rife_input(input, input, t, input, 2u);
  }
  std::expected<void, Refusal> rife_frames(const Tensor& a, const Tensor& b, float t,
                                           const Tensor& input) override {
    return run_rife_input(a, b, t, input, 0u);
  }

  std::expected<void, Refusal> warp_blend(const Tensor& a, const Tensor& b, const Motion& motion, float t,
                                          const Tensor& out) override {
    WarpBlendParams wp{
        .w = static_cast<std::uint32_t>(out.shape.dims[3]),
        .h = static_cast<std::uint32_t>(out.shape.dims[2]),
        .fw = static_cast<std::uint32_t>(motion.flow.shape.dims[3]),
        .fh = static_cast<std::uint32_t>(motion.flow.shape.dims[2]),
        .win_x = motion.area.x,
        .win_y = motion.area.y,
        .win_w = motion.area.width,
        .win_h = motion.area.height,
        .t = t,
        .at_instant = motion.at_instant ? 1u : 0u,
        .catmull_rom = motion.warp == kernels::RifeWarp::CatmullRom ? 1u : 0u,
    };
    const std::array<std::pair<void*, std::uint64_t>, 5> bufs = {{
        {reinterpret_cast<void*>(a.handle), a.offset},
        {reinterpret_cast<void*>(b.handle), b.offset},
        {reinterpret_cast<void*>(motion.flow.handle), motion.flow.offset},
        {reinterpret_cast<void*>(motion.mask.handle), motion.mask.offset},
        {reinterpret_cast<void*>(out.handle), out.offset},
    }};
    return dispatch_simple("warp_blend_f16", bufs, &wp, sizeof(wp),
                           MTLSizeMake(wp.w, wp.h, 1), MTLSizeMake(16, 16, 1));
  }

  std::expected<void*, Refusal> ensure_ring_stage(std::size_t bytes) {
    if (ring_stage_buf_.ptr != nullptr && ring_stage_bytes_ >= bytes) return ring_stage_buf_.ptr;
    @autoreleasepool {
      id<MTLBuffer> buf = [ctx_->impl()->device newBufferWithLength:bytes
                                                            options:MTLResourceStorageModeShared];
      if (buf == nil) {
        return refuse(RefusalCode::GpuMemoryExhausted, "metal write_ring: staging buffer alloc failed");
      }
      ring_stage_buf_ = RetainedObj((__bridge_retained void*)buf);
      ring_stage_bytes_ = bytes;
      return ring_stage_buf_.ptr;
    }
  }

  std::expected<void, Refusal> write_ring(const Tensor& rgb, const RingSlotDesc& slot,
                                          const RingWrite& sync) override {
    if (slot.format != RingFormat::Rgba16Unorm) {
      return refuse(RefusalCode::FormatUnsupported, "metal write_ring: requires Rgba16Unorm slot");
    }
    const std::uint32_t w = static_cast<std::uint32_t>(slot.width);
    const std::uint32_t h = static_cast<std::uint32_t>(slot.height);
    const std::size_t bytes = static_cast<std::size_t>(w) * h * 8u;
    RingParams rp{.w = w, .h = h, .stride_pixels = w};

    if (slot.image != 0 && vk_ring_ != nullptr && vk_ring_->valid()) {
      auto stage = ensure_ring_stage(bytes);
      if (!stage) return std::unexpected(stage.error());
      if (auto ok = vk_ring_->ensure_capacity(bytes); !ok) return ok;
      const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
          {reinterpret_cast<void*>(rgb.handle), rgb.offset},
          {stage.value(), 0},
      }};
      if (auto ok = dispatch_simple("write_ring_rgba16", bufs, &rp, sizeof(rp), MTLSizeMake(w, h, 1),
                                    MTLSizeMake(16, 16, 1), /*wait_done=*/true);
          !ok) {
        return ok;
      }
      vk_ring_->wait_idle();
      @autoreleasepool {
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)stage.value();
        std::memcpy(vk_ring_->mapped(), [mb contents], bytes);
      }
      return vk_ring_->copy_to_image(VulkanRingBridge::handle_from_u64<VkImage>(slot.image), w, h,
                                     VulkanRingBridge::handle_from_u64<VkSemaphore>(slot.semaphore),
                                     sync.wait_value, sync.signal_value);
    }

    if (slot.memory.value != 0) {
      const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
          {reinterpret_cast<void*>(rgb.handle), rgb.offset},
          {reinterpret_cast<void*>(slot.memory.value), slot.memory_offset},
      }};
      return dispatch_simple("write_ring_rgba16", bufs, &rp, sizeof(rp), MTLSizeMake(w, h, 1),
                             MTLSizeMake(16, 16, 1));
    }

    return refuse(RefusalCode::FormatUnsupported,
                  "metal write_ring: requires shared Rgba16Unorm buffer or Vulkan ring bridge");
  }

  std::expected<void, Refusal> read_ring(const RingSlotDesc& slot, const RingWrite& sync,
                                         const Tensor& rgb) override {
    if (slot.format != RingFormat::Rgba16Unorm) {
      return refuse(RefusalCode::FormatUnsupported, "metal read_ring: requires Rgba16Unorm slot");
    }
    const std::uint32_t w = static_cast<std::uint32_t>(slot.width);
    const std::uint32_t h = static_cast<std::uint32_t>(slot.height);
    const std::size_t bytes = static_cast<std::size_t>(w) * h * 8u;
    RingParams rp{.w = w, .h = h, .stride_pixels = w};

    if (slot.image != 0 && vk_ring_ != nullptr && vk_ring_->valid()) {
      auto stage = ensure_ring_stage(bytes);
      if (!stage) return std::unexpected(stage.error());
      if (auto ok = vk_ring_->ensure_capacity(bytes); !ok) return ok;
      if (auto ok = vk_ring_->copy_from_image(
              VulkanRingBridge::handle_from_u64<VkImage>(slot.image), w, h,
              VulkanRingBridge::handle_from_u64<VkSemaphore>(slot.semaphore), sync.wait_value,
              sync.signal_value);
          !ok) {
        return ok;
      }
      vk_ring_->wait_idle();
      @autoreleasepool {
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)stage.value();
        std::memcpy([mb contents], vk_ring_->mapped(), bytes);
      }
      const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
          {stage.value(), 0},
          {reinterpret_cast<void*>(rgb.handle), rgb.offset},
      }};
      return dispatch_simple("read_ring_rgba16", bufs, &rp, sizeof(rp), MTLSizeMake(w, h, 1),
                             MTLSizeMake(16, 16, 1));
    }

    if (slot.memory.value != 0) {
      const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
          {reinterpret_cast<void*>(slot.memory.value), slot.memory_offset},
          {reinterpret_cast<void*>(rgb.handle), rgb.offset},
      }};
      return dispatch_simple("read_ring_rgba16", bufs, &rp, sizeof(rp), MTLSizeMake(w, h, 1),
                             MTLSizeMake(16, 16, 1));
    }

    return refuse(RefusalCode::FormatUnsupported,
                  "metal read_ring: requires shared Rgba16Unorm buffer or Vulkan ring bridge");
  }

  std::expected<void, Refusal> gmfss_frames(const Tensor& a, const Tensor& b,
                                            const Tensor& frames) override {
    const auto g = kernels::rife_window(static_cast<int>(a.shape.dims[3]),
                                        static_cast<int>(a.shape.dims[2]),
                                        static_cast<int>(frames.shape.dims[3]),
                                        static_cast<int>(frames.shape.dims[2]));
    RifeCropParams rp{
        .img_w = static_cast<std::uint32_t>(g.width),
        .img_h = static_cast<std::uint32_t>(g.height),
        .pad_w = static_cast<std::uint32_t>(g.padded_width),
        .pad_h = static_cast<std::uint32_t>(g.padded_height),
        .left = static_cast<std::uint32_t>(g.left),
        .top = static_cast<std::uint32_t>(g.top),
    };
    const std::array<std::pair<void*, std::uint64_t>, 3> bufs = {{
        {reinterpret_cast<void*>(a.handle), a.offset},
        {reinterpret_cast<void*>(b.handle), b.offset},
        {reinterpret_cast<void*>(frames.handle), frames.offset},
    }};
    return dispatch_simple("gmfss_frames_f16", bufs, &rp, sizeof(rp),
                           MTLSizeMake(rp.pad_w, rp.pad_h, 1), MTLSizeMake(16, 16, 1));
  }

  std::expected<void, Refusal> write_tensor(const Tensor& tensor,
                                            std::span<const std::byte> bytes) override {
    const auto expected = dense_tensor_bytes(tensor.type, tensor.shape);
    if (tensor.handle == 0 || bytes.size() != expected) {
      return refuse(RefusalCode::InputMismatch, "metal write_tensor: handle or size mismatch");
    }
    @autoreleasepool {
      ctx_->wait_ticket(ctx_->impl()->last_submitted, 5'000'000'000ULL);
      id<MTLBuffer> buf = (__bridge id<MTLBuffer>)reinterpret_cast<void*>(tensor.handle);
      if (buf.storageMode == MTLStorageModePrivate) {
        id<MTLBuffer> stage = ctx_->impl()->make_private_or_shared_buffer(bytes.data(), bytes.size());
        id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:stage sourceOffset:0 toBuffer:buf destinationOffset:tensor.offset size:bytes.size()];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      } else {
        std::memcpy(static_cast<std::byte*>([buf contents]) + tensor.offset, bytes.data(), bytes.size());
      }
      return {};
    }
  }

  std::expected<void, Refusal> read_tensor(const Tensor& tensor, std::span<std::byte> bytes) override {
    const auto expected = dense_tensor_bytes(tensor.type, tensor.shape);
    if (tensor.handle == 0 || bytes.size() != expected) {
      return refuse(RefusalCode::InputMismatch, "metal read_tensor: handle or size mismatch");
    }
    @autoreleasepool {
      ctx_->wait_ticket(ctx_->impl()->last_submitted, 5'000'000'000ULL);
      id<MTLBuffer> buf = (__bridge id<MTLBuffer>)reinterpret_cast<void*>(tensor.handle);
      if (buf.storageMode == MTLStorageModePrivate) {
        id<MTLBuffer> stage = ctx_->impl()->make_private_or_shared_buffer(nullptr, bytes.size());
        id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:buf sourceOffset:tensor.offset toBuffer:stage destinationOffset:0 size:bytes.size()];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(bytes.data(), [stage contents], bytes.size());
      } else {
        std::memcpy(bytes.data(), static_cast<const std::byte*>([buf contents]) + tensor.offset, bytes.size());
      }
      return {};
    }
  }

  std::expected<PairScores, Refusal> scores_now(const Tensor& a, const Tensor& b) override {
    PairSlot& slot = pair_slots_[kPendingReadbacks];
    if (auto ok = pair_launch(slot, a, b); !ok) return std::unexpected(std::move(ok.error()));
    return pair_read(slot);
  }

  std::expected<std::uint64_t, Refusal> scores_start(const Tensor& a, const Tensor& b) override {
    const std::uint64_t ticket = pair_tickets_ + 1;
    PairSlot& slot = pair_slots_[ticket % kPendingReadbacks];
    if (auto ok = pair_launch(slot, a, b); !ok) return std::unexpected(std::move(ok.error()));
    pair_tickets_ = ticket;
    slot.ticket = ticket;
    return ticket;
  }

  std::expected<PairScores, Refusal> scores_take(std::uint64_t ticket) override {
    PairSlot& slot = pair_slots_[ticket % kPendingReadbacks];
    if (ticket == 0 || slot.ticket != ticket || slot.sums_buf.ptr == nullptr ||
        slot.scores_buf.ptr == nullptr || slot.worst_buf.ptr == nullptr) {
      return refuse(RefusalCode::SequenceOrder, std::format("metal scores_take: ticket {} stale", ticket));
    }
    auto scores = pair_read(slot);
    if (scores) slot.ticket = 0;
    return scores;
  }

  std::expected<float, Refusal> flow_max_now(const Motion& motion) override {
    return flow_max_start(motion).and_then([&](std::uint64_t ticket) { return flow_max_take(ticket); });
  }

  std::expected<std::uint64_t, Refusal> flow_max_start(const Motion& motion) override {
    const Tensor& flow = motion.flow;
    if (flow.handle == 0 || flow.type != TensorType::F16 || flow.shape.dims.size() != 4 ||
        flow.shape.dims[1] != 4 || flow.shape.dims[2] <= 0 || flow.shape.dims[3] <= 0) {
      return refuse(RefusalCode::ShapeInvalid, "metal flow_max_start: expected 1x4xHxW F16 flow tensor");
    }
    const auto plane_h = static_cast<std::int32_t>(flow.shape.dims[2]);
    const auto plane_w = static_cast<std::int32_t>(flow.shape.dims[3]);
    if (motion.area.width <= 0 || motion.area.height <= 0 || motion.area.x < 0 || motion.area.y < 0 ||
        motion.area.x + motion.area.width > plane_w || motion.area.y + motion.area.height > plane_h) {
      return refuse(RefusalCode::ShapeInvalid, "metal flow_max_start: area outside flow plane");
    }
    auto pso_res = ctx_->pipeline_for("flow_max_f16");
    if (!pso_res) return std::unexpected(pso_res.error());
    const std::uint64_t ticket = flow_tickets_ + 1;
    FlowSlot& slot = flow_slots_[ticket % kPendingReadbacks];
    @autoreleasepool {
      wait_slot_cb(slot.cb);
      const std::size_t bin_bytes = static_cast<std::size_t>(kernels::kFlowBins) * sizeof(std::uint32_t);
      if (slot.bins_buf.ptr == nullptr) {
        id<MTLBuffer> buf = [ctx_->impl()->device newBufferWithLength:bin_bytes
                                                              options:MTLResourceStorageModeShared];
        if (buf == nil) {
          return refuse(RefusalCode::GpuMemoryExhausted, "metal flow_max_start: bins buffer alloc failed");
        }
        slot.bins_buf = RetainedObj((__bridge_retained void*)buf);
      }
      std::memset([slot.bins_buf.as_buffer() contents], 0, bin_bytes);
      const auto area_w = static_cast<std::uint32_t>(motion.area.width);
      const auto area_h = static_cast<std::uint32_t>(motion.area.height);
      const FlowMaxParams fp{
          .plane_width = static_cast<std::uint32_t>(plane_w),
          .plane_height = static_cast<std::uint32_t>(plane_h),
          .area_x = static_cast<std::uint32_t>(motion.area.x),
          .area_y = static_cast<std::uint32_t>(motion.area.y),
          .area_width = area_w,
          .area_height = area_h,
      };
      id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_res.value();
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) return refuse(RefusalCode::DeviceLost, "metal flow_max_start: commandBuffer failed");
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:(__bridge id<MTLBuffer>)reinterpret_cast<void*>(flow.handle)
              offset:flow.offset
             atIndex:0];
      [enc setBuffer:slot.bins_buf.as_buffer() offset:0 atIndex:1];
      [enc setBytes:&fp length:sizeof(fp) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((area_w + 15u) / 16u, (area_h + 15u) / 16u, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [enc endEncoding];
      const std::uint64_t sig = ctx_->next_ticket();
      [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
      [cb commit];
      ctx_->impl()->last_submitted = sig;
      slot.cb = RetainedObj((__bridge_retained void*)cb);
      slot.ticket = ticket;
      slot.points = static_cast<std::uint64_t>(area_w) * static_cast<std::uint64_t>(area_h);
      flow_tickets_ = ticket;
      return ticket;
    }
  }

  std::expected<float, Refusal> flow_max_take(std::uint64_t ticket) override {
    FlowSlot& slot = flow_slots_[ticket % kPendingReadbacks];
    if (ticket == 0 || slot.ticket != ticket || slot.bins_buf.ptr == nullptr) {
      return refuse(RefusalCode::SequenceOrder, std::format("metal flow_max_take: ticket {} stale", ticket));
    }
    @autoreleasepool {
      wait_slot_cb(slot.cb);
      slot.ticket = 0;
      std::array<unsigned int, kernels::kFlowBins> bins{};
      std::memcpy(bins.data(), [slot.bins_buf.as_buffer() contents], sizeof(bins));
      return kernels::flow_percentile(bins.data(), static_cast<unsigned long long>(slot.points));
    }
  }

  std::expected<std::uint64_t, Refusal> frame_stats_start(const Tensor& rgb,
                                                          kernels::FrameTransfer transfer) override {
    if (rgb.handle == 0 || rgb.type != TensorType::F16 || rgb.shape.dims.size() != 4 ||
        rgb.shape.dims[1] != 3 || rgb.shape.dims[2] < 2 || rgb.shape.dims[3] < 2) {
      return refuse(RefusalCode::ShapeInvalid, "metal frame_stats_start: expected 1x3xHxW F16 RGB tensor");
    }
    const auto h = static_cast<int>(rgb.shape.dims[2]);
    const auto w = static_cast<int>(rgb.shape.dims[3]);
    const std::size_t plane_elems = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    std::vector<std::uint16_t> raw(plane_elems * 3U);
    if (auto ok = read_tensor(rgb, std::as_writable_bytes(std::span(raw))); !ok) {
      return std::unexpected(std::move(ok.error()));
    }
    kernels::RgbImage image(w, h);
    for (std::size_t c = 0; c < 3; ++c) {
      kernels::ref::halves_to_floats(std::span(raw).subspan(c * plane_elems, plane_elems),
                                     std::span(image.planes[c].data));
    }
    const auto counts = kernels::ref::frame_counts(image, transfer);
    if (!counts) {
      return refuse(RefusalCode::ShapeInvalid, "metal frame_stats_start: frame_counts failed");
    }
    const std::uint64_t ticket = stats_tickets_ + 1;
    StatsSlot& slot = stats_slots_[ticket % kPendingReadbacks];
    slot.stats = kernels::ref::frame_stats_of(*counts);
    slot.ticket = ticket;
    stats_tickets_ = ticket;
    return ticket;
  }

  std::expected<std::optional<kernels::FrameStats>, Refusal> frame_stats_take(
      std::uint64_t ticket) override {
    StatsSlot& slot = stats_slots_[ticket % kPendingReadbacks];
    if (ticket == 0 || slot.ticket != ticket) {
      return refuse(RefusalCode::SequenceOrder,
                    std::format("metal frame_stats_take: ticket {} stale", ticket));
    }
    slot.ticket = 0;
    return std::optional<kernels::FrameStats>(slot.stats);
  }

  std::optional<DeviceMemory> device_memory() override {
    DeviceMemory m;
    m.total = ctx_->caps().recommended_working_set_bytes;
    m.used = static_cast<std::uint64_t>([ctx_->impl()->device currentAllocatedSize]);
    return m;
  }

  std::expected<void, Refusal> health() override { return {}; }

 private:
  struct PairSlot {
    std::uint64_t ticket = 0;
    RetainedObj cb;
    RetainedObj sums_buf;
    RetainedObj scores_buf;
    RetainedObj worst_buf;
    std::size_t cap_blocks = 0;
    std::uint32_t blocks = 0;
    std::uint32_t blocks_x = 0;
    float levels = 219.0F;
    double area = 0.0;
  };
  struct FlowSlot {
    std::uint64_t ticket = 0;
    RetainedObj cb;
    RetainedObj bins_buf;
    std::uint64_t points = 0;
  };
  struct StatsSlot {
    std::uint64_t ticket = 0;
    kernels::FrameStats stats{};
  };

  static void wait_slot_cb(RetainedObj& cb_obj) {
    if (cb_obj.ptr != nullptr) {
      id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_obj.ptr;
      [cb waitUntilCompleted];
      cb_obj.reset();
    }
  }

  std::expected<void, Refusal> pair_launch(PairSlot& slot, const Tensor& a, const Tensor& b) {
    if (a.handle == 0 || b.handle == 0 || a.type != TensorType::F16 || b.type != TensorType::F16 ||
        a.shape.dims.size() != 4 || b.shape.dims.size() != 4 || a.shape.dims[1] != 3 ||
        b.shape.dims[1] != 3 || a.shape.dims[2] != b.shape.dims[2] ||
        a.shape.dims[3] != b.shape.dims[3] || a.shape.dims[2] <= 0 || a.shape.dims[3] <= 0) {
      return refuse(RefusalCode::ShapeInvalid,
                    "metal scores_start: expected two matching 1x3xHxW F16 RGB tensors");
    }
    auto pso_res = ctx_->pipeline_for("rgb_pair_diff_f16");
    if (!pso_res) return std::unexpected(pso_res.error());
    const auto w = static_cast<std::uint32_t>(a.shape.dims[3]);
    const auto h = static_cast<std::uint32_t>(a.shape.dims[2]);
    const std::uint32_t blocks_x = (w + 15u) / 16u;
    const std::uint32_t blocks_y = (h + 15u) / 16u;
    const std::uint32_t blocks = blocks_x * blocks_y;
    @autoreleasepool {
      wait_slot_cb(slot.cb);
      if (slot.cap_blocks < blocks) {
        const std::size_t bytes = static_cast<std::size_t>(blocks) * sizeof(float);
        id<MTLBuffer> sums = [ctx_->impl()->device newBufferWithLength:bytes
                                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> scores = [ctx_->impl()->device newBufferWithLength:bytes
                                                                 options:MTLResourceStorageModeShared];
        if (sums == nil || scores == nil) {
          return refuse(RefusalCode::GpuMemoryExhausted, "metal scores_start: block buffer alloc failed");
        }
        slot.sums_buf = RetainedObj((__bridge_retained void*)sums);
        slot.scores_buf = RetainedObj((__bridge_retained void*)scores);
        slot.cap_blocks = blocks;
      }
      if (slot.worst_buf.ptr == nullptr) {
        id<MTLBuffer> worst = [ctx_->impl()->device newBufferWithLength:sizeof(std::uint32_t)
                                                                options:MTLResourceStorageModeShared];
        if (worst == nil) {
          return refuse(RefusalCode::GpuMemoryExhausted, "metal scores_start: worst buffer alloc failed");
        }
        slot.worst_buf = RetainedObj((__bridge_retained void*)worst);
      }
      *static_cast<std::uint32_t*>([slot.worst_buf.as_buffer() contents]) = 0U;
      const PairDiffParams pp{
          .w = w,
          .h = h,
          .blocks_x = blocks_x,
          .kr = pair_k_.kr,
          .kb = pair_k_.kb,
          .levels = pair_levels_,
      };
      id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_res.value();
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) return refuse(RefusalCode::DeviceLost, "metal scores_start: commandBuffer failed");
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:(__bridge id<MTLBuffer>)reinterpret_cast<void*>(a.handle) offset:a.offset atIndex:0];
      [enc setBuffer:(__bridge id<MTLBuffer>)reinterpret_cast<void*>(b.handle) offset:b.offset atIndex:1];
      [enc setBuffer:slot.sums_buf.as_buffer() offset:0 atIndex:2];
      [enc setBuffer:slot.scores_buf.as_buffer() offset:0 atIndex:3];
      [enc setBuffer:slot.worst_buf.as_buffer() offset:0 atIndex:4];
      [enc setBytes:&pp length:sizeof(pp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(blocks_x, blocks_y, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [enc endEncoding];
      const std::uint64_t sig = ctx_->next_ticket();
      [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
      [cb commit];
      ctx_->impl()->last_submitted = sig;
      slot.cb = RetainedObj((__bridge_retained void*)cb);
      slot.blocks = blocks;
      slot.blocks_x = blocks_x;
      slot.levels = pair_levels_;
      slot.area = static_cast<double>(w) * static_cast<double>(h);
      return {};
    }
  }

  std::expected<PairScores, Refusal> pair_read(PairSlot& slot) {
    if (slot.sums_buf.ptr == nullptr || slot.scores_buf.ptr == nullptr || slot.worst_buf.ptr == nullptr) {
      return refuse(RefusalCode::SequenceOrder, "metal pair_read: measurement never started");
    }
    @autoreleasepool {
      wait_slot_cb(slot.cb);
      const auto* sums = static_cast<const float*>([slot.sums_buf.as_buffer() contents]);
      const auto* scores = static_cast<const std::uint32_t*>([slot.scores_buf.as_buffer() contents]);
      double total = 0.0;
      for (std::uint32_t i = 0; i < slot.blocks; ++i) total += static_cast<double>(sums[i]);
      const std::uint32_t worst = *static_cast<const std::uint32_t*>([slot.worst_buf.as_buffer() contents]);
      std::vector<std::uint32_t> blocks(scores, scores + slot.blocks);
      return PairScores{.scene_score = kernels::pair_scene_score(total, slot.levels, slot.area),
                        .worst_block = worst,
                        .identical = total == 0.0,
                        .blocks = std::move(blocks),
                        .blocks_x = slot.blocks_x};
    }
  }

  MetalContext* ctx_;
  VulkanRingBridge* vk_ring_ = nullptr;
  RetainedObj ring_stage_buf_;
  std::size_t ring_stage_bytes_ = 0;
  float pair_levels_ = 219.0F;
  kernels::Coefficients pair_k_ = kernels::coefficients(kernels::Matrix::Bt709);
  std::array<PairSlot, kPendingReadbacks + 1> pair_slots_;
  std::array<FlowSlot, kPendingReadbacks> flow_slots_;
  std::array<StatsSlot, kPendingReadbacks> stats_slots_;
  std::uint64_t pair_tickets_ = 0;
  std::uint64_t flow_tickets_ = 0;
  std::uint64_t stats_tickets_ = 0;
};

class MetalBackendImpl final : public Backend {
 public:
  MetalBackendImpl(std::unique_ptr<MetalContext> ctx, std::unique_ptr<VulkanRingBridge> vk_ring,
                   std::filesystem::path cache_dir, bool strict_precision)
      : ctx_(std::move(ctx)),
        vk_ring_(std::move(vk_ring)),
        ops_(ctx_.get(), vk_ring_.get()),
        cache_dir_(std::move(cache_dir)),
        strict_precision_(strict_precision) {}

  BackendCaps capabilities() const override {
    BackendCaps c;
    c.name = "metal";
    c.device_name = ctx_->caps().device_name;
    c.driver_version = ctx_->caps().metal4_tensors ? "Metal 4" : "Metal 3";
    c.span_fp16_cutlass = false;
    c.rife_fused = false;
    c.drba_fused = false;
    c.gmfss = false;
    c.lanes = 1;
    c.ring_targets = false;
    c.ring_rgb10a2 = false;
    c.yuv_targets = false;
    return c;
  }

  std::expected<Artifact, Refusal> build(const ModelSpec& model, const ShapeSet& shapes,
                                         Progress& progress) override {
    if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "metal build cancelled");
    if (progress.report) progress.report(0.1F, "Importing ONNX for Metal");

    auto graph = lower::load_onnx_file(model.onnx_path);
    if (!graph) return std::unexpected(graph.error());

    std::vector<lower::InputShape> in_shapes;
    if (!graph->inputs.empty()) {
      in_shapes.push_back({.name = graph->tensors[graph->inputs[0]].name,
                           .dims = {shapes.opt.dims[0], shapes.opt.dims[1], shapes.opt.dims[2],
                                    shapes.opt.dims[3]}});
    }
    if (auto ok = lower::infer_shapes(*graph, in_shapes); !ok) return std::unexpected(ok.error());
    lower::OptimizeOptions opt;
    opt.float16 = true;
    if (auto ok = lower::optimize(*graph, opt); !ok) return std::unexpected(ok.error());

    const auto key_hash = hash_key(model.id, model.sha256, shapes.opt);
    const std::string key = std::format("metal_{}_{:016x}", model.id, key_hash);
    std::error_code ec;
    std::filesystem::create_directories(cache_dir_, ec);
    const std::filesystem::path artifact_path = cache_dir_ / (key + ".kmetal");

    const bool reused = std::filesystem::exists(artifact_path);
    std::ofstream out(artifact_path, std::ios::trunc);
    if (!out) return refuse(RefusalCode::CacheIo, "Cannot write Metal artifact manifest");
    out << "kirari-metal-1\n"
        << model.onnx_path.string() << "\n"
        << model.sha256 << "\n"
        << shapes.opt.dims[0] << " " << shapes.opt.dims[1] << " " << shapes.opt.dims[2] << " "
        << shapes.opt.dims[3] << "\n";

    if (progress.report) progress.report(1.0F, "Metal plan ready");
    return Artifact{.cache_key = key, .path = artifact_path, .reused = reused, .reduced = {}};
  }

  std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact& artifact) override {
    std::ifstream in(artifact.path);
    if (!in) return refuse(RefusalCode::CacheIo, "Cannot open Metal artifact manifest");
    std::string magic, onnx_str, sha;
    Shape opt_shape;
    if (!std::getline(in, magic) || magic != "kirari-metal-1" || !std::getline(in, onnx_str) ||
        !std::getline(in, sha) ||
        !(in >> opt_shape.dims[0] >> opt_shape.dims[1] >> opt_shape.dims[2] >> opt_shape.dims[3])) {
      return refuse(RefusalCode::ModelMismatch, "Corrupt Metal artifact manifest");
    }

    auto graph = lower::load_onnx_file(onnx_str);
    if (!graph) return std::unexpected(graph.error());
    std::vector<lower::InputShape> in_shapes;
    if (!graph->inputs.empty() && opt_shape.dims[0] > 0) {
      in_shapes.push_back({.name = graph->tensors[graph->inputs[0]].name,
                           .dims = {opt_shape.dims[0], opt_shape.dims[1], opt_shape.dims[2],
                                    opt_shape.dims[3]}});
    }
    if (auto ok = lower::infer_shapes(*graph, in_shapes); !ok) return std::unexpected(ok.error());
    lower::OptimizeOptions opt;
    opt.float16 = true;
    if (auto ok = lower::optimize(*graph, opt); !ok) return std::unexpected(ok.error());

    auto engine = std::make_unique<MetalEngine>();
    for (lower::TensorId tid : graph->inputs) engine->inputs.push_back(graph->tensors[tid].name);
    for (lower::TensorId tid : graph->outputs) engine->outputs.push_back(graph->tensors[tid].name);

    std::unordered_map<lower::TensorId, void*> buf_map;
    std::unordered_map<lower::TensorId, bool> is_nhwc;
    auto retain_buf = [&](const void* data, std::size_t bytes) -> void* {
      @autoreleasepool {
        id<MTLBuffer> b = ctx_->impl()->make_private_or_shared_buffer(data, bytes);
        void* retained = (__bridge_retained void*)b;
        engine->owned_buffers.emplace_back(retained);
        return retained;
      }
    };
    void* dummy = (__bridge void*)ctx_->impl()->dummy_buffer;

    // Upload constant tensors & allocate activation buffers.
    for (std::size_t i = 0; i < graph->tensors.size(); ++i) {
      const auto tid = static_cast<lower::TensorId>(i);
      const auto& t = graph->tensors[i];
      if (t.kind == lower::TensorKind::Input || t.kind == lower::TensorKind::Activation) {
        std::size_t elems = 1;
        for (auto d : t.dims) elems *= static_cast<std::size_t>(std::max<std::int64_t>(d, 1));
        if (std::find(graph->inputs.begin(), graph->inputs.end(), tid) != graph->inputs.end() ||
            std::find(graph->outputs.begin(), graph->outputs.end(), tid) != graph->outputs.end()) {
          buf_map[tid] = nullptr;  // patched from enqueue() inputs/outputs
        } else {
          buf_map[tid] = retain_buf(nullptr, elems * sizeof(std::uint16_t));
        }
        is_nhwc[tid] = false;
      } else if (t.kind == lower::TensorKind::Constant && !t.value.f.empty()) {
        auto halfs = float_vec_to_half(t.value.f);
        buf_map[tid] = retain_buf(halfs.data(), halfs.size() * sizeof(std::uint16_t));
        is_nhwc[tid] = false;
      }
    }

    auto find_io_slot = [&](lower::TensorId tid, bool& out_is_output, std::size_t& out_slot) -> bool {
      for (std::size_t k = 0; k < graph->inputs.size(); ++k) {
        if (graph->inputs[k] == tid) {
          out_is_output = false;
          out_slot = k;
          return true;
        }
      }
      for (std::size_t k = 0; k < graph->outputs.size(); ++k) {
        if (graph->outputs[k] == tid) {
          out_is_output = true;
          out_slot = k;
          return true;
        }
      }
      return false;
    };

    auto push_dispatch = [&](DispatchNode d, const std::vector<lower::TensorId>& tids) {
      const std::size_t di = engine->dispatches.size();
      for (std::size_t a = 0; a < tids.size(); ++a) {
        bool is_out = false;
        std::size_t slot = 0;
        if (tids[a] != lower::kNoTensor && find_io_slot(tids[a], is_out, slot)) {
          engine->io_patches.push_back(
              {.dispatch_idx = di, .arg_idx = a, .is_output = is_out, .io_slot = slot});
        }
      }
      engine->dispatches.push_back(std::move(d));
    };

    auto pack_bytes = [](const auto& s) {
      std::vector<std::byte> b(sizeof(s));
      std::memcpy(b.data(), &s, sizeof(s));
      return b;
    };

    // Compile each graph node into optimal native Metal dispatches.
    for (const auto& node : graph->nodes) {
      if (node.outputs.empty()) continue;
      const auto out_tid = node.outputs[0];
      const auto& out_t = graph->tensors[out_tid];
      auto get_buf = [&](lower::TensorId id) -> void* {
        if (id == lower::kNoTensor) return dummy;
        auto it = buf_map.find(id);
        return it != buf_map.end() && it->second != nullptr ? it->second : dummy;
      };

      if (node.op == lower::OpKind::Conv) {
        const auto& ca = std::get<lower::ConvAttrs>(node.attrs);
        const auto x_tid = node.inputs[lower::kConvX];
        const auto w_tid = node.inputs[lower::kConvW];
        const auto b_tid = node.inputs.size() > lower::kConvB ? node.inputs[lower::kConvB] : lower::kNoTensor;
        const auto r_tid =
            node.inputs.size() > lower::kConvResidual ? node.inputs[lower::kConvResidual] : lower::kNoTensor;
        const auto s_tid =
            node.inputs.size() > lower::kConvSlope ? node.inputs[lower::kConvSlope] : lower::kNoTensor;
        const auto& x_t = graph->tensors[x_tid];
        const auto& w_t = graph->tensors[w_tid];
        const auto cdims = lower::conv_result_dims(out_t.dims, ca.epilogue);
        const auto n = static_cast<std::uint32_t>(x_t.dims[0]);
        const auto c_in = static_cast<std::uint32_t>(x_t.dims[1]);
        const auto h_in = static_cast<std::uint32_t>(x_t.dims[2]);
        const auto w_in = static_cast<std::uint32_t>(x_t.dims[3]);
        const auto c_out = static_cast<std::uint32_t>(cdims[1]);
        const auto h_out = static_cast<std::uint32_t>(cdims[2]);
        const auto w_out = static_cast<std::uint32_t>(cdims[3]);
        const auto kh = static_cast<std::uint32_t>(w_t.dims[2]);
        const auto kw = static_cast<std::uint32_t>(w_t.dims[3]);
        const auto sh = static_cast<std::uint32_t>(ca.strides[0]);
        const auto sw = static_cast<std::uint32_t>(ca.strides[1]);
        const auto dh = static_cast<std::uint32_t>(ca.dilations[0]);
        const auto dw = static_cast<std::uint32_t>(ca.dilations[1]);
        const auto pt = static_cast<std::uint32_t>(ca.pads[0]);
        const auto pl = static_cast<std::uint32_t>(ca.pads[1]);
        const auto act = activation_code(ca.epilogue.act);

        std::vector<float> bias_f(c_out, 0.0F);
        if (b_tid != lower::kNoTensor && !graph->tensors[b_tid].value.f.empty()) {
          bias_f = graph->tensors[b_tid].value.f;
        }
        void* bias_buf = retain_buf(bias_f.data(), bias_f.size() * sizeof(float));
        void* slope_buf = s_tid != lower::kNoTensor && !graph->tensors[s_tid].value.f.empty()
                              ? retain_buf(graph->tensors[s_tid].value.f.data(),
                                           graph->tensors[s_tid].value.f.size() * sizeof(float))
                              : dummy;

        // Optimal Metal kernel selection:
        // 1. Winograd F(2x2, 3x3) on simdgroup_half8x8 (M1-M5)
        // 2. Depthwise fused NHWC FP16
        // 3. Dynamic INT8 dot4 (halved unified-memory weight bandwidth)
        // 4. simdgroup_half8x8 tiled Conv2D
        // 5. General direct Conv2D (groups/dilation/stride/gate/fused DepthToSpace)
        const bool plain_epilogue =
            !ca.epilogue.gate && ca.epilogue.space == 0 && ca.in_slope >= 1.0F;
        const bool can_wino = ctx_->caps().simdgroup_half8x8 && plain_epilogue && ca.group == 1 &&
                              kh == 3 && kw == 3 && sh == 1 && sw == 1 && dh == 1 && dw == 1 && pt == 1 &&
                              pl == 1 && (c_in % 8 == 0) && (c_out % 8 == 0) && h_in == h_out &&
                              w_in == w_out && h_in >= 4 && w_in >= 4;
        const bool can_dw = plain_epilogue && ca.group == c_in && c_in == c_out && c_in > 1 &&
                            r_tid == lower::kNoTensor && !is_nhwc[x_tid];
        const bool can_dot4 = !strict_precision_ && plain_epilogue && ca.group == 1 && sh == 1 && sw == 1 &&
                              dh == 1 && dw == 1 && (c_in % 16 == 0) && (c_out % 16 == 0) && kw <= 9 &&
                              !w_t.value.f.empty() && (ca.in_scale > 0.0F);
        const bool can_sg = ctx_->caps().simdgroup_half8x8 && plain_epilogue && ca.group == 1 && sh == 1 &&
                            sw == 1 && dh == 1 && dw == 1 && (c_in % 8 == 0) && (c_out % 8 == 0) &&
                            kw <= 7 && !w_t.value.f.empty();

        if (can_wino || can_dot4 || can_sg) {
          // Convert NCHW input -> NHWC scratch.
          void* x_nhwc = retain_buf(nullptr, static_cast<std::size_t>(n * h_in * w_in * c_in) * 2);
          void* y_nhwc = retain_buf(nullptr, static_cast<std::size_t>(n * h_out * w_out * c_out) * 2);
          void* r_nhwc = dummy;
          if (r_tid != lower::kNoTensor) {
            r_nhwc = retain_buf(nullptr, static_cast<std::size_t>(n * h_out * w_out * c_out) * 2);
            LayoutParams lr{n, c_out, c_out, h_out, w_out, 1};
            push_dispatch(
                DispatchNode{.kernel = "layout_convert_f16",
                             .buffers = {get_buf(r_tid), r_nhwc},
                             .offsets = {0, 0},
                             .params = pack_bytes(lr),
                             .grid_x = w_out,
                             .grid_y = h_out,
                             .grid_z = n * c_out,
                             .tg_x = 16,
                             .tg_y = 16,
                             .tg_z = 1,
                             .use_threads_dispatch = true},
                {r_tid, lower::kNoTensor});
          }
          LayoutParams lx{n, c_in, c_in, h_in, w_in, 1};
          push_dispatch(
              DispatchNode{.kernel = "layout_convert_f16",
                           .buffers = {get_buf(x_tid), x_nhwc},
                           .offsets = {0, 0},
                           .params = pack_bytes(lx),
                           .grid_x = w_in,
                           .grid_y = h_in,
                           .grid_z = n * c_in,
                           .tg_x = 16,
                           .tg_y = 16,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {x_tid, lower::kNoTensor});

          if (can_wino) {
            auto wt = pack_winograd_f2x2_weights(w_t.value, c_out, c_in);
            void* w_buf = retain_buf(wt.data(), wt.size() * sizeof(std::uint16_t));
            WinogradParams wp{h_in,          w_in,
                              c_in,          c_out,
                              act,           ca.epilogue.alpha,
                              ca.epilogue.lo, ca.epilogue.hi,
                              r_tid != lower::kNoTensor ? 1u : 0u};
            const std::uint32_t tiles_w = div_up(w_in, 2u);
            const std::uint32_t tiles_h = div_up(h_in, 2u);
            push_dispatch(
                DispatchNode{.kernel = "winograd_f2x2_f16",
                             .buffers = {x_nhwc, w_buf, bias_buf, r_nhwc, slope_buf, y_nhwc},
                             .offsets = {0, 0, 0, 0, 0, 0},
                             .params = pack_bytes(wp),
                             .grid_x = div_up(tiles_w, 8u),
                             .grid_y = tiles_h,
                             .grid_z = n * (c_out / 8u),
                             .tg_x = 32,
                             .tg_y = 1,
                             .tg_z = 1,
                             .use_threads_dispatch = false},
                {});
          } else if (can_dot4) {
            auto [wi8, wsc] = pack_conv_weights_dot4_i8(w_t.value, c_out, c_in, kh, kw);
            void* w_buf = retain_buf(wi8.data(), wi8.size());
            void* sc_buf = retain_buf(wsc.data(), wsc.size() * sizeof(float));
            ConvParams cp{h_in,          w_in,
                          h_out,         w_out,
                          c_in,          c_out,
                          kh,            kw,
                          sh,            sw,
                          dh,            dw,
                          pt,            pl,
                          act,           ca.epilogue.alpha,
                          ca.epilogue.lo, ca.epilogue.hi,
                          r_tid != lower::kNoTensor ? 1u : 0u};
            push_dispatch(
                DispatchNode{.kernel = "conv_dot4_i8_f16",
                             .buffers = {x_nhwc, w_buf, sc_buf, bias_buf, r_nhwc, slope_buf, y_nhwc},
                             .offsets = {0, 0, 0, 0, 0, 0, 0},
                             .params = pack_bytes(cp),
                             .grid_x = div_up(w_out, 16u),
                             .grid_y = h_out,
                             .grid_z = n * div_up(c_out / 16u, 2u),
                             .tg_x = 64,
                             .tg_y = 1,
                             .tg_z = 1,
                             .use_threads_dispatch = false},
                {});
          } else {
            auto wf = pack_conv_weights_simdgroup_f16(w_t.value, c_out, c_in, kh, kw);
            void* w_buf = retain_buf(wf.data(), wf.size() * sizeof(std::uint16_t));
            ConvParams cp{h_in,          w_in,
                          h_out,         w_out,
                          c_in,          c_out,
                          kh,            kw,
                          sh,            sw,
                          dh,            dw,
                          pt,            pl,
                          act,           ca.epilogue.alpha,
                          ca.epilogue.lo, ca.epilogue.hi,
                          r_tid != lower::kNoTensor ? 1u : 0u};
            push_dispatch(
                DispatchNode{.kernel = "conv_simdgroup_f16",
                             .buffers = {x_nhwc, w_buf, bias_buf, r_nhwc, slope_buf, y_nhwc},
                             .offsets = {0, 0, 0, 0, 0, 0},
                             .params = pack_bytes(cp),
                             .grid_x = div_up(w_out, 8u),
                             .grid_y = h_out,
                             .grid_z = n * div_up(c_out / 8u, 2u),
                             .tg_x = 32,
                             .tg_y = 1,
                             .tg_z = 1,
                             .use_threads_dispatch = false},
                {});
          }
          LayoutParams ly{n, c_out, c_out, h_out, w_out, 0};
          push_dispatch(
              DispatchNode{.kernel = "layout_convert_f16",
                           .buffers = {y_nhwc, get_buf(out_tid)},
                           .offsets = {0, 0},
                           .params = pack_bytes(ly),
                           .grid_x = w_out,
                           .grid_y = h_out,
                           .grid_z = n * c_out,
                           .tg_x = 16,
                           .tg_y = 16,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {lower::kNoTensor, out_tid});
        } else if (can_dw) {
          auto wd = pack_depthwise_weights_nhwc_f16(w_t.value, c_in, kh, kw);
          void* w_buf = retain_buf(wd.data(), wd.size() * sizeof(std::uint16_t));
          void* x_nhwc = retain_buf(nullptr, static_cast<std::size_t>(n * h_in * w_in * c_in) * 2);
          void* y_nhwc = retain_buf(nullptr, static_cast<std::size_t>(n * h_out * w_out * c_out) * 2);
          LayoutParams lx{n, c_in, c_in, h_in, w_in, 1};
          push_dispatch(
              DispatchNode{.kernel = "layout_convert_f16",
                           .buffers = {get_buf(x_tid), x_nhwc},
                           .offsets = {0, 0},
                           .params = pack_bytes(lx),
                           .grid_x = w_in,
                           .grid_y = h_in,
                           .grid_z = n * c_in,
                           .tg_x = 16,
                           .tg_y = 16,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {x_tid, lower::kNoTensor});
          DepthwiseParams dp{h_in,           w_in,
                             h_out,          w_out,
                             c_in,           kh,
                             kw,             sh,
                             sw,             dh,
                             dw,             pt,
                             pl,             act,
                             ca.epilogue.alpha, ca.epilogue.lo,
                             ca.epilogue.hi, r_tid != lower::kNoTensor ? 1u : 0u};
          push_dispatch(
              DispatchNode{.kernel = "depthwise_f16",
                           .buffers = {x_nhwc, w_buf, bias_buf, dummy, slope_buf, y_nhwc},
                           .offsets = {0, 0, 0, 0, 0, 0},
                           .params = pack_bytes(dp),
                           .grid_x = w_out,
                           .grid_y = h_out,
                           .grid_z = n * c_out,
                           .tg_x = 16,
                           .tg_y = 16,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {});
          LayoutParams ly{n, c_out, c_out, h_out, w_out, 0};
          push_dispatch(
              DispatchNode{.kernel = "layout_convert_f16",
                           .buffers = {y_nhwc, get_buf(out_tid)},
                           .offsets = {0, 0},
                           .params = pack_bytes(ly),
                           .grid_x = w_out,
                           .grid_y = h_out,
                           .grid_z = n * c_out,
                           .tg_x = 16,
                           .tg_y = 16,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {lower::kNoTensor, out_tid});
        } else {
          DirectConvParams dc{n,
                              c_in,
                              h_in,
                              w_in,
                              c_out,
                              h_out,
                              w_out,
                              kh,
                              kw,
                              sh,
                              sw,
                              dh,
                              dw,
                              pt,
                              pl,
                              static_cast<std::uint32_t>(ca.group),
                              act,
                              ca.epilogue.alpha,
                              ca.epilogue.lo,
                              ca.epilogue.hi,
                              ca.in_slope,
                              r_tid != lower::kNoTensor ? 1u : 0u,
                              ca.epilogue.gate ? 1u : 0u,
                              b_tid != lower::kNoTensor ? 1u : 0u,
                              static_cast<std::uint32_t>(ca.epilogue.space),
                              ca.epilogue.space_mode == lower::BlockMode::Crd ? 1u : 0u,
                              0u,
                              0u};
          push_dispatch(
              DispatchNode{.kernel = "conv_direct_f16",
                           .buffers = {get_buf(x_tid), get_buf(w_tid), bias_buf, get_buf(r_tid), slope_buf,
                                       get_buf(out_tid)},
                           .offsets = {0, 0, 0, 0, 0, 0},
                           .params = pack_bytes(dc),
                           .grid_x = w_out,
                           .grid_y = h_out,
                           .grid_z = n * c_out,
                           .tg_x = 16,
                           .tg_y = 16,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {x_tid, w_tid, lower::kNoTensor, r_tid, lower::kNoTensor, out_tid});
        }
      } else if (node.op == lower::OpKind::ConvTranspose) {
        const auto& ca = std::get<lower::ConvTransposeAttrs>(node.attrs);
        const auto x_tid = node.inputs[0];
        const auto w_tid = node.inputs[1];
        const auto b_tid = node.inputs.size() > 2 ? node.inputs[2] : lower::kNoTensor;
        const auto& x_t = graph->tensors[x_tid];
        const auto& w_t = graph->tensors[w_tid];
        std::vector<float> bias_f(static_cast<std::size_t>(out_t.dims[1]), 0.0F);
        if (b_tid != lower::kNoTensor && !graph->tensors[b_tid].value.f.empty()) {
          bias_f = graph->tensors[b_tid].value.f;
        }
        void* bias_buf = retain_buf(bias_f.data(), bias_f.size() * sizeof(float));
        ConvTransposeParams tp{
            static_cast<std::uint32_t>(x_t.dims[0]), static_cast<std::uint32_t>(x_t.dims[1]),
            static_cast<std::uint32_t>(x_t.dims[2]), static_cast<std::uint32_t>(x_t.dims[3]),
            static_cast<std::uint32_t>(out_t.dims[1]), static_cast<std::uint32_t>(out_t.dims[2]),
            static_cast<std::uint32_t>(out_t.dims[3]), static_cast<std::uint32_t>(w_t.dims[2]),
            static_cast<std::uint32_t>(w_t.dims[3]), static_cast<std::uint32_t>(ca.strides[0]),
            static_cast<std::uint32_t>(ca.strides[1]), static_cast<std::uint32_t>(ca.dilations[0]),
            static_cast<std::uint32_t>(ca.dilations[1]), static_cast<std::uint32_t>(ca.pads[0]),
            static_cast<std::uint32_t>(ca.pads[1]), static_cast<std::uint32_t>(ca.group),
            b_tid != lower::kNoTensor ? 1u : 0u};
        push_dispatch(
            DispatchNode{.kernel = "conv_transpose_f16",
                         .buffers = {get_buf(x_tid), get_buf(w_tid), bias_buf, get_buf(out_tid)},
                         .offsets = {0, 0, 0, 0},
                         .params = pack_bytes(tp),
                         .grid_x = tp.w_out,
                         .grid_y = tp.h_out,
                         .grid_z = tp.n * tp.c_out,
                         .tg_x = 16,
                         .tg_y = 16,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {x_tid, w_tid, lower::kNoTensor, out_tid});
      } else if (node.op == lower::OpKind::MatMul) {
        const auto a_tid = node.inputs[0];
        const auto b_tid = node.inputs[1];
        const auto& a_t = graph->tensors[a_tid];
        const auto& b_t = graph->tensors[b_tid];
        const auto m = static_cast<std::uint32_t>(a_t.dims[a_t.dims.size() - 2]);
        const auto k = static_cast<std::uint32_t>(a_t.dims[a_t.dims.size() - 1]);
        const auto n = static_cast<std::uint32_t>(b_t.dims[b_t.dims.size() - 1]);
        std::uint32_t batches = 1;
        for (std::size_t d = 0; d + 2 < out_t.dims.size(); ++d) {
          batches *= static_cast<std::uint32_t>(out_t.dims[d]);
        }
        MatMulParams mp{batches, m, n, k, m * k, k * n, m * n};
        push_dispatch(
            DispatchNode{.kernel = "matmul_simdgroup_f16",
                         .buffers = {get_buf(a_tid), get_buf(b_tid), get_buf(out_tid)},
                         .offsets = {0, 0, 0},
                         .params = pack_bytes(mp),
                         .grid_x = div_up(n, 8u),
                         .grid_y = div_up(m, 8u),
                         .grid_z = batches,
                         .tg_x = 32,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = false},
            {a_tid, b_tid, out_tid});
      } else if (node.op == lower::OpKind::Add || node.op == lower::OpKind::Sub ||
                 node.op == lower::OpKind::Mul || node.op == lower::OpKind::Div) {
        const auto a_tid = node.inputs[0];
        const auto b_tid = node.inputs[1];
        std::uint32_t count = 1;
        for (auto d : out_t.dims) count *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
        std::uint32_t b_mode = 0u;
        const auto& b_t = graph->tensors[b_tid];
        std::uint32_t b_count = 1;
        for (auto d : b_t.dims) b_count *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
        if (b_count == 1) b_mode = 1u;
        else if (b_count != count && out_t.dims.size() == 4) b_mode = 2u;
        const std::uint32_t op = node.op == lower::OpKind::Add
                                     ? 0u
                                     : (node.op == lower::OpKind::Sub
                                            ? 1u
                                            : (node.op == lower::OpKind::Mul ? 2u : 3u));
        const std::uint32_t c = out_t.dims.size() == 4 ? static_cast<std::uint32_t>(out_t.dims[1]) : 1u;
        const std::uint32_t hw =
            out_t.dims.size() == 4 ? static_cast<std::uint32_t>(out_t.dims[2] * out_t.dims[3]) : 1u;
        BinaryParams bp{count, op, b_mode, c, hw};
        push_dispatch(
            DispatchNode{.kernel = "binary_f16",
                         .buffers = {get_buf(a_tid), get_buf(b_tid), get_buf(out_tid)},
                         .offsets = {0, 0, 0},
                         .params = pack_bytes(bp),
                         .grid_x = count,
                         .grid_y = 1,
                         .grid_z = 1,
                         .tg_x = 256,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, b_tid, out_tid});
      } else if (node.op == lower::OpKind::Relu || node.op == lower::OpKind::LeakyRelu ||
                 node.op == lower::OpKind::Sigmoid || node.op == lower::OpKind::Tanh) {
        const auto a_tid = node.inputs[0];
        std::uint32_t count = 1;
        for (auto d : out_t.dims) count *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
        float alpha = 0.0F;
        std::uint32_t op = 2u;
        if (node.op == lower::OpKind::LeakyRelu) {
          op = 3u;
          alpha = std::get<lower::LeakyReluAttrs>(node.attrs).alpha;
        } else if (node.op == lower::OpKind::Sigmoid) {
          op = 4u;
        } else if (node.op == lower::OpKind::Tanh) {
          op = 6u;
        }
        ElementwiseParams ep{count, op, alpha};
        push_dispatch(
            DispatchNode{.kernel = "elementwise_f16",
                         .buffers = {get_buf(a_tid), dummy, get_buf(out_tid)},
                         .offsets = {0, 0, 0},
                         .params = pack_bytes(ep),
                         .grid_x = count,
                         .grid_y = 1,
                         .grid_z = 1,
                         .tg_x = 256,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, lower::kNoTensor, out_tid});
      } else if (node.op == lower::OpKind::Abs || node.op == lower::OpKind::Neg ||
                 node.op == lower::OpKind::Clip || node.op == lower::OpKind::Reciprocal ||
                 node.op == lower::OpKind::Sin || node.op == lower::OpKind::Cos ||
                 node.op == lower::OpKind::Erf || node.op == lower::OpKind::Pow ||
                 node.op == lower::OpKind::PRelu) {
        const auto a_tid = node.inputs[0];
        std::uint32_t count = 1;
        for (auto d : out_t.dims) count *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
        std::uint32_t uop = 0u;
        float lo = 0.0F, hi = 1.0F;
        void* param_buf = dummy;
        if (node.op == lower::OpKind::Abs) uop = 0u;
        else if (node.op == lower::OpKind::Neg) uop = 1u;
        else if (node.op == lower::OpKind::Clip) {
          uop = 2u;
          if (node.inputs.size() > 1 && node.inputs[1] != lower::kNoTensor &&
              !graph->tensors[node.inputs[1]].value.f.empty()) {
            lo = graph->tensors[node.inputs[1]].value.f[0];
          }
          if (node.inputs.size() > 2 && node.inputs[2] != lower::kNoTensor &&
              !graph->tensors[node.inputs[2]].value.f.empty()) {
            hi = graph->tensors[node.inputs[2]].value.f[0];
          }
        } else if (node.op == lower::OpKind::Reciprocal) uop = 3u;
        else if (node.op == lower::OpKind::Sin) uop = 4u;
        else if (node.op == lower::OpKind::Cos) uop = 5u;
        else if (node.op == lower::OpKind::Erf) uop = 6u;
        else if (node.op == lower::OpKind::Pow) {
          uop = 7u;
          if (node.inputs.size() > 1 && node.inputs[1] != lower::kNoTensor &&
              !graph->tensors[node.inputs[1]].value.f.empty()) {
            lo = graph->tensors[node.inputs[1]].value.f[0];
          }
        } else if (node.op == lower::OpKind::PRelu) {
          uop = 8u;
          if (node.inputs.size() > 1 && node.inputs[1] != lower::kNoTensor &&
              !graph->tensors[node.inputs[1]].value.f.empty()) {
            param_buf = retain_buf(graph->tensors[node.inputs[1]].value.f.data(),
                                   graph->tensors[node.inputs[1]].value.f.size() * sizeof(float));
          }
        }
        const std::uint32_t c = out_t.dims.size() == 4 ? static_cast<std::uint32_t>(out_t.dims[1]) : 1u;
        const std::uint32_t hw =
            out_t.dims.size() == 4 ? static_cast<std::uint32_t>(out_t.dims[2] * out_t.dims[3]) : 1u;
        UnaryParams up{count, uop, lo, hi, c, hw};
        push_dispatch(
            DispatchNode{.kernel = "unary_extra_f16",
                         .buffers = {get_buf(a_tid), param_buf, get_buf(out_tid)},
                         .offsets = {0, 0, 0},
                         .params = pack_bytes(up),
                         .grid_x = count,
                         .grid_y = 1,
                         .grid_z = 1,
                         .tg_x = 256,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, lower::kNoTensor, out_tid});
      } else if (node.op == lower::OpKind::Softmax) {
        const auto a_tid = node.inputs[0];
        std::uint32_t cols = static_cast<std::uint32_t>(out_t.dims.back());
        std::uint32_t total = 1;
        for (auto d : out_t.dims) total *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
        SoftmaxParams sp{total / std::max(cols, 1u), cols};
        push_dispatch(
            DispatchNode{.kernel = "softmax_f16",
                         .buffers = {get_buf(a_tid), get_buf(out_tid)},
                         .offsets = {0, 0},
                         .params = pack_bytes(sp),
                         .grid_x = sp.rows,
                         .grid_y = 1,
                         .grid_z = 1,
                         .tg_x = 256,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = false},
            {a_tid, out_tid});
      } else if (node.op == lower::OpKind::InstanceNormalization) {
        const auto& na = std::get<lower::NormAttrs>(node.attrs);
        const auto a_tid = node.inputs[0];
        const auto g_tid = node.inputs[1];
        const auto b_tid = node.inputs[2];
        void* g_buf = retain_buf(graph->tensors[g_tid].value.f.data(),
                                 graph->tensors[g_tid].value.f.size() * sizeof(float));
        void* b_buf = retain_buf(graph->tensors[b_tid].value.f.data(),
                                 graph->tensors[b_tid].value.f.size() * sizeof(float));
        InstanceNormParams ip{
            static_cast<std::uint32_t>(out_t.dims[0]),
            static_cast<std::uint32_t>(out_t.dims[1]),
            static_cast<std::uint32_t>(out_t.dims[2] * out_t.dims[3]),
            na.epsilon,
            0u,
        };
        push_dispatch(
            DispatchNode{.kernel = "instance_norm_f16",
                         .buffers = {get_buf(a_tid), g_buf, b_buf, get_buf(out_tid)},
                         .offsets = {0, 0, 0, 0},
                         .params = pack_bytes(ip),
                         .grid_x = ip.n * ip.c,
                         .grid_y = 1,
                         .grid_z = 1,
                         .tg_x = 256,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = false},
            {a_tid, lower::kNoTensor, lower::kNoTensor, out_tid});
      } else if (node.op == lower::OpKind::LayerNormalization) {
        const auto& na = std::get<lower::NormAttrs>(node.attrs);
        const auto a_tid = node.inputs[0];
        const auto g_tid = node.inputs[1];
        const auto b_tid = node.inputs.size() > 2 ? node.inputs[2] : lower::kNoTensor;
        const std::uint32_t cols = static_cast<std::uint32_t>(out_t.dims.back());
        std::uint32_t total = 1;
        for (auto d : out_t.dims) total *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
        void* g_buf = retain_buf(graph->tensors[g_tid].value.f.data(),
                                 graph->tensors[g_tid].value.f.size() * sizeof(float));
        void* b_buf = b_tid != lower::kNoTensor
                          ? retain_buf(graph->tensors[b_tid].value.f.data(),
                                       graph->tensors[b_tid].value.f.size() * sizeof(float))
                          : dummy;
        LayerNormParams lp{total / std::max(cols, 1u), cols, na.epsilon,
                           b_tid != lower::kNoTensor ? 1u : 0u};
        push_dispatch(
            DispatchNode{.kernel = "layer_norm_f16",
                         .buffers = {get_buf(a_tid), g_buf, b_buf, get_buf(out_tid)},
                         .offsets = {0, 0, 0, 0},
                         .params = pack_bytes(lp),
                         .grid_x = lp.rows,
                         .grid_y = 1,
                         .grid_z = 1,
                         .tg_x = 256,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = false},
            {a_tid, lower::kNoTensor, lower::kNoTensor, out_tid});
      } else if (node.op == lower::OpKind::DepthToSpace || node.op == lower::OpKind::SpaceToDepth) {
        const auto& ba = std::get<lower::BlockAttrs>(node.attrs);
        const auto a_tid = node.inputs[0];
        const auto& a_t = graph->tensors[a_tid];
        SpaceBlockParams sp{
            static_cast<std::uint32_t>(a_t.dims[0]),
            static_cast<std::uint32_t>(a_t.dims[1]),
            static_cast<std::uint32_t>(a_t.dims[2]),
            static_cast<std::uint32_t>(a_t.dims[3]),
            static_cast<std::uint32_t>(ba.blocksize),
            ba.mode == lower::BlockMode::Crd ? 1u : 0u,
        };
        const bool d2s = (node.op == lower::OpKind::DepthToSpace);
        push_dispatch(
            DispatchNode{.kernel = d2s ? "depth_to_space_f16" : "space_to_depth_f16",
                         .buffers = {get_buf(a_tid), get_buf(out_tid)},
                         .offsets = {0, 0},
                         .params = pack_bytes(sp),
                         .grid_x = static_cast<std::uint32_t>(out_t.dims[3]),
                         .grid_y = static_cast<std::uint32_t>(out_t.dims[2]),
                         .grid_z = static_cast<std::uint32_t>(out_t.dims[0] * out_t.dims[1]),
                         .tg_x = 16,
                         .tg_y = 16,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, out_tid});
      } else if (node.op == lower::OpKind::Concat) {
        std::uint32_t c_offset = 0;
        const auto c_out = static_cast<std::uint32_t>(out_t.dims[1]);
        const auto n = static_cast<std::uint32_t>(out_t.dims[0]);
        const auto hw = static_cast<std::uint32_t>(out_t.dims[2] * out_t.dims[3]);
        for (lower::TensorId in_id : node.inputs) {
          const auto c_in = static_cast<std::uint32_t>(graph->tensors[in_id].dims[1]);
          CopySliceParams cp{n, c_in, c_out, c_offset, hw};
          push_dispatch(
              DispatchNode{.kernel = "concat_copy_ch_f16",
                           .buffers = {get_buf(in_id), get_buf(out_tid)},
                           .offsets = {0, 0},
                           .params = pack_bytes(cp),
                           .grid_x = hw,
                           .grid_y = c_in,
                           .grid_z = n,
                           .tg_x = 64,
                           .tg_y = 1,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {in_id, out_tid});
          c_offset += c_in;
        }
      } else if (node.op == lower::OpKind::Resize) {
        const auto& ra = std::get<lower::ResizeAttrs>(node.attrs);
        const auto a_tid = node.inputs[0];
        const auto& a_t = graph->tensors[a_tid];
        ResizeParams rp{
            static_cast<std::uint32_t>(a_t.dims[0]),
            static_cast<std::uint32_t>(a_t.dims[1]),
            static_cast<std::uint32_t>(a_t.dims[2]),
            static_cast<std::uint32_t>(a_t.dims[3]),
            static_cast<std::uint32_t>(out_t.dims[2]),
            static_cast<std::uint32_t>(out_t.dims[3]),
            ra.mode == lower::ResizeMode::Linear ? 1u : 0u,
            ra.coord == lower::CoordMode::AlignCorners
                ? 2u
                : (ra.coord == lower::CoordMode::Asymmetric ? 3u : 0u),
        };
        push_dispatch(
            DispatchNode{.kernel = "resize_f16",
                         .buffers = {get_buf(a_tid), get_buf(out_tid)},
                         .offsets = {0, 0},
                         .params = pack_bytes(rp),
                         .grid_x = rp.w_out,
                         .grid_y = rp.h_out,
                         .grid_z = rp.n * rp.c,
                         .tg_x = 16,
                         .tg_y = 16,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, out_tid});
      } else if (node.op == lower::OpKind::Pad) {
        const auto& pa = std::get<lower::PadAttrs>(node.attrs);
        const auto a_tid = node.inputs[0];
        const auto& a_t = graph->tensors[a_tid];
        std::int32_t pt = 0, pl = 0;
        if (node.inputs.size() > 1 && graph->tensors[node.inputs[1]].value.i.size() >= 8) {
          pt = static_cast<std::int32_t>(graph->tensors[node.inputs[1]].value.i[2]);
          pl = static_cast<std::int32_t>(graph->tensors[node.inputs[1]].value.i[3]);
        }
        PadParams pp{
            static_cast<std::uint32_t>(a_t.dims[0]),
            static_cast<std::uint32_t>(a_t.dims[1]),
            static_cast<std::uint32_t>(a_t.dims[2]),
            static_cast<std::uint32_t>(a_t.dims[3]),
            static_cast<std::uint32_t>(out_t.dims[2]),
            static_cast<std::uint32_t>(out_t.dims[3]),
            pt,
            pl,
            pa.mode == lower::PadMode::Reflect ? 1u : (pa.mode == lower::PadMode::Edge ? 2u : 0u),
            0.0F,
        };
        push_dispatch(
            DispatchNode{.kernel = "pad_f16",
                         .buffers = {get_buf(a_tid), get_buf(out_tid)},
                         .offsets = {0, 0},
                         .params = pack_bytes(pp),
                         .grid_x = pp.w_out,
                         .grid_y = pp.h_out,
                         .grid_z = pp.n * pp.c,
                         .tg_x = 16,
                         .tg_y = 16,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, out_tid});
      } else if (node.op == lower::OpKind::GridSample) {
        const auto& ga = std::get<lower::GridSampleAttrs>(node.attrs);
        const auto a_tid = node.inputs[0];
        const auto g_tid = node.inputs[1];
        const auto& a_t = graph->tensors[a_tid];
        GridSampleExParams gp{
            static_cast<std::uint32_t>(a_t.dims[0]),
            static_cast<std::uint32_t>(a_t.dims[1]),
            static_cast<std::uint32_t>(a_t.dims[2]),
            static_cast<std::uint32_t>(a_t.dims[3]),
            static_cast<std::uint32_t>(out_t.dims[2]),
            static_cast<std::uint32_t>(out_t.dims[3]),
            ga.mode == lower::GridMode::Nearest ? 1u : 0u,
            ga.padding == lower::GridPadding::Border ? 1u : 0u,
            ga.align_corners ? 1u : 0u,
            ga.grid_nchw ? 1u : 0u,
        };
        push_dispatch(
            DispatchNode{.kernel = "grid_sample_ex_f16",
                         .buffers = {get_buf(a_tid), get_buf(g_tid), get_buf(out_tid)},
                         .offsets = {0, 0, 0},
                         .params = pack_bytes(gp),
                         .grid_x = gp.w_out,
                         .grid_y = gp.h_out,
                         .grid_z = gp.n * gp.c,
                         .tg_x = 16,
                         .tg_y = 16,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, g_tid, out_tid});
      } else if (node.op == lower::OpKind::Identity || node.op == lower::OpKind::Reshape ||
                 node.op == lower::OpKind::Squeeze || node.op == lower::OpKind::Unsqueeze ||
                 node.op == lower::OpKind::Cast) {
        if (!node.inputs.empty() && node.inputs[0] != lower::kNoTensor) {
          std::uint32_t count = 1;
          for (auto d : out_t.dims) count *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
          ElementwiseParams ep{count, 0u, 0.0F};
          // Keep simple alias when possible; emit elementwise copy only if external IO boundary.
          buf_map[out_tid] = buf_map[node.inputs[0]];
          (void)ep;
        }
      }
    }

    if (ctx_->caps().indirect_command_buffers && !engine->dispatches.empty()) {
      auto icb_res = ctx_->create_indirect_graph(static_cast<std::uint32_t>(engine->dispatches.size()));
      if (icb_res) engine->icb = RetainedObj(icb_res.value());
    }

    log_channel("backend")->info("Metal engine compiled: {} dispatches, ICB={}, device={}",
                                 engine->dispatches.size(), engine->icb.ptr != nullptr,
                                 ctx_->caps().device_name);
    return engine;
  }

  std::expected<std::unique_ptr<TensorBuffer>, Refusal> alloc_tensor(TensorType type,
                                                                     const Shape& shape) override {
    const auto bytes = dense_tensor_bytes(type, shape);
    if (bytes == 0) return refuse(RefusalCode::ShapeInvalid, "metal alloc_tensor: invalid shape");
    auto buf = ctx_->alloc_ring_buffer(static_cast<std::size_t>(bytes), true);
    if (!buf) return std::unexpected(buf.error());
    Tensor t{.type = type, .shape = shape, .handle = reinterpret_cast<std::uintptr_t>(buf.value()), .offset = 0};
    return std::make_unique<MetalTensorBuffer>(t, RetainedObj(buf.value()));
  }

  KernelOps* kernels() override { return &ops_; }

  std::expected<void, Refusal> enqueue(Engine& base_engine, std::span<const Tensor> inputs,
                                       std::span<Tensor> outputs) override {
    auto* engine = dynamic_cast<MetalEngine*>(&base_engine);
    if (engine == nullptr) return refuse(RefusalCode::DeviceMismatch, "metal enqueue: foreign engine");
    if (inputs.size() < engine->inputs.size() || outputs.size() < engine->outputs.size()) {
      return refuse(RefusalCode::InputMismatch, "metal enqueue: IO tensor count mismatch");
    }

    // Patch IO tensor handles for this call.
    for (const auto& p : engine->io_patches) {
      const Tensor& t = p.is_output ? outputs[p.io_slot] : inputs[p.io_slot];
      engine->dispatches[p.dispatch_idx].buffers[p.arg_idx] = reinterpret_cast<void*>(t.handle);
      engine->dispatches[p.dispatch_idx].offsets[p.arg_idx] = t.offset;
    }

    @autoreleasepool {
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) return refuse(RefusalCode::DeviceLost, "metal enqueue: commandBuffer failed");
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      for (const auto& d : engine->dispatches) {
        auto pso_res = ctx_->pipeline_for(d.kernel);
        if (!pso_res) {
          [enc endEncoding];
          return std::unexpected(pso_res.error());
        }
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_res.value();
        [enc setComputePipelineState:pso];
        for (std::size_t i = 0; i < d.buffers.size(); ++i) {
          id<MTLBuffer> b = d.buffers[i] != nullptr ? (__bridge id<MTLBuffer>)d.buffers[i]
                                                    : ctx_->impl()->dummy_buffer;
          [enc setBuffer:b offset:d.offsets[i] atIndex:i];
        }
        if (!d.params.empty()) {
          [enc setBytes:d.params.data() length:d.params.size() atIndex:d.buffers.size()];
        }
        if (d.use_threads_dispatch) {
          [enc dispatchThreads:MTLSizeMake(d.grid_x, d.grid_y, d.grid_z)
              threadsPerThreadgroup:MTLSizeMake(d.tg_x, d.tg_y, d.tg_z)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(d.grid_x, d.grid_y, d.grid_z)
              threadsPerThreadgroup:MTLSizeMake(d.tg_x, d.tg_y, d.tg_z)];
        }
      }
      [enc endEncoding];
      const std::uint64_t sig = ctx_->next_ticket();
      [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
      [cb commit];
      ctx_->impl()->last_submitted = sig;
      return {};
    }
  }

  std::expected<Fence, Refusal> signal() override {
    const std::uint64_t sig = ctx_->next_ticket();
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) return refuse(RefusalCode::DeviceLost, "metal signal: commandBuffer failed");
      [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
      [cb commit];
      ctx_->impl()->last_submitted = sig;
    }
    return Fence{.handle = reinterpret_cast<std::uintptr_t>((__bridge void*)ctx_->impl()->timeline),
                 .value = sig};
  }

  std::expected<void, Refusal> wait(const Fence& fence) override {
    if (fence.handle == 0 || fence.value == 0) return {};
    @autoreleasepool {
      id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)reinterpret_cast<void*>(fence.handle);
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) return refuse(RefusalCode::DeviceLost, "metal wait: commandBuffer failed");
      [cb encodeWaitForEvent:ev value:fence.value];
      [cb commit];
    }
    return {};
  }

  void drain() override {
    ctx_->wait_ticket(ctx_->impl()->last_submitted, 5'000'000'000ULL);
    if (vk_ring_ != nullptr) vk_ring_->wait_idle();
  }

 private:
  std::unique_ptr<MetalContext> ctx_;
  std::unique_ptr<VulkanRingBridge> vk_ring_;
  MetalKernelOps ops_;
  std::filesystem::path cache_dir_;
  bool strict_precision_ = false;
};

}  // namespace

std::expected<std::unique_ptr<Backend>, Refusal> create_metal_backend(const BackendInit& init) {
  const auto metallib = locate_metallib_beside_plugin();
  auto ctx = MetalContext::create(metallib.string());
  if (!ctx) return std::unexpected(ctx.error());
  std::unique_ptr<VulkanRingBridge> vk_ring;
  if (init.render != nullptr && init.render->vulkan.has_value()) {
    vk_ring = std::make_unique<VulkanRingBridge>(&*init.render->vulkan);
  }
  const bool strict = (init.trials & kStrictPrecision) != 0U;
  return std::make_unique<MetalBackendImpl>(std::unique_ptr<MetalContext>(ctx.value()), std::move(vk_ring),
                                            init.cache_dir, strict);
}

}  // namespace kirari::gpu::metal
