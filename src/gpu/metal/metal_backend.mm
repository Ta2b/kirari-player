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
#include <unistd.h>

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
#include "kernels/spec/drba_fused.h"
#include "kernels/spec/frame_stats.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/rife_fused.h"
#include "kernels/spec/warp.h"
#include "lower/import.h"
#include "lower/ir.h"
#include "lower/passes.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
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

constexpr std::uint32_t align8(std::uint32_t v) {
  return (v + 7u) & ~7u;
}
constexpr std::int64_t align8_i64(std::int64_t v) {
  return (v + 7) & ~std::int64_t{7};
}

// --- Parameter structs (must match MSL structs identically) ---
struct ConvParams {
  std::uint32_t h_in, w_in, h_out, w_out, c_in, c_out, kh, kw, sh, sw, dh, dw, pt, pl, act;
  float alpha, lo, hi;
  std::uint32_t has_residual;
  std::uint32_t c_in_real, c_out_real;
  float in_slope;
  std::uint32_t has_gate, space;
};
struct Conv1x1Params {
  std::uint32_t pixels, c_in_pad, c_out_pad, c_in_real, c_out_real, act;
  float alpha, lo, hi, in_slope;
  std::uint32_t has_residual, has_gate;
};
struct BinaryVec4Params {
  std::uint32_t count, op;
};
struct DrbaReduceParams {
  std::uint32_t src_h, src_w, dst_h, dst_w, src_plane_off;
};
struct DrbaPrepX0Params {
  std::uint32_t full_h, full_w, enc_h, enc_w, out_h, out_w;
};
struct DrbaStepGlueParams {
  std::uint32_t full_h, full_w, enc_h, enc_w, out_h, out_w, y_h, y_w;
};
struct DrbaFinishParams {
  std::uint32_t full_h, full_w, y_h, y_w, motion;
};
struct RifePrepX0Params {
  std::uint32_t full_h, full_w, out_h, out_w;
};
struct RifeAccumFlowParams {
  std::uint32_t full_h, full_w, y_h, y_w;
  float scale;
  std::uint32_t reset;
};
struct RifeStepGlueParams {
  std::uint32_t full_h, full_w, out_h, out_w, y_h, y_w;
  float reduce;
};
struct RifeFinishParams {
  std::uint32_t full_h, full_w, y_h, y_w, motion, cubic;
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
  std::uint32_t c_in_real, c_out_real;
  float in_slope;
  std::uint32_t has_gate;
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
  std::uint32_t rank, count, op;
  std::uint32_t out_dims[6];
  std::uint32_t a_dims[6];
  std::uint32_t a_strides[6];
  std::uint32_t b_dims[6];
  std::uint32_t b_strides[6];
};

inline bool fill_binary_params(const lower::Dims& out_d, const lower::Dims& a_d, const lower::Dims& b_d,
                               std::uint32_t op, BinaryParams& bp) {
  const std::size_t rank = out_d.size();
  if (rank == 0 || rank > 6 || a_d.size() > rank || b_d.size() > rank) return false;
  bp = {};
  bp.rank = static_cast<std::uint32_t>(rank);
  bp.op = op;
  std::uint32_t count = 1;
  for (std::size_t d = 0; d < rank; ++d) {
    bp.out_dims[d] = static_cast<std::uint32_t>(std::max<std::int64_t>(out_d[d], 1));
    count *= bp.out_dims[d];
  }
  bp.count = count;
  auto fill_side = [&](const lower::Dims& src, std::uint32_t dims[6], std::uint32_t strides[6]) {
    const std::size_t pad = rank - src.size();
    std::uint32_t s = 1;
    for (std::size_t d = rank; d-- > 0;) {
      const std::uint32_t dim =
          d < pad ? 1u : static_cast<std::uint32_t>(std::max<std::int64_t>(src[d - pad], 1));
      dims[d] = dim;
      strides[d] = s;
      s *= dim;
    }
  };
  fill_side(a_d, bp.a_dims, bp.a_strides);
  fill_side(b_d, bp.b_dims, bp.b_strides);
  return true;
}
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
struct IngestTexParams {
  std::uint32_t src_w, src_h, dst_w, dst_h, matrix, range, is_10bit;
};
struct ResampleParams {
  std::uint32_t in_w, in_h, out_w, out_h, channels, filter;
};
struct FrameStatsSampleParams {
  std::uint32_t w, h, grid_w, grid_h;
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
struct WarpBlendPosesParams {
  std::uint32_t w, h, fw, fh;
  std::int32_t win_x, win_y, win_w, win_h;
  float t;
  std::uint32_t has_prev, catmull_rom;
};
struct FillConstParams {
  std::uint32_t count;
  float value;
};
struct SliceParams {
  std::uint32_t in_dims[4];
  std::uint32_t out_dims[4];
  std::int32_t starts[4];
  std::int32_t steps[4];
};
struct TransposeParams {
  std::uint32_t rank, count;
  std::uint32_t in_strides[6];
  std::uint32_t out_dims[6];
  std::uint32_t perm[6];
};
struct AvgPoolParams {
  std::uint32_t n, c, h_in, w_in, h_out, w_out, kh, kw, sh, sw, pt, pl, count_include_pad;
};
struct ReduceParams {
  std::uint32_t outer, reduce_dim, inner, mode;
};
struct TileExpandParams {
  std::uint32_t rank, count;
  std::uint32_t in_dims[6];
  std::uint32_t in_strides[6];
  std::uint32_t out_dims[6];
};

// Host weight packing helpers.
std::vector<std::uint16_t> pack_conv_weights_simdgroup_f16(const lower::Value& w, std::int64_t c_out,
                                                           std::int64_t c_in, std::int64_t kh,
                                                           std::int64_t kw) {
  const std::int64_t c_out_pad = align8_i64(c_out);
  const std::int64_t c_in_pad = align8_i64(c_in);
  const std::int64_t tiles_o = c_out_pad / 8;
  const std::int64_t tiles_c = c_in_pad / 8;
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
            if (oc >= c_out) continue;
            for (std::int64_t ic8 = 0; ic8 < 8; ++ic8) {
              const std::int64_t ic = it * 8 + ic8;
              if (ic >= c_in) continue;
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

// Winograd F(2x2, 3x3) filter transform G * W * G^T packed as [16][COUT_PAD/8][CIN_PAD/8][8 oc][8 ic] half.
std::vector<std::uint16_t> pack_winograd_f2x2_weights(const lower::Value& w, std::int64_t c_out,
                                                      std::int64_t c_in) {
  const std::int64_t c_out_pad = align8_i64(c_out);
  const std::int64_t c_in_pad = align8_i64(c_in);
  const std::int64_t tiles_o = c_out_pad / 8;
  const std::int64_t tiles_c = c_in_pad / 8;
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

  id<MTLBuffer> make_private_buffer(std::size_t bytes) {
    const std::size_t actual = std::max<std::size_t>(bytes, 16);
    return [device newBufferWithLength:actual options:MTLResourceStorageModePrivate];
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
  void* pso = nullptr;  // cached from MetalContext::pipeline_for during load()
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
                    load(vkCmdPipelineBarrier_, "vkCmdPipelineBarrier") &&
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
        .commandBufferCount = static_cast<std::uint32_t>(kStages),
    };
    std::array<VkCommandBuffer, kStages> cmds{};
    if (vkAllocateCommandBuffers_(device_, &cb_info, cmds.data()) != VK_SUCCESS) return;

    VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (std::size_t s = 0; s < kStages; ++s) {
      stages_[s].cmd = cmds[s];
      if (vkCreateFence_(device_, &fence_info, nullptr, &stages_[s].fence) != VK_SUCCESS) return;
    }

    vkGetPhysicalDeviceMemoryProperties_(phys_, &mem_props_);
    valid_ = true;
  }

  ~VulkanRingBridge() {
    if (device_ == nullptr) return;
    wait_idle();
    for (std::size_t s = 0; s < kStages; ++s) {
      destroy_buffer(s);
      if (stages_[s].fence != VK_NULL_HANDLE && vkDestroyFence_ != nullptr) {
        vkDestroyFence_(device_, stages_[s].fence, nullptr);
      }
    }
    if (pool_ != VK_NULL_HANDLE && vkDestroyCommandPool_ != nullptr) {
      vkDestroyCommandPool_(device_, pool_, nullptr);
    }
  }

  VulkanRingBridge(const VulkanRingBridge&) = delete;
  VulkanRingBridge& operator=(const VulkanRingBridge&) = delete;

  static constexpr std::size_t kStages = 2;

  bool valid() const { return valid_; }
  void* mapped(std::size_t stage) const { return stages_[stage % kStages].mapped; }
  std::size_t capacity(std::size_t stage) const { return stages_[stage % kStages].capacity; }

  template <typename Handle>
  static Handle handle_from_u64(std::uint64_t bits) {
    if constexpr (std::is_pointer_v<Handle>) {
      return reinterpret_cast<Handle>(static_cast<std::uintptr_t>(bits));
    } else {
      return static_cast<Handle>(bits);
    }
  }

  void wait_stage(std::size_t stage) {
    Stage& st = stages_[stage % kStages];
    if (!st.submitted || st.fence == VK_NULL_HANDLE) return;
    vkWaitForFences_(device_, 1, &st.fence, VK_TRUE, 5'000'000'000ULL);
    vkResetFences_(device_, 1, &st.fence);
    st.submitted = false;
  }

  void wait_idle() {
    for (std::size_t s = 0; s < kStages; ++s) wait_stage(s);
  }

  std::expected<void, Refusal> ensure_capacity(std::size_t stage, std::size_t bytes) {
    if (!valid_) return refuse(RefusalCode::DeviceMismatch, "metal vk_ring: bridge unavailable");
    const std::size_t s = stage % kStages;
    Stage& st = stages_[s];
    if (st.capacity >= bytes && st.buffer != VK_NULL_HANDLE) return {};
    const std::size_t page = static_cast<std::size_t>(getpagesize());
    const std::size_t alloc_bytes = (bytes + page - 1u) & ~(page - 1u);
    wait_stage(s);
    destroy_buffer(s);

    VkBufferCreateInfo bi{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = alloc_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer_(device_, &bi, nullptr, &st.buffer) != VK_SUCCESS) {
      return refuse(RefusalCode::GpuMemoryExhausted, "metal vk_ring: vkCreateBuffer failed");
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements_(device_, st.buffer, &req);
    const std::uint32_t mem_idx = find_memory_type(
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_idx == UINT32_MAX) {
      destroy_buffer(s);
      return refuse(RefusalCode::GpuMemoryExhausted, "metal vk_ring: no host-visible coherent memory");
    }
    VkMemoryAllocateInfo ai{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_idx,
    };
    if (vkAllocateMemory_(device_, &ai, nullptr, &st.memory) != VK_SUCCESS) {
      destroy_buffer(s);
      return refuse(RefusalCode::GpuMemoryExhausted, "metal vk_ring: vkAllocateMemory failed");
    }
    if (vkBindBufferMemory_(device_, st.buffer, st.memory, 0) != VK_SUCCESS ||
        vkMapMemory_(device_, st.memory, 0, alloc_bytes, 0, &st.mapped) != VK_SUCCESS) {
      destroy_buffer(s);
      return refuse(RefusalCode::VulkanCallFailed, "metal vk_ring: bind/map staging buffer failed");
    }
    st.capacity = alloc_bytes;
    return {};
  }

  std::expected<void, Refusal> copy_to_image(std::size_t stage, VkImage image, std::uint32_t w,
                                             std::uint32_t h, VkSemaphore sem, std::uint64_t wait_val,
                                             std::uint64_t signal_val) {
    return submit_copy(stage, true, image, w, h, sem, wait_val, signal_val);
  }

  std::expected<void, Refusal> copy_from_image(std::size_t stage, VkImage image, std::uint32_t w,
                                               std::uint32_t h, VkSemaphore sem, std::uint64_t wait_val,
                                               std::uint64_t signal_val) {
    return submit_copy(stage, false, image, w, h, sem, wait_val, signal_val);
  }

 private:
  struct Stage {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    std::size_t capacity = 0;
    bool submitted = false;
  };

  void destroy_buffer(std::size_t s) {
    Stage& st = stages_[s];
    if (st.mapped != nullptr && st.memory != VK_NULL_HANDLE && vkUnmapMemory_ != nullptr) {
      vkUnmapMemory_(device_, st.memory);
      st.mapped = nullptr;
    }
    if (st.buffer != VK_NULL_HANDLE && vkDestroyBuffer_ != nullptr) {
      vkDestroyBuffer_(device_, st.buffer, nullptr);
      st.buffer = VK_NULL_HANDLE;
    }
    if (st.memory != VK_NULL_HANDLE && vkFreeMemory_ != nullptr) {
      vkFreeMemory_(device_, st.memory, nullptr);
      st.memory = VK_NULL_HANDLE;
    }
    st.capacity = 0;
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

  std::expected<void, Refusal> submit_copy(std::size_t stage, bool buf_to_img, VkImage image,
                                           std::uint32_t w, std::uint32_t h, VkSemaphore sem,
                                           std::uint64_t wait_val, std::uint64_t signal_val) {
    Stage& st = stages_[stage % kStages];
    if (!valid_ || st.buffer == VK_NULL_HANDLE) {
      return refuse(RefusalCode::DeviceMismatch, "metal vk_ring: staging buffer not ready");
    }
    wait_stage(stage);
    vkResetCommandBuffer_(st.cmd, 0);
    VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer_(st.cmd, &begin) != VK_SUCCESS) {
      return refuse(RefusalCode::VulkanCallFailed, "metal vk_ring: vkBeginCommandBuffer failed");
    }
    const VkImageSubresourceRange full_range{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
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
      VkImageMemoryBarrier pre{
          .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
          .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
          .newLayout = VK_IMAGE_LAYOUT_GENERAL,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .image = image,
          .subresourceRange = full_range,
      };
      vkCmdPipelineBarrier_(st.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                            nullptr, 0, nullptr, 1, &pre);
      vkCmdCopyBufferToImage_(st.cmd, st.buffer, image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
      VkImageMemoryBarrier post{
          .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
          .dstAccessMask =
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT,
          .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
          .newLayout = VK_IMAGE_LAYOUT_GENERAL,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .image = image,
          .subresourceRange = full_range,
      };
      vkCmdPipelineBarrier_(
          st.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
              VK_PIPELINE_STAGE_TRANSFER_BIT,
          0, 0, nullptr, 0, nullptr, 1, &post);
    } else {
      VkImageMemoryBarrier pre{
          .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
          .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
          .newLayout = VK_IMAGE_LAYOUT_GENERAL,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .image = image,
          .subresourceRange = full_range,
      };
      vkCmdPipelineBarrier_(st.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                            nullptr, 0, nullptr, 1, &pre);
      vkCmdCopyImageToBuffer_(st.cmd, image, VK_IMAGE_LAYOUT_GENERAL, st.buffer, 1, &region);
      VkBufferMemoryBarrier post{
          .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = st.buffer,
          .offset = 0,
          .size = VK_WHOLE_SIZE,
      };
      vkCmdPipelineBarrier_(st.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr,
                            1, &post, 0, nullptr);
    }
    if (vkEndCommandBuffer_(st.cmd) != VK_SUCCESS) {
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
        .pCommandBuffers = &st.cmd,
        .signalSemaphoreCount = has_sig ? 1u : 0u,
        .pSignalSemaphores = has_sig ? &sem : nullptr,
    };
    if (lock_queue_ != nullptr) lock_queue_(queue_ctx_, queue_family_, queue_index_);
    const VkResult res = vkQueueSubmit_(queue_, 1, &submit, st.fence);
    if (unlock_queue_ != nullptr) unlock_queue_(queue_ctx_, queue_family_, queue_index_);
    if (res != VK_SUCCESS) {
      return refuse(RefusalCode::VulkanCallFailed,
                    std::format("metal vk_ring: vkQueueSubmit failed ({})", static_cast<int>(res)));
    }
    st.submitted = true;
    return {};
  }

  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  std::array<Stage, kStages> stages_{};
  std::uint32_t queue_family_ = 0;
  std::uint32_t queue_index_ = 0;
  QueueLock lock_queue_ = nullptr;
  QueueLock unlock_queue_ = nullptr;
  void* queue_ctx_ = nullptr;
  VkPhysicalDeviceMemoryProperties mem_props_{};
  bool valid_ = false;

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
  PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier_ = nullptr;
  PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
};

class MetalKernelOps final : public KernelOps {
 public:
  MetalKernelOps(MetalContext* ctx, VulkanRingBridge* vk_ring) : ctx_(ctx), vk_ring_(vk_ring) {}
  ~MetalKernelOps() override { release_held(); }

  void release_held() {
    for (auto& cb : held_vt_cbs_) wait_slot_cb(cb);
    for (auto& f : held_vt_frames_) f.reset();
    for (auto& cb : ingest_host_cb_) wait_slot_cb(cb);
    for (auto& cb : ring_stage_cb_) wait_slot_cb(cb);
  }

  std::expected<void, Refusal> dispatch_simple(std::string_view kernel,
                                               std::span<const std::pair<void*, std::uint64_t>> bufs,
                                               const void* params, std::size_t param_bytes,
                                               MTLSize threads, MTLSize tg, bool wait_done = false,
                                               RetainedObj* out_cb = nullptr) {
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
      if (wait_done) {
        [cb waitUntilCompleted];
      } else if (out_cb != nullptr) {
        *out_cb = RetainedObj((__bridge_retained void*)cb);
      }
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
      if (mem == FrameMemory::VideoToolbox && !is_planar && ctx_->impl()->texture_cache != nullptr) {
        CVPixelBufferRef pb = reinterpret_cast<CVPixelBufferRef>(frame.data->native_plane(0));
        if (pb != nullptr && CVPixelBufferGetPlaneCount(pb) >= 2) {
          const OSType cv_fmt = CVPixelBufferGetPixelFormatType(pb);
          if (cv_fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
              cv_fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) {
            is_10bit = true;
          } else if (cv_fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
                     cv_fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) {
            is_10bit = false;
          }
          const MTLPixelFormat y_fmt = is_10bit ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm;
          const MTLPixelFormat uv_fmt = is_10bit ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm;
          CVMetalTextureRef y_cv = nullptr;
          CVMetalTextureRef uv_cv = nullptr;
          const std::size_t y_w = CVPixelBufferGetWidthOfPlane(pb, 0);
          const std::size_t y_h = CVPixelBufferGetHeightOfPlane(pb, 0);
          const std::size_t uv_w = CVPixelBufferGetWidthOfPlane(pb, 1);
          const std::size_t uv_h = CVPixelBufferGetHeightOfPlane(pb, 1);
          const CVReturn yr = CVMetalTextureCacheCreateTextureFromImage(
              kCFAllocatorDefault, ctx_->impl()->texture_cache, pb, nullptr, y_fmt, y_w, y_h, 0, &y_cv);
          const CVReturn uvr = CVMetalTextureCacheCreateTextureFromImage(
              kCFAllocatorDefault, ctx_->impl()->texture_cache, pb, nullptr, uv_fmt, uv_w, uv_h, 1, &uv_cv);
          if (yr == kCVReturnSuccess && uvr == kCVReturnSuccess && y_cv != nullptr && uv_cv != nullptr) {
            auto pso_res = ctx_->pipeline_for("ingest_yuv_tex_to_rgb_f16");
            if (pso_res) {
              const kernels::Matrix km =
                  frame.color.matrix == ColorMatrix::Bt601
                      ? kernels::Matrix::Bt601
                      : (frame.color.matrix == ColorMatrix::Bt2020Ncl ? kernels::Matrix::Bt2020Ncl
                                                                     : kernels::Matrix::Bt709);
              const kernels::Range kr =
                  frame.color.range == ColorRange::Full ? kernels::Range::Full : kernels::Range::Limited;
              pair_k_ = kernels::coefficients(km);
              pair_levels_ = kernels::pair_levels(kr);
              const IngestTexParams itp{
                  .src_w = src_w,
                  .src_h = src_h,
                  .dst_w = dst_w,
                  .dst_h = dst_h,
                  .matrix = frame.color.matrix == ColorMatrix::Bt601
                                ? 0u
                                : (frame.color.matrix == ColorMatrix::Bt2020Ncl ? 2u : 1u),
                  .range = frame.color.range == ColorRange::Full ? 1u : 0u,
                  .is_10bit = is_10bit ? 1u : 0u,
              };
              id<MTLTexture> y_tex = CVMetalTextureGetTexture(y_cv);
              id<MTLTexture> uv_tex = CVMetalTextureGetTexture(uv_cv);
              id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_res.value();
              id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
              if (cb == nil) {
                CFRelease(y_cv);
                CFRelease(uv_cv);
                return refuse(RefusalCode::DeviceLost, "metal ingest: commandBuffer failed");
              }
              id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
              [enc setComputePipelineState:pso];
              [enc setTexture:y_tex atIndex:0];
              [enc setTexture:uv_tex atIndex:1];
              [enc setBuffer:(__bridge id<MTLBuffer>)reinterpret_cast<void*>(rgb.handle)
                      offset:rgb.offset
                     atIndex:0];
              [enc setBytes:&itp length:sizeof(itp) atIndex:1];
              [enc dispatchThreads:MTLSizeMake(dst_w, dst_h, 1)
                  threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
              [enc endEncoding];
              const std::uint64_t sig = ctx_->next_ticket();
              [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
              [cb commit];
              ctx_->impl()->last_submitted = sig;
              // Retain the VideoToolbox frame until this command buffer completes so the IOSurface
              // cannot be recycled while Metal is still sampling it.
              const std::size_t vt_slot = held_vt_cursor_;
              held_vt_cursor_ = (held_vt_cursor_ + 1u) % kHeldVtFrames;
              wait_slot_cb(held_vt_cbs_[vt_slot]);
              held_vt_frames_[vt_slot] = frame.data;
              held_vt_cbs_[vt_slot] = RetainedObj((__bridge_retained void*)cb);
              CFRelease(y_cv);
              CFRelease(uv_cv);
              CVMetalTextureCacheFlush(ctx_->impl()->texture_cache, 0);
              return {};
            }
          }
          if (y_cv != nullptr) CFRelease(y_cv);
          if (uv_cv != nullptr) CFRelease(uv_cv);
        }
      }

      const std::size_t h_slot = ingest_host_cursor_;
      ingest_host_cursor_ = (ingest_host_cursor_ + 1u) % kIngestHostSlots;
      wait_slot_cb(ingest_host_cb_[h_slot]);
      auto ensure_host_plane = [&](std::size_t p_idx, const void* src, std::size_t bytes) -> id<MTLBuffer> {
        const std::size_t actual = std::max<std::size_t>(bytes, 16);
        if (ingest_host_stage_[h_slot][p_idx].ptr == nullptr ||
            ingest_host_bytes_[h_slot][p_idx] < actual) {
          id<MTLBuffer> nb = [ctx_->impl()->device newBufferWithLength:actual
                                                               options:MTLResourceStorageModeShared];
          ingest_host_stage_[h_slot][p_idx] = RetainedObj((__bridge_retained void*)nb);
          ingest_host_bytes_[h_slot][p_idx] = actual;
        }
        id<MTLBuffer> buf = ingest_host_stage_[h_slot][p_idx].as_buffer();
        if (src != nullptr && bytes > 0) std::memcpy([buf contents], src, bytes);
        return buf;
      };

      id<MTLBuffer> b0 = nil;
      id<MTLBuffer> b1 = nil;
      id<MTLBuffer> b2 = ctx_->impl()->dummy_buffer;
      std::size_t y_stride_bytes = 0;
      std::size_t c_stride_bytes = 0;

      if (mem == FrameMemory::Host) {
        const auto p0 = frame.data->host_plane(0);
        const auto p1 = frame.data->host_plane(1);
        const auto p2 = is_planar ? frame.data->host_plane(2) : std::span<const std::byte>{};
        b0 = ensure_host_plane(0, p0.data(), p0.size());
        b1 = ensure_host_plane(1, p1.data(), p1.size());
        if (is_planar) b2 = ensure_host_plane(2, p2.data(), p2.size());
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
        b0 = ensure_host_plane(0, p0_ptr, p0_bytes);
        b1 = ensure_host_plane(1, p1_ptr, p1_bytes);
        if (is_planar && planes >= 3) {
          const void* p2_ptr = CVPixelBufferGetBaseAddressOfPlane(pb, 2);
          const std::size_t p2_bytes =
              CVPixelBufferGetBytesPerRowOfPlane(pb, 2) * CVPixelBufferGetHeightOfPlane(pb, 2);
          b2 = ensure_host_plane(2, p2_ptr, p2_bytes);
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
                             MTLSizeMake(dst_w, dst_h, 1), MTLSizeMake(16, 16, 1),
                             /*wait_done=*/false, &ingest_host_cb_[h_slot]);
    }
  }

  std::expected<void, Refusal> resample(const Tensor& in, kernels::Filter filter,
                                        const Tensor& out) override {
    if (in.handle == 0 || out.handle == 0 || in.type != TensorType::F16 || out.type != TensorType::F16) {
      return refuse(RefusalCode::FormatUnsupported, "metal resample: expects F16 tensors");
    }
    const auto in_w = static_cast<std::uint32_t>(in.shape.dims[3]);
    const auto in_h = static_cast<std::uint32_t>(in.shape.dims[2]);
    const auto out_w = static_cast<std::uint32_t>(out.shape.dims[3]);
    const auto out_h = static_cast<std::uint32_t>(out.shape.dims[2]);
    if (filter == kernels::Filter::Area && (out_w > in_w || out_h > in_h)) {
      return refuse(RefusalCode::FormatUnsupported, "metal resample: Area filter only downscales");
    }
    const std::uint32_t fcode =
        filter == kernels::Filter::Area ? 1u : (filter == kernels::Filter::Spline36 ? 2u : 0u);
    ResampleParams rp{
        .in_w = in_w,
        .in_h = in_h,
        .out_w = out_w,
        .out_h = out_h,
        .channels = static_cast<std::uint32_t>(in.shape.dims[1]),
        .filter = fcode,
    };
    const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
        {reinterpret_cast<void*>(in.handle), in.offset},
        {reinterpret_cast<void*>(out.handle), out.offset},
    }};
    return dispatch_simple("resample_f16", bufs, &rp, sizeof(rp),
                           MTLSizeMake(rp.out_w, rp.out_h, rp.channels), MTLSizeMake(16, 16, 1));
  }

  std::expected<void, Refusal> rife_crop(const Tensor& padded, const Tensor& out) override {
    if (padded.handle == 0 || out.handle == 0 || padded.type != TensorType::F16 ||
        out.type != TensorType::F16) {
      return refuse(RefusalCode::FormatUnsupported, "metal rife_crop: expects F16 tensors");
    }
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
    if (a.handle == 0 || b.handle == 0 || input.handle == 0 || a.type != TensorType::F16 ||
        b.type != TensorType::F16 || input.type != TensorType::F16) {
      return refuse(RefusalCode::FormatUnsupported, "metal rife_input: expects F16 tensors");
    }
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
    if (a.handle == 0 || b.handle == 0 || motion.flow.handle == 0 || motion.mask.handle == 0 ||
        out.handle == 0 || a.type != TensorType::F16 || b.type != TensorType::F16 ||
        motion.flow.type != TensorType::F16 || motion.mask.type != TensorType::F16 ||
        out.type != TensorType::F16) {
      return refuse(RefusalCode::FormatUnsupported, "metal warp_blend: expects F16 tensors");
    }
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

  std::expected<void, Refusal> warp_blend_poses(const Tensor& a, const Tensor& b, const Motion& motion,
                                                const Motion* previous, float t,
                                                const Tensor& out) override {
    if (a.handle == 0 || b.handle == 0 || motion.flow.handle == 0 || motion.mask.handle == 0 ||
        out.handle == 0 || a.type != TensorType::F16 || b.type != TensorType::F16 ||
        motion.flow.type != TensorType::F16 || motion.mask.type != TensorType::F16 ||
        out.type != TensorType::F16) {
      return refuse(RefusalCode::FormatUnsupported, "metal warp_blend_poses: expects F16 tensors");
    }
    if (previous != nullptr) {
      if (previous->flow.handle == 0 || previous->flow.type != TensorType::F16 ||
          previous->flow.shape.dims != motion.flow.shape.dims ||
          previous->area.x != motion.area.x || previous->area.y != motion.area.y ||
          previous->area.width != motion.area.width || previous->area.height != motion.area.height) {
        return refuse(RefusalCode::ShapeInvalid,
                      "metal warp_blend_poses: incompatible previous motion");
      }
    }
    WarpBlendPosesParams wp{
        .w = static_cast<std::uint32_t>(out.shape.dims[3]),
        .h = static_cast<std::uint32_t>(out.shape.dims[2]),
        .fw = static_cast<std::uint32_t>(motion.flow.shape.dims[3]),
        .fh = static_cast<std::uint32_t>(motion.flow.shape.dims[2]),
        .win_x = motion.area.x,
        .win_y = motion.area.y,
        .win_w = motion.area.width,
        .win_h = motion.area.height,
        .t = t,
        .has_prev = previous != nullptr ? 1u : 0u,
        .catmull_rom = motion.warp == kernels::RifeWarp::CatmullRom ? 1u : 0u,
    };
    void* prev_buf = previous != nullptr ? reinterpret_cast<void*>(previous->flow.handle)
                                         : (__bridge void*)ctx_->impl()->dummy_buffer;
    const std::uint64_t prev_off = previous != nullptr ? previous->flow.offset : 0u;
    const std::array<std::pair<void*, std::uint64_t>, 6> bufs = {{
        {reinterpret_cast<void*>(a.handle), a.offset},
        {reinterpret_cast<void*>(b.handle), b.offset},
        {reinterpret_cast<void*>(motion.flow.handle), motion.flow.offset},
        {reinterpret_cast<void*>(motion.mask.handle), motion.mask.offset},
        {prev_buf, prev_off},
        {reinterpret_cast<void*>(out.handle), out.offset},
    }};
    return dispatch_simple("warp_blend_poses_f16", bufs, &wp, sizeof(wp),
                           MTLSizeMake(wp.w, wp.h, 1), MTLSizeMake(16, 16, 1));
  }

  std::expected<void*, Refusal> ensure_ring_stage(std::size_t stage, std::size_t bytes) {
    const std::size_t s = stage % VulkanRingBridge::kStages;
    if (ring_stage_buf_[s].ptr != nullptr && ring_stage_bytes_[s] >= bytes) return ring_stage_buf_[s].ptr;
    @autoreleasepool {
      id<MTLBuffer> buf = [ctx_->impl()->device newBufferWithLength:bytes
                                                            options:MTLResourceStorageModeShared];
      if (buf == nil) {
        return refuse(RefusalCode::GpuMemoryExhausted, "metal write_ring: staging buffer alloc failed");
      }
      ring_stage_buf_[s] = RetainedObj((__bridge_retained void*)buf);
      ring_stage_bytes_[s] = bytes;
      return ring_stage_buf_[s].ptr;
    }
  }

  std::expected<void*, Refusal> ring_target_metal_buffer(std::size_t stage_idx, std::size_t bytes,
                                                         bool& is_zero_copy) {
    is_zero_copy = false;
    wait_slot_cb(ring_stage_cb_[stage_idx]);
    if (bytes > vk_zero_copy_cap_[stage_idx]) {
      // Release any existing Metal wrapper before Vulkan unmaps and reallocates the staging buffer.
      vk_zero_copy_buf_[stage_idx].reset();
      vk_zero_copy_ptr_[stage_idx] = nullptr;
      vk_zero_copy_cap_[stage_idx] = 0;
    }
    if (auto ok = vk_ring_->ensure_capacity(stage_idx, bytes); !ok) return std::unexpected(ok.error());
    void* mapped = vk_ring_->mapped(stage_idx);
    const std::size_t cap = vk_ring_->capacity(stage_idx);
    const std::size_t page = static_cast<std::size_t>(getpagesize());
    const bool aligned = mapped != nullptr && (reinterpret_cast<std::uintptr_t>(mapped) & (page - 1u)) == 0 &&
                         (cap & (page - 1u)) == 0;
    if (aligned) {
      if (vk_zero_copy_buf_[stage_idx].ptr == nullptr || vk_zero_copy_ptr_[stage_idx] != mapped ||
          vk_zero_copy_cap_[stage_idx] != cap) {
        @autoreleasepool {
          id<MTLBuffer> zc = [ctx_->impl()->device newBufferWithBytesNoCopy:mapped
                                                                     length:cap
                                                                    options:MTLResourceStorageModeShared
                                                                deallocator:nil];
          if (zc != nil) {
            vk_zero_copy_buf_[stage_idx] = RetainedObj((__bridge_retained void*)zc);
            vk_zero_copy_ptr_[stage_idx] = mapped;
            vk_zero_copy_cap_[stage_idx] = cap;
          } else {
            vk_zero_copy_buf_[stage_idx].reset();
            vk_zero_copy_ptr_[stage_idx] = nullptr;
            vk_zero_copy_cap_[stage_idx] = 0;
          }
        }
      }
      if (vk_zero_copy_buf_[stage_idx].ptr != nullptr) {
        is_zero_copy = true;
        return vk_zero_copy_buf_[stage_idx].ptr;
      }
    }
    return ensure_ring_stage(stage_idx, bytes);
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
      const std::size_t stage_idx = ring_stage_cursor_;
      ring_stage_cursor_ = (ring_stage_cursor_ + 1u) % VulkanRingBridge::kStages;
      bool zero_copy = false;
      auto stage = ring_target_metal_buffer(stage_idx, bytes, zero_copy);
      if (!stage) return std::unexpected(stage.error());
      if (zero_copy) {
        // Wait for this stage's prior Vulkan transfer before GPU writes directly into it.
        vk_ring_->wait_stage(stage_idx);
        const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
            {reinterpret_cast<void*>(rgb.handle), rgb.offset},
            {stage.value(), 0},
        }};
        if (auto ok = dispatch_simple("write_ring_rgba16", bufs, &rp, sizeof(rp), MTLSizeMake(w, h, 1),
                                      MTLSizeMake(16, 16, 1), /*wait_done=*/true);
            !ok) {
          return ok;
        }
      } else {
        const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
            {reinterpret_cast<void*>(rgb.handle), rgb.offset},
            {stage.value(), 0},
        }};
        if (auto ok = dispatch_simple("write_ring_rgba16", bufs, &rp, sizeof(rp), MTLSizeMake(w, h, 1),
                                      MTLSizeMake(16, 16, 1), /*wait_done=*/true);
            !ok) {
          return ok;
        }
        vk_ring_->wait_stage(stage_idx);
        @autoreleasepool {
          id<MTLBuffer> mb = (__bridge id<MTLBuffer>)stage.value();
          std::memcpy(vk_ring_->mapped(stage_idx), [mb contents], bytes);
        }
      }
      return vk_ring_->copy_to_image(stage_idx, VulkanRingBridge::handle_from_u64<VkImage>(slot.image), w,
                                     h, VulkanRingBridge::handle_from_u64<VkSemaphore>(slot.semaphore),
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

  std::expected<void, Refusal> warp_blend_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                               float t, const RingTarget& target) override {
    if (target.slot == nullptr || target.slot->format != RingFormat::Rgba16Unorm) {
      return refuse(RefusalCode::FormatUnsupported, "metal warp_blend_ring: requires Rgba16Unorm slot");
    }
    if (a.handle == 0 || b.handle == 0 || motion.flow.handle == 0 || motion.mask.handle == 0 ||
        a.type != TensorType::F16 || b.type != TensorType::F16 ||
        motion.flow.type != TensorType::F16 || motion.mask.type != TensorType::F16) {
      return refuse(RefusalCode::FormatUnsupported, "metal warp_blend_ring: expects F16 tensors");
    }
    const RingSlotDesc& slot = *target.slot;
    const std::uint32_t w = static_cast<std::uint32_t>(slot.width);
    const std::uint32_t h = static_cast<std::uint32_t>(slot.height);
    const std::size_t bytes = static_cast<std::size_t>(w) * h * 8u;
    const WarpBlendParams wp{
        .w = w,
        .h = h,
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
    if (slot.image != 0 && vk_ring_ != nullptr && vk_ring_->valid()) {
      const std::size_t stage_idx = ring_stage_cursor_;
      ring_stage_cursor_ = (ring_stage_cursor_ + 1u) % VulkanRingBridge::kStages;
      bool zero_copy = false;
      auto stage = ring_target_metal_buffer(stage_idx, bytes, zero_copy);
      if (!stage) return std::unexpected(stage.error());
      if (zero_copy) vk_ring_->wait_stage(stage_idx);
      const std::array<std::pair<void*, std::uint64_t>, 5> bufs = {{
          {reinterpret_cast<void*>(a.handle), a.offset},
          {reinterpret_cast<void*>(b.handle), b.offset},
          {reinterpret_cast<void*>(motion.flow.handle), motion.flow.offset},
          {reinterpret_cast<void*>(motion.mask.handle), motion.mask.offset},
          {stage.value(), 0},
      }};
      if (auto ok = dispatch_simple("warp_blend_ring_rgba16", bufs, &wp, sizeof(wp), MTLSizeMake(w, h, 1),
                                    MTLSizeMake(16, 16, 1), /*wait_done=*/true);
          !ok) {
        return ok;
      }
      if (!zero_copy) {
        vk_ring_->wait_stage(stage_idx);
        @autoreleasepool {
          id<MTLBuffer> mb = (__bridge id<MTLBuffer>)stage.value();
          std::memcpy(vk_ring_->mapped(stage_idx), [mb contents], bytes);
        }
      }
      return vk_ring_->copy_to_image(stage_idx, VulkanRingBridge::handle_from_u64<VkImage>(slot.image), w,
                                     h, VulkanRingBridge::handle_from_u64<VkSemaphore>(slot.semaphore),
                                     target.sync.wait_value, target.sync.signal_value);
    }
    if (slot.memory.value != 0) {
      const std::array<std::pair<void*, std::uint64_t>, 5> bufs = {{
          {reinterpret_cast<void*>(a.handle), a.offset},
          {reinterpret_cast<void*>(b.handle), b.offset},
          {reinterpret_cast<void*>(motion.flow.handle), motion.flow.offset},
          {reinterpret_cast<void*>(motion.mask.handle), motion.mask.offset},
          {reinterpret_cast<void*>(slot.memory.value), slot.memory_offset},
      }};
      return dispatch_simple("warp_blend_ring_rgba16", bufs, &wp, sizeof(wp), MTLSizeMake(w, h, 1),
                             MTLSizeMake(16, 16, 1));
    }
    return refuse(RefusalCode::FormatUnsupported,
                  "metal warp_blend_ring: requires shared Rgba16Unorm buffer or Vulkan ring bridge");
  }

  std::expected<void, Refusal> warp_blend_poses_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                                     const Motion* previous, float t,
                                                     const RingTarget& target) override {
    if (target.slot == nullptr || target.slot->format != RingFormat::Rgba16Unorm) {
      return refuse(RefusalCode::FormatUnsupported, "metal warp_blend_poses_ring: requires Rgba16Unorm slot");
    }
    if (a.handle == 0 || b.handle == 0 || motion.flow.handle == 0 || motion.mask.handle == 0 ||
        a.type != TensorType::F16 || b.type != TensorType::F16 ||
        motion.flow.type != TensorType::F16 || motion.mask.type != TensorType::F16) {
      return refuse(RefusalCode::FormatUnsupported, "metal warp_blend_poses_ring: expects F16 tensors");
    }
    if (previous != nullptr) {
      if (previous->flow.handle == 0 || previous->flow.type != TensorType::F16 ||
          previous->flow.shape.dims != motion.flow.shape.dims ||
          previous->area.x != motion.area.x || previous->area.y != motion.area.y ||
          previous->area.width != motion.area.width || previous->area.height != motion.area.height) {
        return refuse(RefusalCode::ShapeInvalid,
                      "metal warp_blend_poses_ring: incompatible previous motion");
      }
    }
    const RingSlotDesc& slot = *target.slot;
    const std::uint32_t w = static_cast<std::uint32_t>(slot.width);
    const std::uint32_t h = static_cast<std::uint32_t>(slot.height);
    const std::size_t bytes = static_cast<std::size_t>(w) * h * 8u;
    const WarpBlendPosesParams wp{
        .w = w,
        .h = h,
        .fw = static_cast<std::uint32_t>(motion.flow.shape.dims[3]),
        .fh = static_cast<std::uint32_t>(motion.flow.shape.dims[2]),
        .win_x = motion.area.x,
        .win_y = motion.area.y,
        .win_w = motion.area.width,
        .win_h = motion.area.height,
        .t = t,
        .has_prev = previous != nullptr ? 1u : 0u,
        .catmull_rom = motion.warp == kernels::RifeWarp::CatmullRom ? 1u : 0u,
    };
    void* prev_buf = previous != nullptr ? reinterpret_cast<void*>(previous->flow.handle)
                                         : (__bridge void*)ctx_->impl()->dummy_buffer;
    const std::uint64_t prev_off = previous != nullptr ? previous->flow.offset : 0u;
    if (slot.image != 0 && vk_ring_ != nullptr && vk_ring_->valid()) {
      const std::size_t stage_idx = ring_stage_cursor_;
      ring_stage_cursor_ = (ring_stage_cursor_ + 1u) % VulkanRingBridge::kStages;
      bool zero_copy = false;
      auto stage = ring_target_metal_buffer(stage_idx, bytes, zero_copy);
      if (!stage) return std::unexpected(stage.error());
      if (zero_copy) vk_ring_->wait_stage(stage_idx);
      const std::array<std::pair<void*, std::uint64_t>, 6> bufs = {{
          {reinterpret_cast<void*>(a.handle), a.offset},
          {reinterpret_cast<void*>(b.handle), b.offset},
          {reinterpret_cast<void*>(motion.flow.handle), motion.flow.offset},
          {reinterpret_cast<void*>(motion.mask.handle), motion.mask.offset},
          {prev_buf, prev_off},
          {stage.value(), 0},
      }};
      if (auto ok = dispatch_simple("warp_blend_poses_ring_rgba16", bufs, &wp, sizeof(wp),
                                    MTLSizeMake(w, h, 1), MTLSizeMake(16, 16, 1), /*wait_done=*/true);
          !ok) {
        return ok;
      }
      if (!zero_copy) {
        vk_ring_->wait_stage(stage_idx);
        @autoreleasepool {
          id<MTLBuffer> mb = (__bridge id<MTLBuffer>)stage.value();
          std::memcpy(vk_ring_->mapped(stage_idx), [mb contents], bytes);
        }
      }
      return vk_ring_->copy_to_image(stage_idx, VulkanRingBridge::handle_from_u64<VkImage>(slot.image), w,
                                     h, VulkanRingBridge::handle_from_u64<VkSemaphore>(slot.semaphore),
                                     target.sync.wait_value, target.sync.signal_value);
    }
    if (slot.memory.value != 0) {
      const std::array<std::pair<void*, std::uint64_t>, 6> bufs = {{
          {reinterpret_cast<void*>(a.handle), a.offset},
          {reinterpret_cast<void*>(b.handle), b.offset},
          {reinterpret_cast<void*>(motion.flow.handle), motion.flow.offset},
          {reinterpret_cast<void*>(motion.mask.handle), motion.mask.offset},
          {prev_buf, prev_off},
          {reinterpret_cast<void*>(slot.memory.value), slot.memory_offset},
      }};
      return dispatch_simple("warp_blend_poses_ring_rgba16", bufs, &wp, sizeof(wp), MTLSizeMake(w, h, 1),
                             MTLSizeMake(16, 16, 1));
    }
    return refuse(RefusalCode::FormatUnsupported,
                  "metal warp_blend_poses_ring: requires shared Rgba16Unorm buffer or Vulkan ring bridge");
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
      const std::size_t stage_idx = ring_stage_cursor_;
      ring_stage_cursor_ = (ring_stage_cursor_ + 1u) % VulkanRingBridge::kStages;
      bool zero_copy = false;
      auto stage = ring_target_metal_buffer(stage_idx, bytes, zero_copy);
      if (!stage) return std::unexpected(stage.error());
      if (auto ok = vk_ring_->copy_from_image(
              stage_idx, VulkanRingBridge::handle_from_u64<VkImage>(slot.image), w, h,
              VulkanRingBridge::handle_from_u64<VkSemaphore>(slot.semaphore), sync.wait_value,
              sync.signal_value);
          !ok) {
        return ok;
      }
      vk_ring_->wait_stage(stage_idx);
      if (!zero_copy) {
        @autoreleasepool {
          id<MTLBuffer> mb = (__bridge id<MTLBuffer>)stage.value();
          std::memcpy([mb contents], vk_ring_->mapped(stage_idx), bytes);
        }
      }
      const std::array<std::pair<void*, std::uint64_t>, 2> bufs = {{
          {stage.value(), 0},
          {reinterpret_cast<void*>(rgb.handle), rgb.offset},
      }};
      return dispatch_simple("read_ring_rgba16", bufs, &rp, sizeof(rp), MTLSizeMake(w, h, 1),
                             MTLSizeMake(16, 16, 1), /*wait_done=*/false, &ring_stage_cb_[stage_idx]);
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
    if (a.handle == 0 || b.handle == 0 || frames.handle == 0 || a.type != TensorType::F16 ||
        b.type != TensorType::F16 || frames.type != TensorType::F16) {
      return refuse(RefusalCode::FormatUnsupported, "metal gmfss_frames: expects F16 tensors");
    }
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

  std::expected<void, Refusal> soft_splat_fill(std::span<const SplatJob> jobs, const Tensor& time,
                                               float t) override {
    auto splat_pso_res = ctx_->pipeline_for("soft_splat_f16");
    if (!splat_pso_res) return std::unexpected(splat_pso_res.error());
    auto resolve_pso_res = ctx_->pipeline_for("soft_splat_resolve_f16");
    if (!resolve_pso_res) return std::unexpected(resolve_pso_res.error());
    void* fill_pso_ptr = nullptr;
    if (time.handle != 0) {
      if (time.type != TensorType::F16) {
        return refuse(RefusalCode::FormatUnsupported, "metal soft_splat_fill: time tensor must be F16");
      }
      auto fill_pso_res = ctx_->pipeline_for("fill_constant_f16");
      if (!fill_pso_res) return std::unexpected(fill_pso_res.error());
      fill_pso_ptr = fill_pso_res.value();
    }

    std::size_t max_num_bytes = 0;
    std::size_t max_den_bytes = 0;
    for (const auto& j : jobs) {
      if (j.source.handle == 0 || j.motion.handle == 0 || j.out.handle == 0 ||
          j.source.type != TensorType::F16 || j.motion.type != TensorType::F16 ||
          j.out.type != TensorType::F16 || j.source.shape.dims.size() != 4) {
        return refuse(RefusalCode::InputMismatch, "metal soft_splat_fill: invalid job tensors");
      }
      const std::size_t c = static_cast<std::size_t>(std::max<std::int64_t>(j.source.shape.dims[1], 1));
      const std::size_t h = static_cast<std::size_t>(std::max<std::int64_t>(j.source.shape.dims[2], 1));
      const std::size_t w = static_cast<std::size_t>(std::max<std::int64_t>(j.source.shape.dims[3], 1));
      max_num_bytes = std::max(max_num_bytes, c * h * w * sizeof(std::int32_t));
      max_den_bytes = std::max(max_den_bytes, h * w * sizeof(std::uint32_t));
    }

    @autoreleasepool {
      if (max_num_bytes > splat_num_bytes_) {
        id<MTLBuffer> b = [ctx_->impl()->device newBufferWithLength:max_num_bytes
                                                            options:MTLResourceStorageModePrivate];
        if (b == nil) {
          return refuse(RefusalCode::GpuMemoryExhausted, "metal soft_splat_fill: num buffer alloc failed");
        }
        splat_num_buf_ = RetainedObj((__bridge_retained void*)b);
        splat_num_bytes_ = max_num_bytes;
      }
      if (max_den_bytes > splat_den_bytes_) {
        id<MTLBuffer> b = [ctx_->impl()->device newBufferWithLength:max_den_bytes
                                                            options:MTLResourceStorageModePrivate];
        if (b == nil) {
          return refuse(RefusalCode::GpuMemoryExhausted, "metal soft_splat_fill: den buffer alloc failed");
        }
        splat_den_buf_ = RetainedObj((__bridge_retained void*)b);
        splat_den_bytes_ = max_den_bytes;
      }

      id<MTLComputePipelineState> splat_pso = (__bridge id<MTLComputePipelineState>)splat_pso_res.value();
      id<MTLComputePipelineState> resolve_pso = (__bridge id<MTLComputePipelineState>)resolve_pso_res.value();
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) {
        return refuse(RefusalCode::DeviceLost, "metal soft_splat_fill: commandBuffer failed");
      }

      for (const auto& j : jobs) {
        const std::uint32_t c = static_cast<std::uint32_t>(j.source.shape.dims[1]);
        const std::uint32_t h = static_cast<std::uint32_t>(j.source.shape.dims[2]);
        const std::uint32_t w = static_cast<std::uint32_t>(j.source.shape.dims[3]);
        const std::size_t num_bytes = static_cast<std::size_t>(c) * h * w * sizeof(std::int32_t);
        const std::size_t den_bytes = static_cast<std::size_t>(h) * w * sizeof(std::uint32_t);
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:splat_num_buf_.as_buffer() range:NSMakeRange(0, num_bytes) value:0];
        [blit fillBuffer:splat_den_buf_.as_buffer() range:NSMakeRange(0, den_bytes) value:0];
        [blit endEncoding];

        const SoftSplatParams sp{.c = c, .h = h, .w = w, .s = j.s};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:splat_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)reinterpret_cast<void*>(j.source.handle)
                offset:j.source.offset
               atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)reinterpret_cast<void*>(j.motion.handle)
                offset:j.motion.offset
               atIndex:1];
        [enc setBuffer:splat_num_buf_.as_buffer() offset:0 atIndex:2];
        [enc setBuffer:splat_den_buf_.as_buffer() offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc setComputePipelineState:resolve_pso];
        [enc setBuffer:splat_num_buf_.as_buffer() offset:0 atIndex:0];
        [enc setBuffer:splat_den_buf_.as_buffer() offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)reinterpret_cast<void*>(j.out.handle)
                offset:j.out.offset
               atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(w, h, c) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
      }

      if (time.handle != 0) {
        std::uint64_t count = 1;
        for (std::int64_t d : time.shape.dims) count *= static_cast<std::uint64_t>(std::max<std::int64_t>(d, 1));
        const FillConstParams fp{.count = static_cast<std::uint32_t>(count), .value = t};
        id<MTLComputePipelineState> fill_pso = (__bridge id<MTLComputePipelineState>)fill_pso_ptr;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:fill_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)reinterpret_cast<void*>(time.handle)
                offset:time.offset
               atIndex:0];
        [enc setBytes:&fp length:sizeof(fp) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(fp.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
      }

      const std::uint64_t sig = ctx_->next_ticket();
      [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
      [cb commit];
      ctx_->impl()->last_submitted = sig;
      return {};
    }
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
    auto pso_res = ctx_->pipeline_for("frame_stats_sample_f16");
    if (!pso_res) return std::unexpected(pso_res.error());
    const std::uint64_t ticket = stats_tickets_ + 1;
    StatsSlot& slot = stats_slots_[ticket % kPendingReadbacks];
    const std::size_t grid_bytes =
        static_cast<std::size_t>(kernels::frame_stats::kGridW) * kernels::frame_stats::kGridH * 3U *
        sizeof(float);
    @autoreleasepool {
      wait_slot_cb(slot.cb);
      if (slot.grid_buf.ptr == nullptr) {
        id<MTLBuffer> gb = [ctx_->impl()->device newBufferWithLength:grid_bytes
                                                             options:MTLResourceStorageModeShared];
        if (gb == nil) {
          return refuse(RefusalCode::GpuMemoryExhausted, "metal frame_stats_start: grid buffer alloc failed");
        }
        slot.grid_buf = RetainedObj((__bridge_retained void*)gb);
      }
      const FrameStatsSampleParams sp{
          .w = static_cast<std::uint32_t>(rgb.shape.dims[3]),
          .h = static_cast<std::uint32_t>(rgb.shape.dims[2]),
          .grid_w = static_cast<std::uint32_t>(kernels::frame_stats::kGridW),
          .grid_h = static_cast<std::uint32_t>(kernels::frame_stats::kGridH),
      };
      id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_res.value();
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) return refuse(RefusalCode::DeviceLost, "metal frame_stats_start: commandBuffer failed");
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:(__bridge id<MTLBuffer>)reinterpret_cast<void*>(rgb.handle) offset:rgb.offset atIndex:0];
      [enc setBuffer:slot.grid_buf.as_buffer() offset:0 atIndex:1];
      [enc setBytes:&sp length:sizeof(sp) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(sp.grid_w, sp.grid_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [enc endEncoding];
      const std::uint64_t sig = ctx_->next_ticket();
      [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
      [cb commit];
      ctx_->impl()->last_submitted = sig;
      slot.cb = RetainedObj((__bridge_retained void*)cb);
      slot.transfer = transfer;
      slot.ticket = ticket;
      stats_tickets_ = ticket;
      return ticket;
    }
  }

  std::expected<std::optional<kernels::FrameStats>, Refusal> frame_stats_take(
      std::uint64_t ticket) override {
    StatsSlot& slot = stats_slots_[ticket % kPendingReadbacks];
    if (ticket == 0 || slot.ticket != ticket || slot.grid_buf.ptr == nullptr) {
      return refuse(RefusalCode::SequenceOrder,
                    std::format("metal frame_stats_take: ticket {} stale", ticket));
    }
    @autoreleasepool {
      wait_slot_cb(slot.cb);
      slot.ticket = 0;
      const std::size_t plane_elems =
          static_cast<std::size_t>(kernels::frame_stats::kGridW) * kernels::frame_stats::kGridH;
      const auto* ptr = static_cast<const float*>([slot.grid_buf.as_buffer() contents]);
      kernels::RgbImage image(kernels::frame_stats::kGridW, kernels::frame_stats::kGridH);
      for (std::size_t c = 0; c < 3; ++c) {
        std::memcpy(image.planes[c].data.data(), ptr + c * plane_elems, plane_elems * sizeof(float));
      }
      const auto counts = kernels::ref::frame_counts(image, slot.transfer);
      if (!counts) {
        return refuse(RefusalCode::ShapeInvalid, "metal frame_stats_take: frame_counts failed");
      }
      return std::optional<kernels::FrameStats>(kernels::ref::frame_stats_of(*counts));
    }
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
    RetainedObj cb;
    RetainedObj grid_buf;
    kernels::FrameTransfer transfer = kernels::FrameTransfer::Sdr;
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
  static constexpr std::size_t kHeldVtFrames = static_cast<std::size_t>(kMaxIngestHeldFrames);
  std::array<std::shared_ptr<const FrameData>, kHeldVtFrames> held_vt_frames_;
  std::array<RetainedObj, kHeldVtFrames> held_vt_cbs_;
  std::size_t held_vt_cursor_ = 0;
  static constexpr std::size_t kIngestHostSlots = 2;
  std::array<std::array<RetainedObj, 3>, kIngestHostSlots> ingest_host_stage_;
  std::array<std::array<std::size_t, 3>, kIngestHostSlots> ingest_host_bytes_{};
  std::array<RetainedObj, kIngestHostSlots> ingest_host_cb_;
  std::size_t ingest_host_cursor_ = 0;
  std::array<RetainedObj, VulkanRingBridge::kStages> vk_zero_copy_buf_;
  std::array<void*, VulkanRingBridge::kStages> vk_zero_copy_ptr_{};
  std::array<std::size_t, VulkanRingBridge::kStages> vk_zero_copy_cap_{};
  std::array<RetainedObj, VulkanRingBridge::kStages> ring_stage_buf_;
  std::array<RetainedObj, VulkanRingBridge::kStages> ring_stage_cb_;
  std::array<std::size_t, VulkanRingBridge::kStages> ring_stage_bytes_{};
  std::size_t ring_stage_cursor_ = 0;
  RetainedObj splat_num_buf_;
  RetainedObj splat_den_buf_;
  std::size_t splat_num_bytes_ = 0;
  std::size_t splat_den_bytes_ = 0;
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
    c.rife_fused = true;
    c.drba_fused = true;
    c.gmfss = false;
    c.lanes = 1;
    c.ring_targets = (vk_ring_ != nullptr && vk_ring_->valid());
    c.ring_rgb10a2 = false;
    c.yuv_targets = false;
    return c;
  }

  std::expected<Artifact, Refusal> build(const ModelSpec& model, const ShapeSet& shapes,
                                         Progress& progress) override {
    if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "metal build cancelled");
    if (onnx::is_drba_fused_manifest(model.onnx_path)) {
      auto manifest = onnx::load_drba_manifest(model.onnx_path);
      if (!manifest) return std::unexpected(std::move(manifest.error()));
      if (manifest->pieces.size() != static_cast<std::size_t>(kernels::kDrbaFusedBlocks + 1)) {
        return refuse(RefusalCode::InputMismatch, "metal drba_fused: manifest must have 4 pieces");
      }
      const auto key_hash = hash_key(model.id, model.sha256, shapes.opt);
      const std::string key = std::format("metal_drba_fused_{}_{:016x}", model.id, key_hash);
      std::error_code ec;
      std::filesystem::create_directories(cache_dir_, ec);
      const std::filesystem::path artifact_path = cache_dir_ / (key + ".kmetal");
      const bool reused = std::filesystem::exists(artifact_path);
      std::ofstream out(artifact_path, std::ios::trunc);
      if (!out) return refuse(RefusalCode::CacheIo, "Cannot write Metal drba_fused artifact");
      out << "kirari-metal-drba-fused-1\n" << model.onnx_path.string() << "\n";
      if (progress.report) progress.report(1.0F, "Metal fused DistilDRBA ready");
      return Artifact{.cache_key = key, .path = artifact_path, .reused = reused, .reduced = {}};
    }
    if (onnx::is_rife_fused_manifest(model.onnx_path)) {
      auto manifest = onnx::load_rife_manifest(model.onnx_path);
      if (!manifest) return std::unexpected(std::move(manifest.error()));
      if (manifest->pieces.size() != static_cast<std::size_t>(manifest->plan.blocks + 1)) {
        return refuse(RefusalCode::InputMismatch, "metal rife_fused: manifest piece count mismatch");
      }
      const auto key_hash = hash_key(model.id, model.sha256, shapes.opt);
      const std::string key = std::format("metal_rife_fused_{}_{:016x}", model.id, key_hash);
      std::error_code ec;
      std::filesystem::create_directories(cache_dir_, ec);
      const std::filesystem::path artifact_path = cache_dir_ / (key + ".kmetal");
      const bool reused = std::filesystem::exists(artifact_path);
      std::ofstream out(artifact_path, std::ios::trunc);
      if (!out) return refuse(RefusalCode::CacheIo, "Cannot write Metal rife_fused artifact");
      out << "kirari-metal-rife-fused-1\n" << model.onnx_path.string() << "\n";
      if (progress.report) progress.report(1.0F, "Metal fused RIFE ready");
      return Artifact{.cache_key = key, .path = artifact_path, .reused = reused, .reduced = {}};
    }
    if (progress.report) progress.report(0.1F, "Importing ONNX for Metal");

    auto graph = lower::load_onnx_file(model.onnx_path);
    if (!graph) return std::unexpected(graph.error());

    std::vector<lower::InputShape> in_shapes;
    for (lower::TensorId id : graph->inputs) {
      const auto& input = graph->tensors[id];
      if (graph->inputs.size() == 1) {
        in_shapes.push_back({.name = input.name,
                             .dims = {shapes.opt.dims[0], shapes.opt.dims[1], shapes.opt.dims[2],
                                      shapes.opt.dims[3]}});
        break;
      }
      lower::Dims dims = input.dims;
      if (dims.size() == 4) {
        for (const std::size_t k : {std::size_t{2}, std::size_t{3}}) {
          if (dims[k] < 0 && shapes.opt.dims[k] > 0) dims[k] = shapes.opt.dims[k];
        }
      }
      in_shapes.push_back({.name = input.name, .dims = std::move(dims)});
    }
    if (auto ok = lower::infer_shapes(*graph, in_shapes); !ok) return std::unexpected(ok.error());
    lower::OptimizeOptions opt;
    opt.float16 = true;
    opt.transpose_conv_channels = 256;
    opt.transpose_phases = true;
    opt.transpose_phases_min_pixels = 0;
    if (auto ok = lower::optimize(*graph, opt); !ok) return std::unexpected(ok.error());
    if (lower::fold_float_casts(*graph) > 0) (void)lower::eliminate_dead_code(*graph);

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

  struct MetalDrbaFusedEngine final : public Engine {
    enum class Hint : std::uint8_t { Cold, Same, Follows };
    int height = 0;
    int width = 0;
    std::unique_ptr<MetalEngine> encoder;
    std::array<std::unique_ptr<MetalEngine>, kernels::kDrbaFusedBlocks> blocks;
    std::array<RetainedObj, 3> reduced_img;
    std::array<RetainedObj, 3> encoded;
    RetainedObj x_buf;
    std::array<RetainedObj, 2> y_buf;
    void* pso_reduce = nullptr;
    void* pso_prep_x0 = nullptr;
    void* pso_step_glue = nullptr;
    void* pso_finish = nullptr;
    unsigned first = 0;
    bool warm = false;
    Hint hint = Hint::Cold;
    std::vector<std::string> inputs{"pair01", "pair12"};
    std::vector<std::string> outputs{"out"};

    std::span<const std::string> input_names() const override { return inputs; }
    std::span<const std::string> output_names() const override { return outputs; }
    void next_times_only() override {
      if (warm) hint = Hint::Same;
    }
    void next_pair_follows() override {
      if (warm) hint = Hint::Follows;
    }
  };

  struct MetalRifeFusedEngine final : public Engine {
    enum class Hint : std::uint8_t { Cold, Same, Follows };
    int height = 0;
    int width = 0;
    kernels::RifeFusedPlan plan{};
    bool motion = false;
    bool cubic = false;
    std::unique_ptr<MetalEngine> encoder;
    std::vector<std::unique_ptr<MetalEngine>> blocks;
    std::array<RetainedObj, 2> encoded;
    RetainedObj x_buf;
    RetainedObj y_buf;
    RetainedObj flow_acc;
    void* pso_prep_x0 = nullptr;
    void* pso_accum = nullptr;
    void* pso_step_glue = nullptr;
    void* pso_finish = nullptr;
    unsigned first = 0;
    bool warm = false;
    Hint hint = Hint::Cold;
    std::vector<std::string> inputs{"input"};
    std::vector<std::string> outputs;

    std::span<const std::string> input_names() const override { return inputs; }
    std::span<const std::string> output_names() const override { return outputs; }
    void next_times_only() override {
      if (warm) hint = Hint::Same;
    }
    void next_pair_follows() override {
      if (warm) hint = Hint::Follows;
    }
  };

  static void encode_metal_engine(id<MTLComputeCommandEncoder> enc, MetalEngine& engine,
                                  id<MTLBuffer> dummy_buf,
                                  std::span<const std::pair<void*, std::uint64_t>> inputs,
                                  std::span<const std::pair<void*, std::uint64_t>> outputs) {
    for (const auto& p : engine.io_patches) {
      const auto& io = p.is_output ? outputs[p.io_slot] : inputs[p.io_slot];
      engine.dispatches[p.dispatch_idx].buffers[p.arg_idx] = io.first;
      engine.dispatches[p.dispatch_idx].offsets[p.arg_idx] = io.second;
    }
    for (const auto& d : engine.dispatches) {
      id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)d.pso;
      [enc setComputePipelineState:pso];
      for (std::size_t i = 0; i < d.buffers.size(); ++i) {
        id<MTLBuffer> b = d.buffers[i] != nullptr ? (__bridge id<MTLBuffer>)d.buffers[i] : dummy_buf;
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
  }

  static void encode_glue(id<MTLComputeCommandEncoder> enc, void* pso_ptr, id<MTLBuffer> dummy_buf,
                          std::span<const std::pair<void*, std::uint64_t>> bufs, const void* params,
                          std::size_t params_bytes, MTLSize grid, MTLSize tg) {
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
    [enc setComputePipelineState:pso];
    for (std::size_t i = 0; i < bufs.size(); ++i) {
      id<MTLBuffer> b = bufs[i].first != nullptr ? (__bridge id<MTLBuffer>)bufs[i].first : dummy_buf;
      [enc setBuffer:b offset:bufs[i].second atIndex:i];
    }
    if (params != nullptr && params_bytes > 0) {
      [enc setBytes:params length:params_bytes atIndex:bufs.size()];
    }
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
  }

  std::expected<std::unique_ptr<Engine>, Refusal> load_drba_fused(const std::string& manifest_str) {
    const std::filesystem::path manifest_path(manifest_str);
    auto manifest = onnx::load_drba_manifest(manifest_path);
    if (!manifest) return std::unexpected(std::move(manifest.error()));
    const int h = manifest->height;
    const int w = manifest->width;
    const auto dir = manifest_path.parent_path();

    auto e = std::make_unique<MetalDrbaFusedEngine>();
    e->height = h;
    e->width = w;

    const Shape enc_shape{.dims = {1, 3, h / kernels::kDrbaFusedReduce, w / kernels::kDrbaFusedReduce}};
    auto enc_eng = compile_onnx_to_metal_engine((dir / manifest->pieces[0]).string(), enc_shape);
    if (!enc_eng) return std::unexpected(std::move(enc_eng.error()));
    e->encoder = std::move(*enc_eng);

    std::size_t max_x_bytes = 0;
    std::size_t max_y_bytes = 0;
    for (int k = 0; k < kernels::kDrbaFusedBlocks; ++k) {
      const auto x = kernels::drba_fused_x(k, h, w);
      const auto y = kernels::drba_fused_y(k, h, w);
      const Shape x_shape{.dims = {1, x.channels, x.height, x.width}};
      auto blk = compile_onnx_to_metal_engine((dir / manifest->pieces[static_cast<std::size_t>(k + 1)]).string(),
                                              x_shape);
      if (!blk) return std::unexpected(std::move(blk.error()));
      e->blocks[static_cast<std::size_t>(k)] = std::move(*blk);
      max_x_bytes = std::max(max_x_bytes, static_cast<std::size_t>(x.elements()) * 2);
      max_y_bytes = std::max(max_y_bytes, static_cast<std::size_t>(y.elements()) * 2);
    }

    auto p0 = ctx_->pipeline_for("drba_reduce_rgb_f16");
    auto p1 = ctx_->pipeline_for("drba_prep_x0_f16");
    auto p2 = ctx_->pipeline_for("drba_step_glue_f16");
    auto p3 = ctx_->pipeline_for("drba_finish_f16");
    if (!p0) return std::unexpected(p0.error());
    if (!p1) return std::unexpected(p1.error());
    if (!p2) return std::unexpected(p2.error());
    if (!p3) return std::unexpected(p3.error());
    e->pso_reduce = *p0;
    e->pso_prep_x0 = *p1;
    e->pso_step_glue = *p2;
    e->pso_finish = *p3;

    const std::size_t enc_h = static_cast<std::size_t>(h / kernels::kDrbaFusedReduce);
    const std::size_t enc_w = static_cast<std::size_t>(w / kernels::kDrbaFusedReduce);
    @autoreleasepool {
      for (int i = 0; i < 3; ++i) {
        e->reduced_img[i] = RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(
            3 * enc_h * enc_w * 2));
        e->encoded[i] = RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(
            static_cast<std::size_t>(kernels::kDrbaFusedEncodeChannels) * enc_h * enc_w * 2));
      }
      e->x_buf = RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(max_x_bytes));
      e->y_buf[0] = RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(max_y_bytes));
      e->y_buf[1] = RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(max_y_bytes));
    }
    return e;
  }

  std::expected<std::unique_ptr<Engine>, Refusal> load_rife_fused(const std::string& manifest_str) {
    const std::filesystem::path manifest_path(manifest_str);
    auto manifest = onnx::load_rife_manifest(manifest_path);
    if (!manifest) return std::unexpected(std::move(manifest.error()));
    const int h = manifest->height;
    const int w = manifest->width;
    const auto dir = manifest_path.parent_path();

    auto e = std::make_unique<MetalRifeFusedEngine>();
    e->height = h;
    e->width = w;
    e->plan = manifest->plan;
    e->motion = (manifest->output == onnx::RifeFusedOutput::Motion);
    e->cubic = (manifest->output == onnx::RifeFusedOutput::ImageCubic);
    e->outputs = e->motion ? std::vector<std::string>{"flow", "mask"} : std::vector<std::string>{"output"};

    const Shape enc_shape{.dims = {1, 3, h, w}};
    auto enc_eng = compile_onnx_to_metal_engine((dir / manifest->pieces[0]).string(), enc_shape);
    if (!enc_eng) return std::unexpected(std::move(enc_eng.error()));
    e->encoder = std::move(*enc_eng);

    std::size_t max_x_bytes = 0;
    std::size_t max_y_bytes = 0;
    e->blocks.reserve(static_cast<std::size_t>(e->plan.blocks));
    for (int k = 0; k < e->plan.blocks; ++k) {
      const auto x = kernels::rife_fused_x(e->plan, k, h, w);
      const auto y = kernels::rife_fused_y(e->plan, k, h, w);
      const Shape x_shape{.dims = {1, x.channels, x.height, x.width}};
      auto blk = compile_onnx_to_metal_engine((dir / manifest->pieces[static_cast<std::size_t>(k + 1)]).string(),
                                              x_shape);
      if (!blk) return std::unexpected(std::move(blk.error()));
      e->blocks.push_back(std::move(*blk));
      max_x_bytes = std::max(max_x_bytes, static_cast<std::size_t>(x.elements()) * 2);
      max_y_bytes = std::max(max_y_bytes, static_cast<std::size_t>(y.elements()) * 2);
    }

    auto p0 = ctx_->pipeline_for("rife_prep_x0_f16");
    auto p1 = ctx_->pipeline_for("rife_accum_flow_f16");
    auto p2 = ctx_->pipeline_for("rife_step_glue_f16");
    auto p3 = ctx_->pipeline_for("rife_finish_f16");
    if (!p0) return std::unexpected(p0.error());
    if (!p1) return std::unexpected(p1.error());
    if (!p2) return std::unexpected(p2.error());
    if (!p3) return std::unexpected(p3.error());
    e->pso_prep_x0 = *p0;
    e->pso_accum = *p1;
    e->pso_step_glue = *p2;
    e->pso_finish = *p3;

    const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    @autoreleasepool {
      e->encoded[0] = RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(4 * area * 2));
      e->encoded[1] = RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(4 * area * 2));
      e->x_buf = RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(max_x_bytes));
      e->y_buf = RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(max_y_bytes));
      e->flow_acc =
          RetainedObj((__bridge_retained void*)ctx_->impl()->make_private_buffer(4 * area * sizeof(float)));
    }
    return e;
  }

  std::expected<void, Refusal> enqueue_drba_fused(MetalDrbaFusedEngine& e,
                                                  std::span<const Tensor> inputs,
                                                  std::span<Tensor> outputs) {
    if (inputs.size() != 2 || (outputs.size() != 1 && outputs.size() != 2)) {
      return refuse(RefusalCode::InputMismatch, "metal drba_fused: 2 inputs and 1 or 2 outputs expected");
    }
    const auto hint = e.hint;
    e.hint = MetalDrbaFusedEngine::Hint::Cold;
    const auto h = static_cast<std::uint32_t>(e.height);
    const auto w = static_cast<std::uint32_t>(e.width);
    const auto eh = h / static_cast<std::uint32_t>(kernels::kDrbaFusedReduce);
    const auto ew = w / static_cast<std::uint32_t>(kernels::kDrbaFusedReduce);
    const std::pair<void*, std::uint64_t> p01{reinterpret_cast<void*>(inputs[0].handle), inputs[0].offset};
    const std::pair<void*, std::uint64_t> p12{reinterpret_cast<void*>(inputs[1].handle), inputs[1].offset};
    const std::pair<void*, std::uint64_t> out0{reinterpret_cast<void*>(outputs[0].handle), outputs[0].offset};
    const std::pair<void*, std::uint64_t> out1 =
        outputs.size() == 2 ? std::pair<void*, std::uint64_t>{reinterpret_cast<void*>(outputs[1].handle),
                                                              outputs[1].offset}
                            : std::pair<void*, std::uint64_t>{(__bridge void*)ctx_->impl()->dummy_buffer, 0};

    @autoreleasepool {
      id<MTLBuffer> dummy_buf = ctx_->impl()->dummy_buffer;
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) return refuse(RefusalCode::DeviceLost, "metal drba_fused: commandBuffer failed");
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

      const auto encode_slot = [&](unsigned slot, const std::pair<void*, std::uint64_t>& src,
                                   std::uint32_t plane_off) {
        const DrbaReduceParams rp{h, w, eh, ew, plane_off};
        const std::array<std::pair<void*, std::uint64_t>, 2> rbufs{{src, {e.reduced_img[slot].ptr, 0}}};
        encode_glue(enc, e.pso_reduce, dummy_buf, rbufs, &rp, sizeof(rp), MTLSizeMake(ew, eh, 3),
                    MTLSizeMake(16, 16, 1));
        const std::array<std::pair<void*, std::uint64_t>, 1> ein{{{e.reduced_img[slot].ptr, 0}}};
        const std::array<std::pair<void*, std::uint64_t>, 1> eout{{{e.encoded[slot].ptr, 0}}};
        encode_metal_engine(enc, *e.encoder, dummy_buf, ein, eout);
      };

      if (hint == MetalDrbaFusedEngine::Hint::Cold) {
        e.first = 0;
        encode_slot(0, p01, 0u);
        encode_slot(1, p01, 3u);
        encode_slot(2, p12, 3u);
        e.warm = true;
      } else if (hint == MetalDrbaFusedEngine::Hint::Follows) {
        e.first = (e.first + 1u) % 3u;
        encode_slot((e.first + 2u) % 3u, p12, 3u);
      }

      const unsigned s0 = e.first;
      const unsigned s1 = (e.first + 1u) % 3u;
      const unsigned s2 = (e.first + 2u) % 3u;
      const auto x0_d = kernels::drba_fused_x(0, e.height, e.width);
      const DrbaPrepX0Params xp{h, w, eh, ew, static_cast<std::uint32_t>(x0_d.height),
                                static_cast<std::uint32_t>(x0_d.width)};
      const std::array<std::pair<void*, std::uint64_t>, 8> x0_bufs{{
          {e.reduced_img[s0].ptr, 0},
          {e.reduced_img[s1].ptr, 0},
          {e.reduced_img[s2].ptr, 0},
          {e.encoded[s0].ptr, 0},
          {e.encoded[s1].ptr, 0},
          {e.encoded[s2].ptr, 0},
          p01,
          {e.x_buf.ptr, 0},
      }};
      encode_glue(enc, e.pso_prep_x0, dummy_buf, x0_bufs, &xp, sizeof(xp),
                  MTLSizeMake(xp.out_w, xp.out_h, 1), MTLSizeMake(16, 16, 1));
      const std::array<std::pair<void*, std::uint64_t>, 1> x_in{{{e.x_buf.ptr, 0}}};
      const std::array<std::pair<void*, std::uint64_t>, 1> y0_out{{{e.y_buf[0].ptr, 0}}};
      encode_metal_engine(enc, *e.blocks[0], dummy_buf, x_in, y0_out);

      for (int k = 1; k < kernels::kDrbaFusedBlocks; ++k) {
        const auto xk = kernels::drba_fused_x(k, e.height, e.width);
        const auto yp = kernels::drba_fused_y(k - 1, e.height, e.width);
        const DrbaStepGlueParams gp{
            h,
            w,
            eh,
            ew,
            static_cast<std::uint32_t>(xk.height),
            static_cast<std::uint32_t>(xk.width),
            static_cast<std::uint32_t>(yp.height),
            static_cast<std::uint32_t>(yp.width),
        };
        const std::array<std::pair<void*, std::uint64_t>, 9> gbufs{{
            {e.reduced_img[s0].ptr, 0},
            {e.reduced_img[s1].ptr, 0},
            {e.reduced_img[s2].ptr, 0},
            {e.encoded[s0].ptr, 0},
            {e.encoded[s1].ptr, 0},
            {e.encoded[s2].ptr, 0},
            {e.y_buf[(k - 1) & 1].ptr, 0},
            p01,
            {e.x_buf.ptr, 0},
        }};
        encode_glue(enc, e.pso_step_glue, dummy_buf, gbufs, &gp, sizeof(gp),
                    MTLSizeMake(gp.out_w, gp.out_h, 1), MTLSizeMake(16, 16, 1));
        const std::array<std::pair<void*, std::uint64_t>, 1> yk_out{{{e.y_buf[k & 1].ptr, 0}}};
        encode_metal_engine(enc, *e.blocks[static_cast<std::size_t>(k)], dummy_buf, x_in, yk_out);
      }

      const auto yl = kernels::drba_fused_y(kernels::kDrbaFusedBlocks - 1, e.height, e.width);
      const DrbaFinishParams fp{
          h,
          w,
          static_cast<std::uint32_t>(yl.height),
          static_cast<std::uint32_t>(yl.width),
          outputs.size() == 2 ? 1u : 0u,
      };
      const std::array<std::pair<void*, std::uint64_t>, 5> fbufs{{
          p01,
          p12,
          {e.y_buf[(kernels::kDrbaFusedBlocks - 1) & 1].ptr, 0},
          out0,
          out1,
      }};
      encode_glue(enc, e.pso_finish, dummy_buf, fbufs, &fp, sizeof(fp), MTLSizeMake(w, h, 1),
                  MTLSizeMake(16, 16, 1));
      [enc endEncoding];
      const std::uint64_t sig = ctx_->next_ticket();
      [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
      [cb commit];
      ctx_->impl()->last_submitted = sig;
      return {};
    }
  }

  std::expected<void, Refusal> enqueue_rife_fused(MetalRifeFusedEngine& e,
                                                  std::span<const Tensor> inputs,
                                                  std::span<Tensor> outputs) {
    if (inputs.size() != 1 || outputs.size() < e.outputs.size()) {
      return refuse(RefusalCode::InputMismatch, "metal rife_fused: IO tensor count mismatch");
    }
    const auto hint = e.hint;
    e.hint = MetalRifeFusedEngine::Hint::Cold;
    const auto h = static_cast<std::uint32_t>(e.height);
    const auto w = static_cast<std::uint32_t>(e.width);
    const std::uint64_t img_bytes = static_cast<std::uint64_t>(3) * h * w * 2;
    const std::pair<void*, std::uint64_t> inp{reinterpret_cast<void*>(inputs[0].handle), inputs[0].offset};
    const std::pair<void*, std::uint64_t> out0{reinterpret_cast<void*>(outputs[0].handle), outputs[0].offset};
    const std::pair<void*, std::uint64_t> out1 =
        (e.motion && outputs.size() >= 2)
            ? std::pair<void*, std::uint64_t>{reinterpret_cast<void*>(outputs[1].handle), outputs[1].offset}
            : std::pair<void*, std::uint64_t>{(__bridge void*)ctx_->impl()->dummy_buffer, 0};

    @autoreleasepool {
      id<MTLBuffer> dummy_buf = ctx_->impl()->dummy_buffer;
      id<MTLCommandBuffer> cb = [ctx_->impl()->queue commandBuffer];
      if (cb == nil) return refuse(RefusalCode::DeviceLost, "metal rife_fused: commandBuffer failed");
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

      const auto encode_img = [&](unsigned slot, std::uint64_t plane_byte_off) {
        const std::array<std::pair<void*, std::uint64_t>, 1> ein{{{inp.first, inp.second + plane_byte_off}}};
        const std::array<std::pair<void*, std::uint64_t>, 1> eout{{{e.encoded[slot].ptr, 0}}};
        encode_metal_engine(enc, *e.encoder, dummy_buf, ein, eout);
      };

      if (hint == MetalRifeFusedEngine::Hint::Cold) {
        e.first = 0;
        encode_img(0, 0);
        encode_img(1, img_bytes);
        e.warm = true;
      } else if (hint == MetalRifeFusedEngine::Hint::Follows) {
        e.first ^= 1u;
        encode_img(e.first ^ 1u, img_bytes);
      }

      const unsigned sA = e.first;
      const unsigned sB = e.first ^ 1u;
      const auto x0_d = kernels::rife_fused_x(e.plan, 0, e.height, e.width);
      const RifePrepX0Params xp{h, w, static_cast<std::uint32_t>(x0_d.height),
                                static_cast<std::uint32_t>(x0_d.width)};
      const std::array<std::pair<void*, std::uint64_t>, 4> x0_bufs{{
          inp,
          {e.encoded[sA].ptr, 0},
          {e.encoded[sB].ptr, 0},
          {e.x_buf.ptr, 0},
      }};
      encode_glue(enc, e.pso_prep_x0, dummy_buf, x0_bufs, &xp, sizeof(xp),
                  MTLSizeMake(xp.out_w, xp.out_h, 1), MTLSizeMake(16, 16, 1));
      const std::array<std::pair<void*, std::uint64_t>, 1> x_in{{{e.x_buf.ptr, 0}}};
      const std::array<std::pair<void*, std::uint64_t>, 1> y_out{{{e.y_buf.ptr, 0}}};
      encode_metal_engine(enc, *e.blocks[0], dummy_buf, x_in, y_out);

      for (int k = 1; k < e.plan.blocks; ++k) {
        const auto yp = kernels::rife_fused_y(e.plan, k - 1, e.height, e.width);
        const RifeAccumFlowParams ap{
            h,
            w,
            static_cast<std::uint32_t>(yp.height),
            static_cast<std::uint32_t>(yp.width),
            static_cast<float>(e.plan.reduce[static_cast<std::size_t>(k - 1)]),
            k == 1 ? 1u : 0u,
        };
        const std::array<std::pair<void*, std::uint64_t>, 2> abufs{{
            {e.y_buf.ptr, 0},
            {e.flow_acc.ptr, 0},
        }};
        encode_glue(enc, e.pso_accum, dummy_buf, abufs, &ap, sizeof(ap), MTLSizeMake(w, h, 1),
                    MTLSizeMake(16, 16, 1));

        const auto xk = kernels::rife_fused_x(e.plan, k, e.height, e.width);
        const RifeStepGlueParams gp{
            h,
            w,
            static_cast<std::uint32_t>(xk.height),
            static_cast<std::uint32_t>(xk.width),
            static_cast<std::uint32_t>(yp.height),
            static_cast<std::uint32_t>(yp.width),
            static_cast<float>(e.plan.reduce[static_cast<std::size_t>(k)]),
        };
        const std::array<std::pair<void*, std::uint64_t>, 6> gbufs{{
            inp,
            {e.encoded[sA].ptr, 0},
            {e.encoded[sB].ptr, 0},
            {e.y_buf.ptr, 0},
            {e.flow_acc.ptr, 0},
            {e.x_buf.ptr, 0},
        }};
        encode_glue(enc, e.pso_step_glue, dummy_buf, gbufs, &gp, sizeof(gp),
                    MTLSizeMake(gp.out_w, gp.out_h, 1), MTLSizeMake(16, 16, 1));
        encode_metal_engine(enc, *e.blocks[static_cast<std::size_t>(k)], dummy_buf, x_in, y_out);
      }

      const auto yl = kernels::rife_fused_y(e.plan, e.plan.blocks - 1, e.height, e.width);
      const RifeFinishParams fp{
          h,
          w,
          static_cast<std::uint32_t>(yl.height),
          static_cast<std::uint32_t>(yl.width),
          e.motion ? 1u : 0u,
          e.cubic ? 1u : 0u,
      };
      const std::array<std::pair<void*, std::uint64_t>, 5> fbufs{{
          inp,
          {e.y_buf.ptr, 0},
          {e.flow_acc.ptr, 0},
          out0,
          out1,
      }};
      encode_glue(enc, e.pso_finish, dummy_buf, fbufs, &fp, sizeof(fp), MTLSizeMake(w, h, 1),
                  MTLSizeMake(16, 16, 1));
      [enc endEncoding];
      const std::uint64_t sig = ctx_->next_ticket();
      [cb encodeSignalEvent:ctx_->impl()->timeline value:sig];
      [cb commit];
      ctx_->impl()->last_submitted = sig;
      return {};
    }
  }

  std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact& artifact) override {
    std::ifstream in(artifact.path);
    if (!in) return refuse(RefusalCode::CacheIo, "Cannot open Metal artifact manifest");
    std::string magic, onnx_str, sha;
    Shape opt_shape;
    if (!std::getline(in, magic)) {
      return refuse(RefusalCode::ModelMismatch, "Corrupt Metal artifact manifest");
    }
    if (magic == "kirari-metal-drba-fused-1") {
      if (!std::getline(in, onnx_str)) {
        return refuse(RefusalCode::ModelMismatch, "Corrupt Metal drba_fused manifest");
      }
      return load_drba_fused(onnx_str);
    }
    if (magic == "kirari-metal-rife-fused-1") {
      if (!std::getline(in, onnx_str)) {
        return refuse(RefusalCode::ModelMismatch, "Corrupt Metal rife_fused manifest");
      }
      return load_rife_fused(onnx_str);
    }
    if (magic != "kirari-metal-1" || !std::getline(in, onnx_str) || !std::getline(in, sha) ||
        !(in >> opt_shape.dims[0] >> opt_shape.dims[1] >> opt_shape.dims[2] >> opt_shape.dims[3])) {
      return refuse(RefusalCode::ModelMismatch, "Corrupt Metal artifact manifest");
    }
    return compile_onnx_to_metal_engine(onnx_str, opt_shape);
  }

  std::expected<std::unique_ptr<MetalEngine>, Refusal> compile_onnx_to_metal_engine(
      const std::string& onnx_str, const Shape& opt_shape) {

    auto graph = lower::load_onnx_file(onnx_str);
    if (!graph) return std::unexpected(graph.error());
    std::vector<lower::InputShape> in_shapes;
    for (lower::TensorId id : graph->inputs) {
      const auto& input = graph->tensors[id];
      if (graph->inputs.size() == 1 && opt_shape.dims[0] > 0) {
        in_shapes.push_back({.name = input.name,
                             .dims = {opt_shape.dims[0], opt_shape.dims[1], opt_shape.dims[2],
                                      opt_shape.dims[3]}});
        break;
      }
      lower::Dims dims = input.dims;
      if (dims.size() == 4) {
        for (const std::size_t k : {std::size_t{2}, std::size_t{3}}) {
          if (dims[k] < 0 && opt_shape.dims[k] > 0) dims[k] = opt_shape.dims[k];
        }
      }
      in_shapes.push_back({.name = input.name, .dims = std::move(dims)});
    }
    if (auto ok = lower::infer_shapes(*graph, in_shapes); !ok) return std::unexpected(ok.error());
    lower::OptimizeOptions opt;
    opt.float16 = true;
    opt.transpose_conv_channels = 256;
    opt.transpose_phases = true;
    opt.transpose_phases_min_pixels = 0;
    if (auto ok = lower::optimize(*graph, opt); !ok) return std::unexpected(ok.error());
    if (lower::fold_float_casts(*graph) > 0) (void)lower::eliminate_dead_code(*graph);

    auto engine = std::make_unique<MetalEngine>();
    for (lower::TensorId tid : graph->inputs) engine->inputs.push_back(graph->tensors[tid].name);
    for (lower::TensorId tid : graph->outputs) engine->outputs.push_back(graph->tensors[tid].name);

    struct NhwcSlot {
      void* buf = nullptr;
      std::uint32_t c_pad = 0;
    };
    std::unordered_map<lower::TensorId, void*> buf_map;
    std::unordered_map<lower::TensorId, NhwcSlot> nhwc_buf;
    std::unordered_map<lower::TensorId, lower::TensorId> io_alias;
    std::unordered_map<lower::TensorId, bool> needs_nchw;
    auto retain_buf = [&](const void* data, std::size_t bytes) -> void* {
      @autoreleasepool {
        id<MTLBuffer> b = data == nullptr ? ctx_->impl()->make_private_buffer(bytes)
                                          : ctx_->impl()->make_private_or_shared_buffer(data, bytes);
        void* retained = (__bridge_retained void*)b;
        engine->owned_buffers.emplace_back(retained);
        return retained;
      }
    };
    void* dummy = (__bridge void*)ctx_->impl()->dummy_buffer;

    auto is_graph_input = [&](lower::TensorId tid) {
      return std::find(graph->inputs.begin(), graph->inputs.end(), tid) != graph->inputs.end();
    };
    auto is_graph_output = [&](lower::TensorId tid) {
      return std::find(graph->outputs.begin(), graph->outputs.end(), tid) != graph->outputs.end();
    };
    auto resolve_alias = [&](lower::TensorId tid) -> lower::TensorId {
      for (std::size_t depth = 0; depth < 64; ++depth) {
        auto it = io_alias.find(tid);
        if (it == io_alias.end() || it->second == tid) break;
        tid = it->second;
      }
      return tid;
    };

    // Upload constant tensors & allocate activation buffers.
    for (std::size_t i = 0; i < graph->tensors.size(); ++i) {
      const auto tid = static_cast<lower::TensorId>(i);
      const auto& t = graph->tensors[i];
      if (t.kind == lower::TensorKind::Input || t.kind == lower::TensorKind::Activation) {
        std::size_t elems = 1;
        for (auto d : t.dims) elems *= static_cast<std::size_t>(std::max<std::int64_t>(d, 1));
        if (is_graph_input(tid) || is_graph_output(tid)) {
          buf_map[tid] = nullptr;  // patched from enqueue() inputs/outputs
        } else {
          buf_map[tid] = retain_buf(nullptr, elems * sizeof(std::uint16_t));
        }
      } else if (t.kind == lower::TensorKind::Constant && !t.value.f.empty()) {
        auto halfs = float_vec_to_half(t.value.f);
        buf_map[tid] = retain_buf(halfs.data(), halfs.size() * sizeof(std::uint16_t));
      }
    }

    // Classify Conv nodes that execute natively in NHWC so we can keep activations in NHWC across
    // consecutive convolutions and avoid redundant NCHW <-> NHWC round-trips.
    auto conv_is_nhwc = [&](const lower::Node& node) -> bool {
      if (node.op != lower::OpKind::Conv || node.outputs.empty()) return false;
      const auto& ca = std::get<lower::ConvAttrs>(node.attrs);
      const auto& x_t = graph->tensors[node.inputs[lower::kConvX]];
      const auto& w_t = graph->tensors[node.inputs[lower::kConvW]];
      const auto r_tid =
          node.inputs.size() > lower::kConvResidual ? node.inputs[lower::kConvResidual] : lower::kNoTensor;
      const auto cdims = lower::conv_result_dims(graph->tensors[node.outputs[0]].dims, ca.epilogue);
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
      const bool no_space = ca.epilogue.space <= 1;
      const bool plain_epilogue =
          !ca.epilogue.gate && ca.epilogue.space == 0 && ca.in_slope >= 1.0F;
      const bool can_wino = ctx_->caps().simdgroup_half8x8 && no_space && ca.group == 1 &&
                            kh == 3 && kw == 3 && sh == 1 && sw == 1 && dh == 1 && dw == 1 && pt == 1 &&
                            pl == 1 && c_in >= 8 && c_out >= 8 && h_in == h_out && w_in == w_out &&
                            h_in >= 4 && w_in >= 4 && !w_t.value.f.empty();
      const bool can_1x1 = ctx_->caps().simdgroup_half8x8 && no_space && ca.group == 1 &&
                           kh == 1 && kw == 1 && sh == 1 && sw == 1 && dh == 1 && dw == 1 && pt == 0 &&
                           pl == 0 && c_in >= 1 && c_out >= 1 && !w_t.value.f.empty();
      const bool can_dw = plain_epilogue && ca.group == c_in && c_in == c_out && c_in > 1 &&
                          r_tid == lower::kNoTensor && !w_t.value.f.empty();
      const bool can_dot4 = !strict_precision_ && plain_epilogue && ca.group == 1 && sh == 1 && sw == 1 &&
                            dh == 1 && dw == 1 && (c_in % 16 == 0) && (c_out % 16 == 0) && kw <= 9 &&
                            !w_t.value.f.empty() && (ca.in_scale > 0.0F);
      const bool can_sg = ctx_->caps().simdgroup_half8x8 && no_space && ca.group == 1 && sh <= 2 &&
                          sw <= 2 && dh == 1 && dw == 1 && c_in >= 1 && c_out >= 1 &&
                          kw <= 7 && !w_t.value.f.empty();
      return can_wino || can_1x1 || can_dot4 || can_sg || can_dw;
    };

    for (lower::TensorId out_tid : graph->outputs) needs_nchw[out_tid] = true;
    for (const auto& node : graph->nodes) {
      if (conv_is_nhwc(node)) continue;
      for (lower::TensorId in_tid : node.inputs) {
        if (in_tid != lower::kNoTensor) needs_nchw[in_tid] = true;
      }
    }
    // Propagate needs_nchw backward through alias ops so NHWC outputs consumed by Identity/Cast->NCHW
    // still convert to NCHW when needed.
    for (auto it = graph->nodes.rbegin(); it != graph->nodes.rend(); ++it) {
      const auto& node = *it;
      if ((node.op == lower::OpKind::Identity || node.op == lower::OpKind::Reshape ||
           node.op == lower::OpKind::Squeeze || node.op == lower::OpKind::Unsqueeze ||
           node.op == lower::OpKind::Cast) &&
          !node.outputs.empty() && !node.inputs.empty() && node.inputs[0] != lower::kNoTensor) {
        if (needs_nchw[node.outputs[0]]) needs_nchw[node.inputs[0]] = true;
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
        if (tids[a] == lower::kNoTensor) continue;
        const lower::TensorId resolved = resolve_alias(tids[a]);
        bool is_out = false;
        std::size_t slot = 0;
        if (find_io_slot(resolved, is_out, slot)) {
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

    auto ensure_nhwc = [&](lower::TensorId tid, std::uint32_t n, std::uint32_t c_real,
                           std::uint32_t c_pad, std::uint32_t h, std::uint32_t w) -> void* {
      auto it = nhwc_buf.find(tid);
      if (it != nhwc_buf.end() && it->second.buf != nullptr && it->second.c_pad == c_pad) {
        return it->second.buf;
      }
      auto get_nchw = [&](lower::TensorId id) -> void* {
        if (id == lower::kNoTensor) return dummy;
        auto bit = buf_map.find(resolve_alias(id));
        return bit != buf_map.end() && bit->second != nullptr ? bit->second : dummy;
      };
      void* dst_nhwc = retain_buf(nullptr, static_cast<std::size_t>(n) * h * w * c_pad * 2);
      LayoutParams lp{n, c_real, c_pad, h, w, 1};
      push_dispatch(
          DispatchNode{.kernel = "layout_convert_f16",
                       .buffers = {get_nchw(tid), dst_nhwc},
                       .offsets = {0, 0},
                       .params = pack_bytes(lp),
                       .grid_x = w,
                       .grid_y = h,
                       .grid_z = n * c_pad,
                       .tg_x = 16,
                       .tg_y = 16,
                       .tg_z = 1,
                       .use_threads_dispatch = true},
          {tid, lower::kNoTensor});
      // Do not cache graph inputs in nhwc_buf because their contents change on every enqueue().
      if (!is_graph_input(resolve_alias(tid))) nhwc_buf[tid] = NhwcSlot{dst_nhwc, c_pad};
      return dst_nhwc;
    };

    // Compile each graph node into optimal native Metal dispatches.
    for (const auto& node : graph->nodes) {
      if (node.outputs.empty()) continue;
      auto get_buf = [&](lower::TensorId id) -> void* {
        if (id == lower::kNoTensor) return dummy;
        auto it = buf_map.find(resolve_alias(id));
        return it != buf_map.end() && it->second != nullptr ? it->second : dummy;
      };

      // Handle multi-output Split before the single-output path.
      if (node.op == lower::OpKind::Split) {
        const auto& sa = std::get<lower::SplitAttrs>(node.attrs);
        const auto a_tid = node.inputs[0];
        const auto& a_t = graph->tensors[a_tid];
        if (a_t.dims.size() > 4) {
          return refuse(RefusalCode::ShapeInvalid, "metal load: Split supports rank <= 4");
        }
        const std::size_t rank = a_t.dims.size();
        const std::int64_t norm_axis = sa.axis < 0 ? sa.axis + static_cast<std::int64_t>(rank) : sa.axis;
        if (norm_axis < 0 || norm_axis >= static_cast<std::int64_t>(rank)) {
          return refuse(RefusalCode::ShapeInvalid, "metal load: Split axis out of range");
        }
        const std::size_t ax = static_cast<std::size_t>(norm_axis);
        std::uint32_t offset = 0;
        for (lower::TensorId o_tid : node.outputs) {
          const auto& o_t = graph->tensors[o_tid];
          SliceParams sp{};
          for (std::size_t d = 0; d < 4; ++d) {
            sp.in_dims[d] = d < rank ? static_cast<std::uint32_t>(std::max<std::int64_t>(a_t.dims[d], 1)) : 1u;
            sp.out_dims[d] = d < rank ? static_cast<std::uint32_t>(std::max<std::int64_t>(o_t.dims[d], 1)) : 1u;
            sp.starts[d] = 0;
            sp.steps[d] = 1;
          }
          sp.starts[ax] = static_cast<std::int32_t>(offset);
          const std::uint32_t count =
              sp.out_dims[0] * sp.out_dims[1] * sp.out_dims[2] * sp.out_dims[3];
          push_dispatch(
              DispatchNode{.kernel = "slice_f16",
                           .buffers = {get_buf(a_tid), get_buf(o_tid)},
                           .offsets = {0, 0},
                           .params = pack_bytes(sp),
                           .grid_x = count,
                           .grid_y = 1,
                           .grid_z = 1,
                           .tg_x = 256,
                           .tg_y = 1,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {a_tid, o_tid});
          offset += sp.out_dims[ax];
        }
        continue;
      }

      const auto out_tid = node.outputs[0];
      const auto& out_t = graph->tensors[out_tid];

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

        const auto c_in_pad = align8(c_in);
        const auto c_out_pad = align8(c_out);
        std::vector<float> bias_f(c_out_pad, 0.0F);
        if (b_tid != lower::kNoTensor && !graph->tensors[b_tid].value.f.empty()) {
          const auto& src_b = graph->tensors[b_tid].value.f;
          const std::size_t copy_n = std::min(src_b.size(), static_cast<std::size_t>(c_out));
          std::copy_n(src_b.begin(), copy_n, bias_f.begin());
        }
        void* bias_buf = retain_buf(bias_f.data(), bias_f.size() * sizeof(float));
        void* slope_buf = dummy;
        if (s_tid != lower::kNoTensor && !graph->tensors[s_tid].value.f.empty()) {
          const auto& src_s = graph->tensors[s_tid].value.f;
          std::vector<float> slope_f(std::max<std::size_t>(src_s.size(), c_out_pad), 0.0F);
          std::copy(src_s.begin(), src_s.end(), slope_f.begin());
          slope_buf = retain_buf(slope_f.data(), slope_f.size() * sizeof(float));
        }

        // Optimal Metal kernel selection:
        // 1. Winograd F(2x2, 3x3) on 2x simdgroup_half8x8 (M1-M5), align-8 padded, fused epilogues
        // 2. Dedicated 1x1 pointwise on 4x simdgroup_half8x8 (16 px x 32 ch), zero halo
        // 3. Depthwise fused NHWC FP16
        // 4. Dynamic INT8 dot4 (halved unified-memory weight bandwidth)
        // 5. simdgroup_half8x8 v2 (4 sg/TG: 2 rows x 32 ch, stride 1-2, kw <= 7, align-8 padded)
        // 6. General direct Conv2D (groups/dilation/fused DepthToSpace)
        const bool no_space = ca.epilogue.space <= 1;
        const bool plain_epilogue =
            !ca.epilogue.gate && ca.epilogue.space == 0 && ca.in_slope >= 1.0F;
        const bool can_wino = ctx_->caps().simdgroup_half8x8 && no_space && ca.group == 1 &&
                              kh == 3 && kw == 3 && sh == 1 && sw == 1 && dh == 1 && dw == 1 && pt == 1 &&
                              pl == 1 && c_in >= 8 && c_out >= 8 && h_in == h_out && w_in == w_out &&
                              h_in >= 4 && w_in >= 4 && !w_t.value.f.empty();
        const bool can_1x1 = ctx_->caps().simdgroup_half8x8 && no_space && ca.group == 1 &&
                             kh == 1 && kw == 1 && sh == 1 && sw == 1 && dh == 1 && dw == 1 && pt == 0 &&
                             pl == 0 && c_in >= 1 && c_out >= 1 && !w_t.value.f.empty();
        const bool can_dw = plain_epilogue && ca.group == c_in && c_in == c_out && c_in > 1 &&
                            r_tid == lower::kNoTensor && !w_t.value.f.empty();
        const bool can_dot4 = !strict_precision_ && plain_epilogue && ca.group == 1 && sh == 1 && sw == 1 &&
                              dh == 1 && dw == 1 && (c_in % 16 == 0) && (c_out % 16 == 0) && kw <= 9 &&
                              !w_t.value.f.empty() && (ca.in_scale > 0.0F);
        const bool can_sg = ctx_->caps().simdgroup_half8x8 && no_space && ca.group == 1 && sh <= 2 &&
                            sw <= 2 && dh == 1 && dw == 1 && c_in >= 1 && c_out >= 1 &&
                            kw <= 7 && !w_t.value.f.empty();

        if (can_wino || can_1x1 || can_dot4 || can_sg) {
          const std::uint32_t use_c_in = can_dot4 ? c_in : c_in_pad;
          const std::uint32_t use_c_out = can_dot4 ? c_out : c_out_pad;
          void* x_nhwc = ensure_nhwc(x_tid, n, c_in, use_c_in, h_in, w_in);
          void* y_nhwc =
              retain_buf(nullptr, static_cast<std::size_t>(n) * h_out * w_out * use_c_out * 2);
          void* r_nhwc =
              r_tid != lower::kNoTensor ? ensure_nhwc(r_tid, n, c_out, use_c_out, h_out, w_out) : dummy;

          const std::uint32_t has_res = (ca.epilogue.residual && r_tid != lower::kNoTensor) ? 1u : 0u;
          const std::uint32_t has_gate =
              ca.epilogue.gate ? (r_tid != lower::kNoTensor ? 2u : 1u) : 0u;
          if (can_wino) {
            auto wt = pack_winograd_f2x2_weights(w_t.value, c_out, c_in);
            void* w_buf = retain_buf(wt.data(), wt.size() * sizeof(std::uint16_t));
            WinogradParams wp{h_in,          w_in,
                              c_in_pad,      c_out_pad,
                              act,           ca.epilogue.alpha,
                              ca.epilogue.lo, ca.epilogue.hi,
                              has_res,       c_in,
                              c_out,         ca.in_slope,
                              has_gate};
            const std::uint32_t tiles_w = div_up(w_in, 2u);
            const std::uint32_t tiles_h = div_up(h_in, 2u);
            push_dispatch(
                DispatchNode{.kernel = "winograd_f2x2_f16",
                             .buffers = {x_nhwc, w_buf, bias_buf, r_nhwc, slope_buf, y_nhwc},
                             .offsets = {0, 0, 0, 0, 0, 0},
                             .params = pack_bytes(wp),
                             .grid_x = div_up(tiles_w, 8u),
                             .grid_y = tiles_h,
                             .grid_z = n * div_up(c_out_pad / 8u, 2u),
                             .tg_x = 64,
                             .tg_y = 1,
                             .tg_z = 1,
                             .use_threads_dispatch = false},
                {});
          } else if (can_1x1) {
            auto wf = pack_conv_weights_simdgroup_f16(w_t.value, c_out, c_in, 1, 1);
            void* w_buf = retain_buf(wf.data(), wf.size() * sizeof(std::uint16_t));
            const std::uint32_t pixels = n * h_out * w_out;
            Conv1x1Params p1{pixels,        c_in_pad,
                             c_out_pad,     c_in,
                             c_out,         act,
                             ca.epilogue.alpha, ca.epilogue.lo,
                             ca.epilogue.hi, ca.in_slope,
                             has_res,       has_gate};
            push_dispatch(
                DispatchNode{.kernel = "conv_1x1_simdgroup_f16",
                             .buffers = {x_nhwc, w_buf, bias_buf, r_nhwc, slope_buf, y_nhwc},
                             .offsets = {0, 0, 0, 0, 0, 0},
                             .params = pack_bytes(p1),
                             .grid_x = div_up(pixels, 16u),
                             .grid_y = div_up(c_out_pad / 8u, 4u),
                             .grid_z = 1u,
                             .tg_x = 128,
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
                          has_res,       c_in,
                          c_out,         1.0F,
                          0u,            1u};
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
                          c_in_pad,      c_out_pad,
                          kh,            kw,
                          sh,            sw,
                          dh,            dw,
                          pt,            pl,
                          act,           ca.epilogue.alpha,
                          ca.epilogue.lo, ca.epilogue.hi,
                          has_res,       c_in,
                          c_out,         ca.in_slope,
                          has_gate,      1u};
            push_dispatch(
                DispatchNode{.kernel = "conv_simdgroup_f16",
                             .buffers = {x_nhwc, w_buf, bias_buf, r_nhwc, slope_buf, y_nhwc},
                             .offsets = {0, 0, 0, 0, 0, 0},
                             .params = pack_bytes(cp),
                             .grid_x = div_up(w_out, 8u),
                             .grid_y = div_up(h_out, 2u),
                             .grid_z = n * div_up(c_out_pad / 8u, 4u),
                             .tg_x = 128,
                             .tg_y = 1,
                             .tg_z = 1,
                             .use_threads_dispatch = false},
                {});
          }
          nhwc_buf[out_tid] = NhwcSlot{y_nhwc, use_c_out};
          if (needs_nchw[out_tid]) {
            LayoutParams ly{n, c_out, use_c_out, h_out, w_out, 0};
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
          }
        } else if (can_dw) {
          auto wd = pack_depthwise_weights_nhwc_f16(w_t.value, c_in, kh, kw);
          void* w_buf = retain_buf(wd.data(), wd.size() * sizeof(std::uint16_t));
          void* x_nhwc = ensure_nhwc(x_tid, n, c_in, c_in, h_in, w_in);
          void* y_nhwc = retain_buf(nullptr, static_cast<std::size_t>(n) * h_out * w_out * c_out * 2);
          DepthwiseParams dp{h_in,           w_in,
                             h_out,          w_out,
                             c_in,           kh,
                             kw,             sh,
                             sw,             dh,
                             dw,             pt,
                             pl,             act,
                             ca.epilogue.alpha, ca.epilogue.lo,
                             ca.epilogue.hi, 0u};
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
          nhwc_buf[out_tid] = NhwcSlot{y_nhwc, c_out};
          if (needs_nchw[out_tid]) {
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
          }
        } else {
        const std::uint32_t has_res = (ca.epilogue.residual && r_tid != lower::kNoTensor) ? 1u : 0u;
        const std::uint32_t has_gate =
            ca.epilogue.gate ? (r_tid != lower::kNoTensor ? 2u : 1u) : 0u;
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
                            has_res,
                            has_gate,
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
        const auto& a_t = graph->tensors[a_tid];
        const auto& b_t = graph->tensors[b_tid];
        const std::uint32_t op = node.op == lower::OpKind::Add
                                     ? 0u
                                     : (node.op == lower::OpKind::Sub
                                            ? 1u
                                            : (node.op == lower::OpKind::Mul ? 2u : 3u));
        const bool same_shape = (a_t.dims == b_t.dims && a_t.dims == out_t.dims);
        auto ait = nhwc_buf.find(a_tid);
        auto bit = nhwc_buf.find(b_tid);
        const bool both_nhwc = same_shape && a_t.dims.size() == 4 && ait != nhwc_buf.end() &&
                               bit != nhwc_buf.end() && ait->second.buf != nullptr &&
                               bit->second.buf != nullptr && ait->second.c_pad == bit->second.c_pad &&
                               (op != 3u || ait->second.c_pad == static_cast<std::uint32_t>(out_t.dims[1]));
        if (both_nhwc) {
          const auto n = static_cast<std::uint32_t>(out_t.dims[0]);
          const auto c_real = static_cast<std::uint32_t>(out_t.dims[1]);
          const auto h = static_cast<std::uint32_t>(out_t.dims[2]);
          const auto w = static_cast<std::uint32_t>(out_t.dims[3]);
          const std::uint32_t c_pad = ait->second.c_pad;
          const std::uint32_t count = n * h * w * c_pad;
          void* y_nhwc = retain_buf(nullptr, static_cast<std::size_t>(count) * 2);
          BinaryVec4Params bp4{count, op};
          push_dispatch(
              DispatchNode{.kernel = "binary_vec4_f16",
                           .buffers = {ait->second.buf, bit->second.buf, y_nhwc},
                           .offsets = {0, 0, 0},
                           .params = pack_bytes(bp4),
                           .grid_x = div_up(count, 4u),
                           .grid_y = 1,
                           .grid_z = 1,
                           .tg_x = 256,
                           .tg_y = 1,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {});
          nhwc_buf[out_tid] = NhwcSlot{y_nhwc, c_pad};
          if (needs_nchw[out_tid]) {
            LayoutParams ly{n, c_real, c_pad, h, w, 0};
            push_dispatch(
                DispatchNode{.kernel = "layout_convert_f16",
                             .buffers = {y_nhwc, get_buf(out_tid)},
                             .offsets = {0, 0},
                             .params = pack_bytes(ly),
                             .grid_x = w,
                             .grid_y = h,
                             .grid_z = n * c_real,
                             .tg_x = 16,
                             .tg_y = 16,
                             .tg_z = 1,
                             .use_threads_dispatch = true},
                {lower::kNoTensor, out_tid});
          }
        } else if (same_shape) {
          std::uint32_t count = 1;
          for (auto d : out_t.dims) count *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
          BinaryVec4Params bp4{count, op};
          push_dispatch(
              DispatchNode{.kernel = "binary_vec4_f16",
                           .buffers = {get_buf(a_tid), get_buf(b_tid), get_buf(out_tid)},
                           .offsets = {0, 0, 0},
                           .params = pack_bytes(bp4),
                           .grid_x = div_up(count, 4u),
                           .grid_y = 1,
                           .grid_z = 1,
                           .tg_x = 256,
                           .tg_y = 1,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {a_tid, b_tid, out_tid});
        } else {
          BinaryParams bp{};
          if (!fill_binary_params(out_t.dims, a_t.dims, b_t.dims, op, bp)) {
            return refuse(RefusalCode::ShapeInvalid, "metal load: binary op supports rank <= 6");
          }
          push_dispatch(
              DispatchNode{.kernel = "binary_f16",
                           .buffers = {get_buf(a_tid), get_buf(b_tid), get_buf(out_tid)},
                           .offsets = {0, 0, 0},
                           .params = pack_bytes(bp),
                           .grid_x = bp.count,
                           .grid_y = 1,
                           .grid_z = 1,
                           .tg_x = 256,
                           .tg_y = 1,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {a_tid, b_tid, out_tid});
        }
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
        auto ait = nhwc_buf.find(a_tid);
        if (out_t.dims.size() == 4 && ait != nhwc_buf.end() && ait->second.buf != nullptr) {
          const auto n = static_cast<std::uint32_t>(out_t.dims[0]);
          const auto c_real = static_cast<std::uint32_t>(out_t.dims[1]);
          const auto h = static_cast<std::uint32_t>(out_t.dims[2]);
          const auto w = static_cast<std::uint32_t>(out_t.dims[3]);
          const std::uint32_t c_pad = ait->second.c_pad;
          const std::uint32_t nhwc_count = n * h * w * c_pad;
          void* y_nhwc = retain_buf(nullptr, static_cast<std::size_t>(nhwc_count) * 2);
          ElementwiseParams ep{nhwc_count, op, alpha};
          push_dispatch(
              DispatchNode{.kernel = "elementwise_vec4_f16",
                           .buffers = {ait->second.buf, dummy, y_nhwc},
                           .offsets = {0, 0, 0},
                           .params = pack_bytes(ep),
                           .grid_x = div_up(nhwc_count, 4u),
                           .grid_y = 1,
                           .grid_z = 1,
                           .tg_x = 256,
                           .tg_y = 1,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {});
          nhwc_buf[out_tid] = NhwcSlot{y_nhwc, c_pad};
          if (needs_nchw[out_tid]) {
            LayoutParams ly{n, c_real, c_pad, h, w, 0};
            push_dispatch(
                DispatchNode{.kernel = "layout_convert_f16",
                             .buffers = {y_nhwc, get_buf(out_tid)},
                             .offsets = {0, 0},
                             .params = pack_bytes(ly),
                             .grid_x = w,
                             .grid_y = h,
                             .grid_z = n * c_real,
                             .tg_x = 16,
                             .tg_y = 16,
                             .tg_z = 1,
                             .use_threads_dispatch = true},
                {lower::kNoTensor, out_tid});
          }
        } else {
          ElementwiseParams ep{count, op, alpha};
          push_dispatch(
              DispatchNode{.kernel = "elementwise_vec4_f16",
                           .buffers = {get_buf(a_tid), dummy, get_buf(out_tid)},
                           .offsets = {0, 0, 0},
                           .params = pack_bytes(ep),
                           .grid_x = div_up(count, 4u),
                           .grid_y = 1,
                           .grid_z = 1,
                           .tg_x = 256,
                           .tg_y = 1,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {a_tid, lower::kNoTensor, out_tid});
        }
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
          const auto e_tid = node.inputs.size() > 1 ? node.inputs[1] : lower::kNoTensor;
          if (e_tid != lower::kNoTensor && !graph->tensors[e_tid].value.f.empty()) {
            uop = 7u;
            lo = graph->tensors[e_tid].value.f[0];
          } else if (e_tid != lower::kNoTensor) {
            BinaryParams bp{};
            if (!fill_binary_params(out_t.dims, graph->tensors[a_tid].dims, graph->tensors[e_tid].dims, 4u,
                                    bp)) {
              return refuse(RefusalCode::ShapeInvalid, "metal load: Pow supports rank <= 6");
            }
            push_dispatch(
                DispatchNode{.kernel = "binary_f16",
                             .buffers = {get_buf(a_tid), get_buf(e_tid), get_buf(out_tid)},
                             .offsets = {0, 0, 0},
                             .params = pack_bytes(bp),
                             .grid_x = bp.count,
                             .grid_y = 1,
                             .grid_z = 1,
                             .tg_x = 256,
                             .tg_y = 1,
                             .tg_z = 1,
                             .use_threads_dispatch = true},
                {a_tid, e_tid, out_tid});
            continue;
          } else {
            return refuse(RefusalCode::InputMismatch, "metal load: Pow missing exponent input");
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
        const auto& ca = std::get<lower::AxisAttrs>(node.attrs);
        const std::size_t rank = out_t.dims.size();
        const std::int64_t norm_axis = ca.axis < 0 ? ca.axis + static_cast<std::int64_t>(rank) : ca.axis;
        if (norm_axis < 0 || norm_axis >= static_cast<std::int64_t>(rank)) {
          return refuse(RefusalCode::ShapeInvalid, "metal load: Concat axis out of range");
        }
        const std::size_t ax = static_cast<std::size_t>(norm_axis);
        std::uint32_t outer = 1, inner = 1;
        for (std::size_t d = 0; d < ax; ++d) {
          outer *= static_cast<std::uint32_t>(std::max<std::int64_t>(out_t.dims[d], 1));
        }
        for (std::size_t d = ax + 1; d < rank; ++d) {
          inner *= static_cast<std::uint32_t>(std::max<std::int64_t>(out_t.dims[d], 1));
        }
        const auto c_out = static_cast<std::uint32_t>(std::max<std::int64_t>(out_t.dims[ax], 1));
        std::uint32_t c_offset = 0;
        for (lower::TensorId in_id : node.inputs) {
          const auto c_in = static_cast<std::uint32_t>(std::max<std::int64_t>(graph->tensors[in_id].dims[ax], 1));
          CopySliceParams cp{outer, c_in, c_out, c_offset, inner};
          push_dispatch(
              DispatchNode{.kernel = "concat_copy_ch_f16",
                           .buffers = {get_buf(in_id), get_buf(out_tid)},
                           .offsets = {0, 0},
                           .params = pack_bytes(cp),
                           .grid_x = inner,
                           .grid_y = c_in,
                           .grid_z = outer,
                           .tg_x = 64,
                           .tg_y = 1,
                           .tg_z = 1,
                           .use_threads_dispatch = true},
              {in_id, out_tid});
          c_offset += c_in;
        }
      } else if (node.op == lower::OpKind::Slice) {
        const auto a_tid = node.inputs[0];
        const auto& a_t = graph->tensors[a_tid];
        if (a_t.dims.size() > 4) {
          return refuse(RefusalCode::ShapeInvalid, "metal load: Slice supports rank <= 4");
        }
        const std::size_t rank = a_t.dims.size();
        SliceParams sp{};
        for (std::size_t d = 0; d < 4; ++d) {
          sp.in_dims[d] = d < rank ? static_cast<std::uint32_t>(std::max<std::int64_t>(a_t.dims[d], 1)) : 1u;
          sp.out_dims[d] = d < rank ? static_cast<std::uint32_t>(std::max<std::int64_t>(out_t.dims[d], 1)) : 1u;
          sp.starts[d] = 0;
          sp.steps[d] = 1;
        }
        const auto& starts = node.inputs.size() > 1 && node.inputs[1] != lower::kNoTensor
                                 ? graph->tensors[node.inputs[1]].value.i
                                 : std::vector<std::int64_t>{};
        const auto& axes = node.inputs.size() > 3 && node.inputs[3] != lower::kNoTensor
                               ? graph->tensors[node.inputs[3]].value.i
                               : std::vector<std::int64_t>{};
        const auto& steps = node.inputs.size() > 4 && node.inputs[4] != lower::kNoTensor
                                ? graph->tensors[node.inputs[4]].value.i
                                : std::vector<std::int64_t>{};
        for (std::size_t i = 0; i < starts.size(); ++i) {
          std::int64_t ax = i < axes.size() ? axes[i] : static_cast<std::int64_t>(i);
          if (ax < 0) ax += static_cast<std::int64_t>(rank);
          if (ax < 0 || ax >= static_cast<std::int64_t>(rank)) continue;
          const std::size_t uax = static_cast<std::size_t>(ax);
          const std::int64_t dim = static_cast<std::int64_t>(sp.in_dims[uax]);
          const std::int64_t step = i < steps.size() ? steps[i] : 1;
          std::int64_t st = starts[i];
          if (st < 0) st += dim;
          st = std::clamp<std::int64_t>(st, 0, step < 0 ? dim - 1 : dim);
          sp.starts[uax] = static_cast<std::int32_t>(st);
          sp.steps[uax] = static_cast<std::int32_t>(step);
        }
        const std::uint32_t count =
            sp.out_dims[0] * sp.out_dims[1] * sp.out_dims[2] * sp.out_dims[3];
        push_dispatch(
            DispatchNode{.kernel = "slice_f16",
                         .buffers = {get_buf(a_tid), get_buf(out_tid)},
                         .offsets = {0, 0},
                         .params = pack_bytes(sp),
                         .grid_x = count,
                         .grid_y = 1,
                         .grid_z = 1,
                         .tg_x = 256,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, out_tid});
      } else if (node.op == lower::OpKind::Transpose) {
        const auto& ta = std::get<lower::TransposeAttrs>(node.attrs);
        const auto a_tid = node.inputs[0];
        const auto& a_t = graph->tensors[a_tid];
        const std::size_t rank = a_t.dims.size();
        if (rank == 0 || rank > 6) {
          return refuse(RefusalCode::ShapeInvalid, "metal load: Transpose supports 1 <= rank <= 6");
        }
        TransposeParams tp{};
        tp.rank = static_cast<std::uint32_t>(rank);
        std::uint32_t stride = 1;
        for (std::size_t i = rank; i-- > 0;) {
          tp.in_strides[i] = stride;
          stride *= static_cast<std::uint32_t>(std::max<std::int64_t>(a_t.dims[i], 1));
        }
        std::uint32_t count = 1;
        for (std::size_t d = 0; d < rank; ++d) {
          tp.out_dims[d] = static_cast<std::uint32_t>(std::max<std::int64_t>(out_t.dims[d], 1));
          count *= tp.out_dims[d];
          tp.perm[d] = d < ta.perm.size() ? static_cast<std::uint32_t>(ta.perm[d])
                                          : static_cast<std::uint32_t>(rank - 1 - d);
        }
        tp.count = count;
        push_dispatch(
            DispatchNode{.kernel = "transpose_f16",
                         .buffers = {get_buf(a_tid), get_buf(out_tid)},
                         .offsets = {0, 0},
                         .params = pack_bytes(tp),
                         .grid_x = count,
                         .grid_y = 1,
                         .grid_z = 1,
                         .tg_x = 256,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, out_tid});
      } else if (node.op == lower::OpKind::AveragePool) {
        const auto& pa = std::get<lower::PoolAttrs>(node.attrs);
        const auto a_tid = node.inputs[0];
        const auto& a_t = graph->tensors[a_tid];
        AvgPoolParams ap{
            static_cast<std::uint32_t>(a_t.dims[0]),
            static_cast<std::uint32_t>(a_t.dims[1]),
            static_cast<std::uint32_t>(a_t.dims[2]),
            static_cast<std::uint32_t>(a_t.dims[3]),
            static_cast<std::uint32_t>(out_t.dims[2]),
            static_cast<std::uint32_t>(out_t.dims[3]),
            static_cast<std::uint32_t>(pa.kernel[0]),
            static_cast<std::uint32_t>(pa.kernel[1]),
            static_cast<std::uint32_t>(pa.strides[0]),
            static_cast<std::uint32_t>(pa.strides[1]),
            static_cast<std::uint32_t>(pa.pads[0]),
            static_cast<std::uint32_t>(pa.pads[1]),
            pa.count_include_pad ? 1u : 0u,
        };
        push_dispatch(
            DispatchNode{.kernel = "avg_pool2d_f16",
                         .buffers = {get_buf(a_tid), get_buf(out_tid)},
                         .offsets = {0, 0},
                         .params = pack_bytes(ap),
                         .grid_x = ap.w_out,
                         .grid_y = ap.h_out,
                         .grid_z = ap.n * ap.c,
                         .tg_x = 16,
                         .tg_y = 16,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, out_tid});
      } else if (node.op == lower::OpKind::ReduceMean || node.op == lower::OpKind::ReduceSum ||
                 node.op == lower::OpKind::ReduceL2) {
        const auto a_tid = node.inputs[0];
        const auto& a_t = graph->tensors[a_tid];
        const std::size_t rank = a_t.dims.size();
        const std::uint32_t mode = node.op == lower::OpKind::ReduceMean
                                       ? 0u
                                       : (node.op == lower::OpKind::ReduceSum ? 1u : 2u);
        std::vector<std::size_t> red_axes;
        if (node.inputs.size() > 1 && node.inputs[1] != lower::kNoTensor &&
            !graph->tensors[node.inputs[1]].value.i.empty()) {
          for (std::int64_t ax : graph->tensors[node.inputs[1]].value.i) {
            if (ax < 0) ax += static_cast<std::int64_t>(rank);
            if (ax >= 0 && ax < static_cast<std::int64_t>(rank)) {
              red_axes.push_back(static_cast<std::size_t>(ax));
            }
          }
        } else {
          const auto& ra = std::get<lower::ReduceAttrs>(node.attrs);
          if (!ra.noop_with_empty_axes) {
            for (std::size_t d = 0; d < rank; ++d) red_axes.push_back(d);
          }
        }
        std::sort(red_axes.begin(), red_axes.end());
        red_axes.erase(std::unique(red_axes.begin(), red_axes.end()), red_axes.end());
        if (red_axes.empty()) {
          std::uint32_t count = 1;
          for (auto d : out_t.dims) count *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
          ElementwiseParams ep{count, 8u, 0.0F};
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
        } else {
          std::vector<std::int64_t> cur_dims = a_t.dims;
          void* cur_buf = get_buf(a_tid);
          lower::TensorId cur_tid = a_tid;
          for (std::size_t idx = 0; idx < red_axes.size(); ++idx) {
            const std::size_t ax = red_axes[idx];
            const bool last = (idx + 1 == red_axes.size());
            std::uint32_t outer = 1, inner = 1;
            for (std::size_t d = 0; d < ax; ++d) {
              outer *= static_cast<std::uint32_t>(std::max<std::int64_t>(cur_dims[d], 1));
            }
            for (std::size_t d = ax + 1; d < cur_dims.size(); ++d) {
              inner *= static_cast<std::uint32_t>(std::max<std::int64_t>(cur_dims[d], 1));
            }
            const auto rdim = static_cast<std::uint32_t>(std::max<std::int64_t>(cur_dims[ax], 1));
            // For ReduceL2 across multiple axes: sum_sq first, sum middle, sqrt_sum last.
            const std::uint32_t step_mode =
                mode == 2u ? (red_axes.size() == 1 ? 2u : (idx == 0 ? 3u : (last ? 4u : 1u))) : mode;
            const std::uint32_t out_count = outer * inner;
            void* dst_buf = last ? get_buf(out_tid)
                                 : retain_buf(nullptr, static_cast<std::size_t>(out_count) * 2);
            const std::vector<lower::TensorId> patch_tids =
                last ? std::vector<lower::TensorId>{cur_tid, out_tid}
                     : std::vector<lower::TensorId>{cur_tid, lower::kNoTensor};
            ReduceParams rp{outer, rdim, inner, step_mode};
            push_dispatch(
                DispatchNode{.kernel = "reduce_f16",
                             .buffers = {cur_buf, dst_buf},
                             .offsets = {0, 0},
                             .params = pack_bytes(rp),
                             .grid_x = out_count,
                             .grid_y = 1,
                             .grid_z = 1,
                             .tg_x = 256,
                             .tg_y = 1,
                             .tg_z = 1,
                             .use_threads_dispatch = true},
                patch_tids);
            cur_dims[ax] = 1;
            cur_buf = dst_buf;
            cur_tid = lower::kNoTensor;
          }
        }
      } else if (node.op == lower::OpKind::Tile || node.op == lower::OpKind::Expand) {
        const auto a_tid = node.inputs[0];
        const auto& a_t = graph->tensors[a_tid];
        const std::size_t out_rank = out_t.dims.size();
        const std::size_t in_rank = a_t.dims.size();
        if (out_rank == 0 || out_rank > 6 || in_rank > out_rank) {
          return refuse(RefusalCode::ShapeInvalid, "metal load: Tile/Expand supports rank <= 6");
        }
        TileExpandParams tp{};
        tp.rank = static_cast<std::uint32_t>(out_rank);
        std::vector<std::uint32_t> raw_strides(in_rank, 1u);
        std::uint32_t stride = 1;
        for (std::size_t i = in_rank; i-- > 0;) {
          raw_strides[i] = stride;
          stride *= static_cast<std::uint32_t>(std::max<std::int64_t>(a_t.dims[i], 1));
        }
        const std::size_t pad = out_rank - in_rank;
        std::uint32_t count = 1;
        for (std::size_t d = 0; d < out_rank; ++d) {
          tp.out_dims[d] = static_cast<std::uint32_t>(std::max<std::int64_t>(out_t.dims[d], 1));
          count *= tp.out_dims[d];
          if (d < pad) {
            tp.in_dims[d] = 1u;
            tp.in_strides[d] = 0u;
          } else {
            tp.in_dims[d] = static_cast<std::uint32_t>(std::max<std::int64_t>(a_t.dims[d - pad], 1));
            tp.in_strides[d] = raw_strides[d - pad];
          }
        }
        tp.count = count;
        push_dispatch(
            DispatchNode{.kernel = "tile_expand_f16",
                         .buffers = {get_buf(a_tid), get_buf(out_tid)},
                         .offsets = {0, 0},
                         .params = pack_bytes(tp),
                         .grid_x = count,
                         .grid_y = 1,
                         .grid_z = 1,
                         .tg_x = 256,
                         .tg_y = 1,
                         .tg_z = 1,
                         .use_threads_dispatch = true},
            {a_tid, out_tid});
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
        if (node.inputs.size() > 1 && node.inputs[1] != lower::kNoTensor &&
            graph->tensors[node.inputs[1]].value.i.size() >= 8) {
          pt = static_cast<std::int32_t>(graph->tensors[node.inputs[1]].value.i[2]);
          pl = static_cast<std::int32_t>(graph->tensors[node.inputs[1]].value.i[3]);
        }
        float pad_val = 0.0F;
        if (node.inputs.size() > 2 && node.inputs[2] != lower::kNoTensor &&
            !graph->tensors[node.inputs[2]].value.f.empty()) {
          pad_val = graph->tensors[node.inputs[2]].value.f[0];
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
            pad_val,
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
          const lower::TensorId in_tid = node.inputs[0];
          const lower::TensorId root_in = resolve_alias(in_tid);
          if (is_graph_output(out_tid)) {
            std::uint32_t count = 1;
            for (auto d : out_t.dims) count *= static_cast<std::uint32_t>(std::max<std::int64_t>(d, 1));
            ElementwiseParams ep{count, 8u, 0.0F};
            push_dispatch(
                DispatchNode{.kernel = "elementwise_f16",
                             .buffers = {get_buf(root_in), dummy, get_buf(out_tid)},
                             .offsets = {0, 0, 0},
                             .params = pack_bytes(ep),
                             .grid_x = count,
                             .grid_y = 1,
                             .grid_z = 1,
                             .tg_x = 256,
                             .tg_y = 1,
                             .tg_z = 1,
                             .use_threads_dispatch = true},
                {root_in, lower::kNoTensor, out_tid});
          } else {
            buf_map[out_tid] = buf_map[root_in];
            io_alias[out_tid] = root_in;
            if ((node.op == lower::OpKind::Identity || node.op == lower::OpKind::Cast) &&
                nhwc_buf.contains(in_tid)) {
              nhwc_buf[out_tid] = nhwc_buf[in_tid];
            }
          }
        }
      } else {
        return refuse(RefusalCode::FormatUnsupported,
                      std::format("metal load: unsupported op {}", static_cast<int>(node.op)));
      }
    }

    // Pre-resolve and cache MTLComputePipelineState for every dispatch to avoid per-frame map lookups.
    for (auto& d : engine->dispatches) {
      auto pso_res = ctx_->pipeline_for(d.kernel);
      if (!pso_res) return std::unexpected(pso_res.error());
      d.pso = pso_res.value();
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
    if (auto* drba = dynamic_cast<MetalDrbaFusedEngine*>(&base_engine); drba != nullptr) {
      return enqueue_drba_fused(*drba, inputs, outputs);
    }
    if (auto* rife = dynamic_cast<MetalRifeFusedEngine*>(&base_engine); rife != nullptr) {
      return enqueue_rife_fused(*rife, inputs, outputs);
    }
    auto* engine = dynamic_cast<MetalEngine*>(&base_engine);
    if (engine == nullptr) return refuse(RefusalCode::DeviceMismatch, "metal enqueue: foreign engine");
    if (inputs.size() < engine->inputs.size() || outputs.size() < engine->outputs.size()) {
      return refuse(RefusalCode::InputMismatch, "metal enqueue: IO tensor count mismatch");
    }

    // Validate IO types and patch tensor handles for this call.
    for (std::size_t i = 0; i < engine->inputs.size(); ++i) {
      if (inputs[i].type != TensorType::F16) {
        return refuse(RefusalCode::FormatUnsupported, "metal enqueue: expected F16 input tensor");
      }
    }
    for (std::size_t i = 0; i < engine->outputs.size(); ++i) {
      if (outputs[i].type != TensorType::F16) {
        return refuse(RefusalCode::FormatUnsupported, "metal enqueue: expected F16 output tensor");
      }
    }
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
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)d.pso;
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
    ops_.release_held();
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
