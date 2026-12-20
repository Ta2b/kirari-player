// Sections: Layers; End of the wrapper; The network.
//
// Native ArtCNN (nets/artcnn/net.h). The convolutions are those of the shared engine (kernels/conv/plan.h),
// in a single shape per layer, without tuning at load time: slice and tile of 16 or 32 channels, two rows per
// warp, f32 sums. The work zone holds three activation buffers per pixel: the output of the first layer, kept
// for the sixth's residual, and two buffers that alternate; the last layer (the four phases, at stride 8)
// writes into the second, which the end reads.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bench.h"
#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/nets/artcnn/net.h"

// --- Layers ---

namespace kirari::gpu::cuda {
namespace {

namespace cn = conv_native;

constexpr int kRows = 2;     // tile of 8 × 32 pixels
constexpr int kPhaseLd = 8;  // the last layer: 4 channels at stride 8 (store writes eight channels at once)

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
// Slice or tile: 32 channels when they divide into it, otherwise 16 (the 64 tile does not exist in f32).
constexpr int slice_of(int c) {
  return c % 32 == 0 ? 32 : 16;
}

// The first layer reads the image's three planes at stride 1: pick_for only does this read at stride 2.
template <int CT>
void launch_image(dim3 grid, int smem, cudaStream_t stream, const cn::Params& p) {
  cn::conv_kernel<16, CT, 3, 1, kRows, cn::In::kImage, cn::Out::kNhwc, cn::Acc::kF32>
      <<<grid, cn::kThreads, static_cast<std::size_t>(smem), stream>>>(p);
}

struct Layer {
  cn::Launch launch = nullptr;
  DeviceBuffer w, bias, slope;
  dim3 grid;
  int smem = 0;
  int cin = 0, cout = 0, tiles = 1;  // channels padded to 16
  int in_ld = 0, out_ld = 0, out_ch = 0;
  bool relu = false;
};

// A layer's shape and weights; false and error filled otherwise.
bool plan(Layer& layer, const RifeNativeConv& conv, bool image, int height, int width, int out_ld,
          std::string& error, cudaError_t& failure) {
  if (image ? conv.cin != 3 : conv.cin % 16 != 0) {
    error = "native ArtCNN: " + std::to_string(conv.cin) + " input channels, multiple of 16 expected";
    return false;
  }
  layer.cin = image ? 16 : conv.cin;
  layer.cout = pad16(conv.cout);
  const int kc = image ? 16 : slice_of(layer.cin), ct = slice_of(layer.cout);
  if (image)
    layer.launch = ct == 16 ? &launch_image<16> : &launch_image<32>;
  else
    layer.launch = cn::pick_for(ConvSums::kF32, cn::Kind::kSame, kc, ct, kRows);
  if (layer.launch == nullptr) {
    error = "native ArtCNN: no kernel for " + std::to_string(layer.cin) + " → " + std::to_string(layer.cout);
    return false;
  }
  layer.tiles = layer.cout / ct;
  layer.smem = cn::smem_bytes(kc, ct, 3, 1, kRows);
  layer.grid = dim3(static_cast<unsigned>((width + cn::kTW - 1) / cn::kTW),
                    static_cast<unsigned>((height + cn::kWarps * kRows - 1) / (cn::kWarps * kRows)),
                    static_cast<unsigned>(layer.tiles));
  layer.in_ld = image ? 0 : layer.cin;
  layer.out_ld = out_ld;
  layer.out_ch = conv.cout;
  layer.relu = !conv.slope.empty();
  const cn::Dense dense = cn::dense_weights(conv, cn::Kind::kSame, layer.cin);
  const std::vector<std::uint32_t> packed = cn::packed_weights(dense, ct);
  std::vector<float> slope(static_cast<std::size_t>(layer.cout), 0.F);
  for (std::size_t i = 0; i < conv.slope.size(); ++i) slope[i] = conv.slope[i];
  cudaError_t e = layer.w.upload(packed.data(), packed.size() * sizeof(std::uint32_t), nullptr);
  if (e == cudaSuccess) e = layer.bias.upload(dense.bias.data(), dense.bias.size() * sizeof(float), nullptr);
  if (e == cudaSuccess && layer.relu)
    e = layer.slope.upload(slope.data(), slope.size() * sizeof(float), nullptr);
  if (e != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = std::string("native ArtCNN: weight upload: ") + cudaGetErrorString(e);
    failure = e;
    return false;
  }
  return true;
}

cn::Params params(const Layer& layer, const __half* in, __half* out, const __half* skip, int height,
                  int width) {
  cn::Params p;
  p.in = in;
  p.in_ld = layer.in_ld;
  p.in_plane = static_cast<long>(height) * width;
  p.ih = p.oh = height;
  p.iw = p.ow = width;
  p.out = out;
  p.out_ld = layer.out_ld;
  p.out_ch = layer.out_ch;
  p.w = layer.w.as<const uint4>();
  p.bias = layer.bias.as<const float>();
  p.slope = layer.relu ? layer.slope.as<const float>() : nullptr;
  p.skip = skip;
  p.skip_ld = layer.in_ld;
  p.cin = layer.cin;
  p.tiles = layer.tiles;
  return p;
}

}  // namespace
}  // namespace kirari::gpu::cuda

// --- End of the wrapper ---

namespace kirari::gpu::cuda {
namespace {

struct Tail {
  const __half* rgb = nullptr;     // three H × W planes
  const __half* phases = nullptr;  // H × W pixels of kPhaseLd channels, the first four useful
  __half* out = nullptr;           // three 2H × 2W planes
  int h = 0, w = 0;
  float luma[3] = {};
  float low = 0.F, high = 1.F;
};

__device__ __forceinline__ float bounded(float v, float lo, float hi) {
  return fminf(fmaxf(v, lo), hi);
}

// One thread per input pixel, its four output pixels in each plane. The colour R'G'B' − Y' of the 3 × 3
// neighbours (clamped at the border: the clamped coordinate of the half-pixel Resize) in f32, enlarged
// bilinearly: output (2y + i, 2x + j) takes 3/4 of (y, x) and 1/4 of the neighbour on the side of i and j,
// per axis. Enlarged Y': phase 2i + j (DepthToSpace DCR), clamped by the network's Clip; then the sum clamped
// to [0, 1].
__global__ void tail_kernel(Tail p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.w || y >= p.h) return;
  const long plane = static_cast<long>(p.h) * p.w;
  float chroma[3][3][3];
#pragma unroll
  for (int dy = 0; dy < 3; ++dy)
#pragma unroll
    for (int dx = 0; dx < 3; ++dx) {
      const int sy = min(max(y + dy - 1, 0), p.h - 1), sx = min(max(x + dx - 1, 0), p.w - 1);
      const long at = static_cast<long>(sy) * p.w + sx;
      const float r = __half2float(p.rgb[at]), g = __half2float(p.rgb[at + plane]),
                  b = __half2float(p.rgb[at + 2 * plane]);
      const float luma = p.luma[0] * r + p.luma[1] * g + p.luma[2] * b;
      chroma[0][dy][dx] = r - luma;
      chroma[1][dy][dx] = g - luma;
      chroma[2][dy][dx] = b - luma;
    }
  const __half* phase = p.phases + (static_cast<long>(y) * p.w + x) * kPhaseLd;
  const long w2 = 2L * p.w, plane2 = 4 * plane;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int fy = 2 * i;  // the neighbour above for i = 0, below for i = 1
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float v[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int fx = 2 * j;
        const float up = 0.75F * (0.75F * chroma[c][1][1] + 0.25F * chroma[c][1][fx]) +
                         0.25F * (0.75F * chroma[c][fy][1] + 0.25F * chroma[c][fy][fx]);
        const float y_up = bounded(__half2float(phase[2 * i + j]), p.low, p.high);
        v[j] = bounded(up + y_up, 0.F, 1.F);
      }
      *reinterpret_cast<__half2*>(p.out + c * plane2 + (2L * y + i) * w2 + 2L * x) =
          __floats2half2_rn(v[0], v[1]);
    }
  }
}

}  // namespace
}  // namespace kirari::gpu::cuda

// --- The network ---

namespace kirari::gpu::cuda {
namespace {

class Net final : public ArtcnnNet {
 public:
  Net(int height, int width, int channels, const ArtcnnLayers& layers)
      : height_(height),
        width_(width),
        act_bytes_(cn::align256(static_cast<std::int64_t>(height) * width * channels * 2)) {
    tail_.h = height;
    tail_.w = width;
    for (int c = 0; c < 3; ++c) tail_.luma[c] = layers.luma[static_cast<std::size_t>(c)];
    tail_.low = layers.low;
    tail_.high = layers.high;
  }
  std::array<Layer, ArtcnnLayers::kCount> steps;

  std::int64_t workspace_bytes() const override { return 3 * act_bytes_; }

  cudaError_t launch(cudaStream_t stream, const void* input, void* output, void* workspace) const override {
    auto* base = static_cast<unsigned char*>(workspace);
    auto* first = reinterpret_cast<__half*>(base);
    auto* a = reinterpret_cast<__half*>(base + act_bytes_);
    auto* b = reinterpret_cast<__half*>(base + 2 * act_bytes_);
    const auto* rgb = static_cast<const __half*>(input);
    // first → a → b → a → b → a (+ first) → b: each layer reads the buffer the previous one wrote.
    const auto run = [&](std::size_t i, const __half* from, __half* to, const __half* skip) {
      const Layer& l = steps[i];
      l.launch(l.grid, l.smem, stream, params(l, from, to, skip, height_, width_));
    };
    run(0, rgb, first, nullptr);
    run(1, first, a, nullptr);
    run(2, a, b, nullptr);
    run(3, b, a, nullptr);
    run(4, a, b, nullptr);
    run(5, b, a, first);
    run(6, a, b, nullptr);
    Tail tail = tail_;
    tail.rgb = rgb;
    tail.phases = b;
    tail.out = static_cast<__half*>(output);
    const dim3 block(32, 8);
    const dim3 grid(static_cast<unsigned>((width_ + 31) / 32), static_cast<unsigned>((height_ + 7) / 8));
    tail_kernel<<<grid, block, 0, stream>>>(tail);
    return cudaGetLastError();
  }

 private:
  int height_, width_;
  std::int64_t act_bytes_;
  Tail tail_;
};

}  // namespace

std::unique_ptr<ArtcnnNet> ArtcnnNet::create(const ArtcnnLayers& layers, int height, int width,
                                             std::string& error, cudaError_t& failure) {
  failure = cudaSuccess;
  const int channels = pad16(layers.conv[0].cout);
  if (height <= 0 || width <= 0) {
    error = "native ArtCNN: empty size";
    return nullptr;
  }
  auto net = std::make_unique<Net>(height, width, channels, layers);
  for (int i = 0; i < ArtcnnLayers::kCount; ++i) {
    const auto at = static_cast<std::size_t>(i);
    const bool last = i + 1 == ArtcnnLayers::kCount;
    if (!last && pad16(layers.conv[at].cout) != channels) {
      error = "native ArtCNN: channels differ from one layer to the next";
      return nullptr;
    }
    if (last && layers.conv[at].cout != 4) {
      error = "native ArtCNN: the last layer returns four phases";
      return nullptr;
    }
    if (!plan(net->steps[at], layers.conv[at], i == 0, height, width, last ? kPhaseLd : channels, error,
              failure))
      return nullptr;
  }
  // The uploads are on the default stream; the network then runs on a non-blocking stream.
  if (const cudaError_t e = cudaStreamSynchronize(nullptr); e != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = std::string("native ArtCNN: weight upload: ") + cudaGetErrorString(e);
    failure = e;
    return nullptr;
  }
  return net;
}

}  // namespace kirari::gpu::cuda
