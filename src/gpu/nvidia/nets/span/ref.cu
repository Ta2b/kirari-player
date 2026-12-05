// Le SPAN entier en FP16 : voir nets/span/ref.h. Dégroupage, conv_1, les blocs (c1, Relu, c2, Relu, c3, puis
// (c3 + x)·tanh(conv 1×1 d'attention de c3)), concaténation, conv_cat, to_pixel et DepthToSpace(4, CRD),
// chaque étape un noyau simple. Les lancements restent hors des lambdas : sous MSVC, nvcc 13.5 tombe sur une
// erreur interne (« unexpected expression with aggregate type ») devant un <<<…>>> écrit dans une lambda.
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <string>
#include <utility>

#include "gpu/nvidia/nets/span/ref.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kBlocks = SpanFp8Weights::kBlocks;
constexpr int kChannels = 64;
constexpr int kPadded = 16;  // conv_1 lit 12 canaux dégroupés et 4 nuls
constexpr int kConcat = 4 * kChannels;
constexpr int kPixel = 48;
constexpr unsigned kThreads = 256;

// Mémoire d'appareil possédée.
class Device {
 public:
  Device() = default;
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { reset(); }
  void reset() {
    if (ptr_ != nullptr) cudaFree(ptr_);
    ptr_ = nullptr;
  }
  cudaError_t reserve(std::size_t bytes) {
    reset();
    const cudaError_t error = cudaMalloc(&ptr_, bytes);
    if (error != cudaSuccess) ptr_ = nullptr;
    return error;
  }
  cudaError_t upload(const void* host, std::size_t bytes) {
    const cudaError_t error = reserve(bytes);
    return error != cudaSuccess ? error : cudaMemcpy(ptr_, host, bytes, cudaMemcpyHostToDevice);
  }
  template <class T>
  const T* as() const {
    return static_cast<const T*>(ptr_);
  }
  void* get() const { return ptr_; }

 private:
  void* ptr_ = nullptr;
};

// Dégroupage : NCHW FP16 3×H×W -> NHWC 16 canaux à demi-résolution (canal = c·4 + a·2 + b ; 12 à 15 nuls).
__global__ void unshuffle_kernel(const __half* in, __half* out, int height, int width) {
  const int w = width / 2;
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= (height / 2) * w) return;
  const int y = idx / w, x = idx % w;
  __half* o = out + static_cast<std::size_t>(idx) * kPadded;
  for (int c = 0; c < 3; ++c)
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        o[c * 4 + a * 2 + b] = in[(static_cast<std::size_t>(c) * static_cast<std::size_t>(height) +
                                   static_cast<std::size_t>(2 * y + a)) *
                                      static_cast<std::size_t>(width) +
                                  static_cast<std::size_t>(2 * x + b)];
  for (int i = 12; i < kPadded; ++i) o[i] = __float2half(0.F);
}

// Convolution directe r×r, remplissage nul de pad, NHWC FP16 de cin canaux vers cout canaux au pas ld :
// une sortie par fil, somme f32 dans l'ordre (ligne, colonne, entrée), biais, Relu au besoin, arrondi FP16.
// Poids rangés [sortie][ligne][colonne][entrée], comme le paquet.
struct ConvArgs {
  const __half* in = nullptr;
  const __half* w = nullptr;
  const float* bias = nullptr;
  __half* out = nullptr;
  int h = 0, wd = 0, r = 1, pad = 0, cin = 0, cout = 0, ld = 0;
  bool relu = false;
};

__global__ void conv_kernel(ConvArgs a) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t npix = static_cast<std::int64_t>(a.h) * a.wd;
  if (idx >= npix * a.cout) return;
  const int o = static_cast<int>(idx % a.cout);
  const std::int64_t pixel = idx / a.cout;
  const int y = static_cast<int>(pixel / a.wd), x = static_cast<int>(pixel % a.wd);
  float acc = 0.F;
  for (int dy = 0; dy < a.r; ++dy) {
    const int sy = y + dy - a.pad;
    if (sy < 0 || sy >= a.h) continue;
    for (int dx = 0; dx < a.r; ++dx) {
      const int sx = x + dx - a.pad;
      if (sx < 0 || sx >= a.wd) continue;
      const __half* src = a.in + (static_cast<std::int64_t>(sy) * a.wd + sx) * a.cin;
      const __half* tap = a.w + (static_cast<std::int64_t>(o) * a.r * a.r + dy * a.r + dx) * a.cin;
      for (int c = 0; c < a.cin; ++c) acc = fmaf(__half2float(tap[c]), __half2float(src[c]), acc);
    }
  }
  float v = acc + a.bias[o];
  if (a.relu) v = fmaxf(v, 0.F);
  a.out[pixel * a.ld + o] = __float2half(v);
}

// Les 64 canaux d'un tenseur NHWC copiés dans une tranche d'un tampon de 256 canaux.
__global__ void copy_slice_kernel(const __half* src, __half* dst, std::int64_t npix, int offset) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= npix * kChannels) return;
  const std::int64_t pixel = idx / kChannels;
  const int c = static_cast<int>(idx % kChannels);
  dst[pixel * kConcat + offset + c] = src[pixel * kChannels + c];
}

// Fin d'un bloc SPAB, en place dans t (la sortie de c3) : t <- (t + x) · tanh(W1 · t + b1).
__global__ void block_end_kernel(__half* t, const __half* x, const __half* w1, const float* b1,
                                 std::int64_t npix) {
  const std::int64_t pixel = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= npix) return;
  __half* tp = t + pixel * kChannels;
  const __half* xp = x + pixel * kChannels;
  float tv[kChannels];
  for (int i = 0; i < kChannels; ++i) tv[i] = __half2float(tp[i]);
  for (int o = 0; o < kChannels; ++o) {
    float acc = b1[o];
    for (int i = 0; i < kChannels; ++i) acc = fmaf(__half2float(w1[o * kChannels + i]), tv[i], acc);
    tp[o] = __float2half((tv[o] + __half2float(xp[o])) * tanhf(acc));
  }
}

// DepthToSpace(4, mode CRD du modèle) : NHWC 48 canaux -> NCHW 3×4h×4w ; canal d'entrée = c·16 + bh·4 + bw.
__global__ void depth_to_space_kernel(const __half* in, __half* out, int h, int w) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(h) * w * kPixel) return;
  const int ch = static_cast<int>(idx % kPixel);
  const std::int64_t pixel = idx / kPixel;
  const int y = static_cast<int>(pixel / w), x = static_cast<int>(pixel % w);
  const int c = ch / 16, bh = (ch / 4) % 4, bw = ch % 4;
  out[(static_cast<std::int64_t>(c) * 4 * h + 4 * y + bh) * 4 * w + 4 * x + bw] = in[idx];
}

unsigned grid_for(std::int64_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

void launch_unshuffle(cudaStream_t stream, const __half* in, __half* out, int height, int width) {
  const std::int64_t npix = static_cast<std::int64_t>(height / 2) * (width / 2);
  unshuffle_kernel<<<grid_for(npix), kThreads, 0, stream>>>(in, out, height, width);
}

void launch_conv(cudaStream_t stream, const ConvArgs& args) {
  const std::int64_t count = static_cast<std::int64_t>(args.h) * args.wd * args.cout;
  conv_kernel<<<grid_for(count), kThreads, 0, stream>>>(args);
}

void launch_slice(cudaStream_t stream, const __half* tensor, __half* dst, std::int64_t npix, int offset) {
  copy_slice_kernel<<<grid_for(npix * kChannels), kThreads, 0, stream>>>(tensor, dst, npix, offset);
}

void launch_block_end(cudaStream_t stream, __half* t, const __half* x, const __half* w1, const float* b1,
                      std::int64_t npix) {
  block_end_kernel<<<grid_for(npix), kThreads, 0, stream>>>(t, x, w1, b1, npix);
}

void launch_depth_to_space(cudaStream_t stream, const __half* in, __half* out, int h, int w) {
  const std::int64_t count = static_cast<std::int64_t>(h) * w * kPixel;
  depth_to_space_kernel<<<grid_for(count), kThreads, 0, stream>>>(in, out, h, w);
}

}  // namespace

struct SpanFp8Reference::Impl {
  int height = 0, width = 0;
  int h = 0, w = 0;
  std::int64_t npix = 0;
  int used = kBlocks;  // blocs du modèle (étape 3.2c)

  Device c1_w, c1_b, cat_w, cat_b, pix_w, pix_b;
  struct BlockWeights {
    Device w[3], b[3];
    Device att_w, att_b;
  };
  BlockWeights blocks[kBlocks];
  Device workspace;

  // Adresses de la zone de travail : la concaténation, puis quatre tenseurs de 64 canaux. Dégroupage, sortie
  // de conv_cat et de to_pixel recouvrent des tampons alors inactifs.
  __half* cat_in = nullptr;
  __half* ab[2] = {};
  __half* r1 = nullptr;
  __half* r2 = nullptr;

  ConvArgs conv(const __half* in, const Device& weights, const Device& bias, __half* out, int r, int cin,
                int cout, bool relu) const {
    return ConvArgs{.in = in,
                    .w = weights.as<__half>(),
                    .bias = bias.as<float>(),
                    .out = out,
                    .h = h,
                    .wd = w,
                    .r = r,
                    .pad = r / 2,
                    .cin = cin,
                    .cout = cout,
                    .ld = cout,
                    .relu = relu};
  }
};

SpanFp8Reference::SpanFp8Reference(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SpanFp8Reference::~SpanFp8Reference() = default;

std::unique_ptr<SpanFp8Reference> SpanFp8Reference::create(const SpanFp8Weights& weights, int height,
                                                           int width, SpanFp8Status& status,
                                                           std::string& error) {
  auto impl = std::make_unique<Impl>();
  impl->height = height;
  impl->width = width;
  impl->h = height / 2;
  impl->w = width / 2;
  impl->npix = static_cast<std::int64_t>(impl->h) * impl->w;
  if (weights.blocks < 2 || weights.blocks > kBlocks) {
    status = SpanFp8Status::Failed;
    error = "nombre de blocs hors de 2 à 8";
    return nullptr;
  }
  impl->used = weights.blocks;

  const auto sent = [&](cudaError_t result, const char* what) {
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    status = result == cudaErrorMemoryAllocation ? SpanFp8Status::OutOfMemory : SpanFp8Status::Failed;
    error = std::string(what) + " : " + cudaGetErrorString(result);
    return false;
  };
  const auto put_half = [&](Device& to, const SpanFp8ConvView& conv, std::size_t count) {
    return sent(to.upload(conv.weights, count * sizeof(std::uint16_t)), "poids");
  };
  const auto put_bias = [&](Device& to, const SpanFp8ConvView& conv, std::size_t count) {
    return sent(to.upload(conv.bias, count * sizeof(float)), "biais");
  };
  constexpr std::size_t kBlockWeights = std::size_t{kChannels} * 9 * kChannels;
  constexpr std::size_t kAttentionWeights = std::size_t{kChannels} * kChannels;
  if (!put_half(impl->c1_w, weights.first, std::size_t{kChannels} * 9 * kPadded) ||
      !put_bias(impl->c1_b, weights.first, kChannels) ||
      !put_half(impl->cat_w, weights.concat, std::size_t{kChannels} * kConcat) ||
      !put_bias(impl->cat_b, weights.concat, kChannels) ||
      !put_half(impl->pix_w, weights.pixel, std::size_t{kPixel} * 9 * kChannels) ||
      !put_bias(impl->pix_b, weights.pixel, kPixel))
    return nullptr;
  for (std::size_t b = 0; b < static_cast<std::size_t>(impl->used); ++b) {
    Impl::BlockWeights& bw = impl->blocks[b];
    for (std::size_t i = 0; i < 3; ++i)
      if (!put_half(bw.w[i], weights.conv[b][i], kBlockWeights) ||
          !put_bias(bw.b[i], weights.conv[b][i], kChannels))
        return nullptr;
    if (!put_half(bw.att_w, weights.attention[b], kAttentionWeights) ||
        !put_bias(bw.att_b, weights.attention[b], kChannels))
      return nullptr;
  }
  const std::int64_t plane = impl->npix * kChannels;
  const std::int64_t halves = impl->npix * kConcat + 4 * plane;
  if (!sent(impl->workspace.reserve(static_cast<std::size_t>(halves) * sizeof(__half)), "zone de travail"))
    return nullptr;
  auto* base = static_cast<__half*>(impl->workspace.get());
  impl->cat_in = base;
  impl->ab[0] = base + impl->npix * kConcat;
  impl->ab[1] = impl->ab[0] + plane;
  impl->r1 = impl->ab[1] + plane;
  impl->r2 = impl->r1 + plane;
  status = SpanFp8Status::Ok;
  return std::unique_ptr<SpanFp8Reference>(new SpanFp8Reference(std::move(impl)));
}

bool SpanFp8Reference::run(cudaStream_t stream, const void* input, void* output, std::string& error) {
  Impl& n = *impl_;
  // Une erreur non collante laissée par un appel d'avant ne doit pas passer pour un échec de ces lancements.
  static_cast<void>(cudaGetLastError());
  __half* unshuffled = n.r1;
  launch_unshuffle(stream, static_cast<const __half*>(input), unshuffled, n.height, n.width);
  launch_conv(stream, n.conv(unshuffled, n.c1_w, n.c1_b, n.ab[0], 3, kPadded, kChannels, false));
  launch_slice(stream, n.ab[0], n.cat_in, n.npix, 0);
  for (int b = 0; b < n.used; ++b) {
    const Impl::BlockWeights& bw = n.blocks[b];
    __half* t = n.ab[(b + 1) % 2];
    const __half* x = n.ab[b % 2];
    launch_conv(stream, n.conv(x, bw.w[0], bw.b[0], n.r1, 3, kChannels, kChannels, true));
    if (b == n.used - 1) launch_slice(stream, n.r1, n.cat_in, n.npix, 3 * kChannels);
    launch_conv(stream, n.conv(n.r1, bw.w[1], bw.b[1], n.r2, 3, kChannels, kChannels, true));
    launch_conv(stream, n.conv(n.r2, bw.w[2], bw.b[2], t, 3, kChannels, kChannels, false));
    launch_block_end(stream, t, x, bw.att_w.as<__half>(), bw.att_b.as<float>(), n.npix);
    if (b == 0) launch_slice(stream, t, n.cat_in, n.npix, 2 * kChannels);
    if (b == n.used - 1) launch_slice(stream, t, n.cat_in, n.npix, kChannels);
  }
  __half* cat_out = n.r1;
  __half* pix_out = n.ab[0];
  launch_conv(stream, n.conv(n.cat_in, n.cat_w, n.cat_b, cat_out, 1, kConcat, kChannels, false));
  launch_conv(stream, n.conv(cat_out, n.pix_w, n.pix_b, pix_out, 3, kChannels, kPixel, false));
  launch_depth_to_space(stream, pix_out, static_cast<__half*>(output), n.h, n.w);
  cudaError_t result = cudaGetLastError();
  if (result == cudaSuccess) result = cudaStreamSynchronize(stream);
  if (result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = std::string("référence FP16 : ") + cudaGetErrorString(result);
    return false;
  }
  return true;
}

}  // namespace kirari::gpu::cuda
