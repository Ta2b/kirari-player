// Sections : Couches ; Fin de l'enveloppe ; Le réseau.
//
// ArtCNN natif (nets/artcnn/net.h). Les convolutions sont celles du moteur commun (kernels/conv/plan.h), en
// une seule forme par couche, sans réglage au chargement : tranche et tuile de 16 ou 32 canaux, deux lignes
// par warp, sommes f32. La zone de travail tient trois tampons d'activations par pixel : la sortie de la
// première couche, gardée pour le résiduel de la sixième, et deux tampons qui alternent ; la dernière couche
// (les quatre phases, au pas 8) écrit dans le second, que lit la fin.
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

// --- Couches ---

namespace kirari::gpu::cuda {
namespace {

namespace cn = conv_native;

constexpr int kRows = 2;     // tuile de 8 × 32 pixels
constexpr int kPhaseLd = 8;  // la dernière couche : 4 canaux au pas 8 (store écrit huit canaux d'un coup)

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
// Tranche ou tuile : 32 canaux quand ils s'y divisent, sinon 16 (la tuile de 64 n'existe pas en f32).
constexpr int slice_of(int c) {
  return c % 32 == 0 ? 32 : 16;
}

// La première couche lit les trois plans de l'image en pas 1 : pick_for ne fait cette lecture qu'en pas 2.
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
  int cin = 0, cout = 0, tiles = 1;  // canaux complétés à 16
  int in_ld = 0, out_ld = 0, out_ch = 0;
  bool relu = false;
};

// La forme et les poids d'une couche ; faux et error rempli sinon.
bool plan(Layer& layer, const RifeNativeConv& conv, bool image, int height, int width, int out_ld,
          std::string& error) {
  if (image ? conv.cin != 3 : conv.cin % 16 != 0) {
    error = "ArtCNN natif : " + std::to_string(conv.cin) + " canaux d'entrée, multiple de 16 attendu";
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
    error =
        "ArtCNN natif : aucun noyau pour " + std::to_string(layer.cin) + " → " + std::to_string(layer.cout);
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
    error = std::string("ArtCNN natif : envoi des poids : ") + cudaGetErrorString(e);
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

// --- Fin de l'enveloppe ---

namespace kirari::gpu::cuda {
namespace {

struct Tail {
  const __half* rgb = nullptr;     // trois plans H × W
  const __half* phases = nullptr;  // H × W pixels de kPhaseLd canaux, les quatre premiers utiles
  __half* out = nullptr;           // trois plans 2H × 2W
  int h = 0, w = 0;
  float luma[3] = {};
  float low = 0.F, high = 1.F;
};

__device__ __forceinline__ float bounded(float v, float lo, float hi) {
  return fminf(fmaxf(v, lo), hi);
}

// Un fil par pixel d'entrée, ses quatre pixels de sortie dans chaque plan. La couleur R'G'B' − Y' des 3 × 3
// voisins (bornés au bord : la coordonnée bornée du Resize demi-pixel) en f32, agrandie en bilinéaire : la
// sortie (2y + i, 2x + j) prend 3/4 de (y, x) et 1/4 du voisin du côté de i et de j, par axe. Y' agrandie :
// la phase 2i + j (DepthToSpace DCR), bornée par le Clip du réseau ; puis la somme bornée à [0, 1].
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
    const int fy = 2 * i;  // le voisin du dessus pour i = 0, du dessous pour i = 1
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

// --- Le réseau ---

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
    // first → a → b → a → b → a (+ first) → b : chaque couche lit le tampon que la précédente a écrit.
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
                                             std::string& error) {
  const int channels = pad16(layers.conv[0].cout);
  if (height <= 0 || width <= 0) {
    error = "ArtCNN natif : taille vide";
    return nullptr;
  }
  auto net = std::make_unique<Net>(height, width, channels, layers);
  for (int i = 0; i < ArtcnnLayers::kCount; ++i) {
    const auto at = static_cast<std::size_t>(i);
    const bool last = i + 1 == ArtcnnLayers::kCount;
    if (!last && pad16(layers.conv[at].cout) != channels) {
      error = "ArtCNN natif : canaux différents d'une couche à l'autre";
      return nullptr;
    }
    if (last && layers.conv[at].cout != 4) {
      error = "ArtCNN natif : la dernière couche rend quatre phases";
      return nullptr;
    }
    if (!plan(net->steps[at], layers.conv[at], i == 0, height, width, last ? kPhaseLd : channels, error))
      return nullptr;
  }
  // Les envois sont sur le flux par défaut ; le réseau tourne ensuite sur un flux non bloquant.
  if (const cudaError_t e = cudaStreamSynchronize(nullptr); e != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = std::string("ArtCNN natif : envoi des poids : ") + cudaGetErrorString(e);
    return nullptr;
  }
  return net;
}

}  // namespace kirari::gpu::cuda
