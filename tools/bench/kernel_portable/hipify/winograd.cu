#include <algorithm>
#include <cstring>

#include "gpu/cuda/backend/span_native_wino_vertical.cuh"

namespace sn = kirari::gpu::cuda::span_native;
constexpr int channels = 64;

extern "C" size_t poids(const uint16_t* krsc, uint32_t* dest) {
  const auto packed = sn::vertical::pack<channels>(krsc);
  if (dest) std::memcpy(dest, packed.data(), packed.size() * sizeof(uint32_t));
  return packed.size() * sizeof(uint32_t);
}

// Instanciation et découpage repris du témoin C64 natif.
extern "C" int lancer(const __half* source, const uint4* filtres, const float* biais, __half* out,
                      int largeur, int hauteur, cudaStream_t stream) {
  sn::Params p;
  p.in[0] = source;
  p.bias = p.b1 = biais;
  p.out = out;
  p.fh = hauteur;
  p.fw = largeur;
  p.w = filtres;
  constexpr int band = 128;
  constexpr int tile = sn::vertical::kHeight;
  for (int row = 0; row < hauteur; row += band) {
    p.y0 = row;
    p.y1 = std::min(hauteur, row + band);
    const int first = (row / tile) * tile;
    const dim3 grid((largeur + sn::kTW - 1) / sn::kTW, (p.y1 - first + tile - 1) / tile);
    sn::vertical::convolution<channels, false, true, true>
        <<<grid, sn::vertical::kWorkers<channels>, sn::vertical::kShared<channels>, stream>>>(p);
  }
  return static_cast<int>(cudaPeekAtLastError());
}
