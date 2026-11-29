#include <algorithm>
#include <cstring>

#include "gpu/cuda/backend/span_native_conv.cuh"

namespace sn = kirari::gpu::cuda::span_native;
constexpr int channels = 64;

extern "C" size_t poids(const uint16_t* krsc, uint32_t* dest) {
  const auto packed = sn::pack(krsc, channels, 9, channels);
  if (dest) std::memcpy(dest, packed.data(), packed.size() * sizeof(uint32_t));
  return packed.size() * sizeof(uint32_t);
}

static int lancer_par_bandes(const __half* source, const uint4* filtres, const float* biais, __half* out,
                             int largeur, int hauteur, int band, cudaStream_t stream) {
  sn::Params p;
  p.in[0] = source;
  p.bias = p.b1 = biais;
  p.out = out;
  p.fh = hauteur;
  p.fw = largeur;
  p.w = filtres;
  for (int row = 0; row < hauteur; row += band) {
    p.y0 = row;
    p.y1 = std::min(hauteur, row + band);
    const dim3 grid((largeur + sn::kTW - 1) / sn::kTW, (p.y1 - row + sn::kTH - 1) / sn::kTH);
    sn::conv_kernel<channels, channels, 9, 1, sn::Src::kNhwc, sn::Mode::kPlain, true, sn::Acc::kF16>
        <<<grid, sn::kThreads, sn::smem_bytes(channels, channels, 9), stream>>>(p);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

// Même découpage par 128 lignes que le témoin historique CUDA C64.
extern "C" int lancer(const __half* source, const uint4* filtres, const float* biais, __half* out, int largeur,
                      int hauteur, cudaStream_t stream) {
  return lancer_par_bandes(source, filtres, biais, out, largeur, hauteur, 128, stream);
}

// Même noyau et mêmes poids, mais un seul lancement comme la voie Triton.
extern "C" int lancer_image(const __half* source, const uint4* filtres, const float* biais, __half* out,
                            int largeur, int hauteur, cudaStream_t stream) {
  return lancer_par_bandes(source, filtres, biais, out, largeur, hauteur, hauteur, stream);
}
