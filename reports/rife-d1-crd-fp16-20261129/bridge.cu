// Banc isolé : même gabarit FP16 et même géométrie 32×4 dans les deux bras.
// La copie mécanique ne change que l'assertion statique FixedD1/CRD.
#include "rife_native_glue_crd.cu"

#include <cstring>
#include <span>

namespace kirari::gpu::cuda::rife_native {
namespace {

// Témoin de diagnostic : matérialise les 28 canaux de X (+4 zéros) sans convolution.
// Exactement les mêmes deux glue_half que le noyau chronométré. Une seule tuile est
// propriétaire de chaque pixel (r>0 et c>0, comme le flot compact de production).
template <int K, bool Packed, bool Crd>
__global__ void dump_x(FusedGlueParams g, __half* output) {
  extern __shared__ __align__(16) unsigned char raw[];
  auto* s = reinterpret_cast<__half*>(raw);
  auto* at = s + G::kIR * G::kIC * kLds;
  const int yo = static_cast<int>(blockIdx.y) * G::kTH;
  const int xo = static_cast<int>(blockIdx.x) * kTW;
  const int y0 = 2 * yo - 1, x0 = 2 * xo - 1;
  const warp::Span px{max(x0, 0), min(x0 + G::kIC - 1, g.width - 1)};
  const warp::Span py{max(y0, 0), min(y0 + G::kIR - 1, g.height - 1)};
  std::conditional_t<Crd, relay::RelayCrd, warp::Staged> src[K];
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const auto& f = g.source[j];
    if constexpr (Crd)
      src[j] = relay::stage_relay_crd(f, j == K - 1, px, py, at, f.scale);
    else
      src[j] = glue::stage_source(f, j == K - 1, px, py, at);
    at += (j == K - 1 ? glue::kLastStride : glue::kFlowStride) * glue_capacity(f.scale, 1);
  }
  __syncthreads();
  const auto write = [&](int half) {
    for (int q = static_cast<int>(threadIdx.x); q < G::kIR * G::kIC; q += kThreads) {
      const int r = q / G::kIC, c = q % G::kIC;
      const int y = y0 + r, x = x0 + c;
      if (r == 0 || c == 0 || y < 0 || x < 0 || y >= g.height || x >= g.width) continue;
      const auto* from = reinterpret_cast<const uint4*>(s + (r * G::kIC + smem_col<2, G::kIC>(c)) * kLds);
      auto* to = reinterpret_cast<uint4*>(output + (static_cast<long>(y) * g.width + x) * 32 + half * 16);
      to[0] = from[0];
      to[1] = from[1];
    }
  };
  glue_half<K, 1, 0, true, Packed>(s, g, src, y0, x0);
  __syncthreads();
  write(0);
  __syncthreads();
  glue_half<K, 1, 1, true, Packed>(s, g, src, y0, x0);
  __syncthreads();
  write(1);
}

template <int K, bool Packed>
int launch(int mode, dim3 grid, int smem, cudaStream_t stream, const Params& p, const FusedGlueParams& g,
           __half* diagnostics) {
  if (diagnostics != nullptr) {
    if (mode == 0) dump_x<K, Packed, false><<<grid, kThreads, smem, stream>>>(g, diagnostics);
    else dump_x<K, Packed, true><<<grid, kThreads, smem, stream>>>(g, diagnostics);
  } else if (mode == 0) {
    // Vrai lanceur du lecteur, sans variante fixe ni réécriture.
    pick_glue(RifeNativeSums::kF16, K, 1, 16)(grid, smem, stream, p, g);
  } else {
    glue_conv_kernel<K, 1, 16, Acc::kF16, true, Packed, false, false, true>
        <<<grid, kThreads, smem, stream>>>(p, g);
  }
  return cudaGetLastError();
}

}  // namespace

extern "C" std::size_t rife_d1_packed_bytes() { return 16 * 9 * 32 * sizeof(__half); }

extern "C" int rife_d1_pack(const void* weights, void* packed, std::size_t bytes) {
  Dense d;
  d.cout = 16;
  d.cin = 32;
  const auto* first = static_cast<const __half*>(weights);
  d.w.assign(first, first + 16 * 9 * 32);
  const auto words = packed_weights(d, 16);
  if (words.size() * sizeof(words[0]) != bytes) return 1;
  std::memcpy(packed, words.data(), bytes);
  return 0;
}

extern "C" int rife_d1_launch(int mode, int packed, int k, int h, int w, const void* frames,
                              const void* fa, const void* fb, const void* const* heads,
                              const void* weights, const float* bias, const float* slope,
                              void* flow, void* output, void* diagnostics, cudaStream_t stream) {
  if ((mode != 0 && mode != 1) || (packed != 0 && packed != 1) || (k != 3 && k != 4) ||
      h <= 0 || w <= 0 || h % 16 || w % 16) return cudaErrorInvalidValue;
  constexpr int full[]{8, 8, 4, 2}, lite[]{8, 4, 2};
  const int* scales = k == 4 ? full : lite;
  FusedGlueParams g{};
  g.height = g.out_height = h;
  g.width = g.out_width = w;
  g.reduce = 1;
  g.flows = k;
  g.input = frames;
  g.encode = fa;
  g.encode_b = fb;
  g.encode_hwc4 = packed != 0;
  g.x = flow;
  g.x_pitch = kRifeCompactFlowPitch;
  for (int j = 0; j < k; ++j) g.source[j] = FusedFlowSource{heads[j], h / (2 * scales[j]), w / (2 * scales[j]), scales[j], 56};
  Params p{};
  p.in_ld = p.cin = 32;
  p.ih = h;
  p.iw = w;
  p.out = static_cast<__half*>(output);
  p.out_ld = p.out_ch = 16;
  p.oh = h / 2;
  p.ow = w / 2;
  p.w = static_cast<const uint4*>(weights);
  p.bias = bias;
  p.slope = slope;
  const dim3 grid((p.ow + kTW - 1) / kTW, (p.oh + kWarps - 1) / kWarps);
  const int smem = glue_smem(std::span(scales, static_cast<std::size_t>(k)), 1);
  auto* d = static_cast<__half*>(diagnostics);
  if (k == 4) return packed ? launch<4, true>(mode, grid, smem, stream, p, g, d)
                           : launch<4, false>(mode, grid, smem, stream, p, g, d);
  return packed ? launch<3, true>(mode, grid, smem, stream, p, g, d)
                : launch<3, false>(mode, grid, smem, stream, p, g, d);
}
}  // namespace kirari::gpu::cuda::rife_native
