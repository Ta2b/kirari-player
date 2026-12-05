// L'abandon des lignes mortes du SPAN FP16 natif dans le L2 (essai --span-l2-discard, docs/moteurs.md) :
// discard.global.L2 sur chaque ligne de 128 octets d'une plage, pour que le L2 la rende sans la réécrire en
// mémoire. Référence : PTX ISA, « Data Movement and Conversion Instructions: discard » (PTX 7.4, sm_80) ;
// l'effet est celui d'une écriture de valeurs indéterminées, lues telles quelles jusqu'à la prochaine
// écriture. Seules des lignes que plus aucune couche ne lit avant de les réécrire en entier sont donc
// passées ici (nets/span/band_plan.h, dead_rows) : la sortie reste la même au bit près.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda::span_native {

inline constexpr int kDiscardLine = 128;
inline constexpr int kDiscardRanges = 3;

// Des lignes entières de 128 octets : begin aligné, count lignes à la suite.
struct L2Discard {
  std::uintptr_t begin[kDiscardRanges] = {};
  unsigned count[kDiscardRanges] = {};
};

__global__ void __launch_bounds__(256) discard_l2(L2Discard d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned stride = gridDim.x * blockDim.x;
#pragma unroll
  for (int r = 0; r < kDiscardRanges; ++r) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < d.count[r]; i += stride) {
      // L'adresse générique de cudaMalloc, convertie dans l'espace global que l'instruction nomme.
      const auto line = static_cast<unsigned long long>(__cvta_generic_to_global(
          reinterpret_cast<const void*>(d.begin[r] + std::uintptr_t{i} * kDiscardLine)));
      asm volatile("discard.global.L2 [%0], 128;" ::"l"(line) : "memory");
    }
  }
#else
  static_cast<void>(d);  // avant sm_80, pas d'instruction : l'essai ne s'allume pas (native16.cu)
#endif
}

// Les lignes de 128 octets contenues en entier dans [from, to) : une ligne à cheval sur une plage vivante
// n'est jamais touchée.
inline bool add_discard(L2Discard& d, int& used, const void* from, const void* to) {
  const auto a = reinterpret_cast<std::uintptr_t>(from);
  const auto b = reinterpret_cast<std::uintptr_t>(to);
  const std::uintptr_t first = (a + kDiscardLine - 1) / kDiscardLine * kDiscardLine;
  const std::uintptr_t end = b / kDiscardLine * kDiscardLine;
  if (end <= first || used >= kDiscardRanges) return false;
  d.begin[used] = first;
  d.count[used] = static_cast<unsigned>((end - first) / kDiscardLine);
  ++used;
  return true;
}

// Un lancement pour toutes les plages d'un bloc du réseau : une grille fixe qui parcourt les lignes.
inline void launch_discard(cudaStream_t stream, const L2Discard& d) {
  unsigned most = 0;
  for (const unsigned count : d.count) most = most > count ? most : count;
  if (most == 0) return;
  constexpr unsigned kThreads = 256, kMaxBlocks = 240;
  const unsigned wanted = (most + kThreads - 1) / kThreads;
  const unsigned blocks = wanted < kMaxBlocks ? wanted : kMaxBlocks;
  discard_l2<<<blocks, kThreads, 0, stream>>>(d);
}

}  // namespace kirari::gpu::cuda::span_native
