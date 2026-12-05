// La somme à ordre fixe des sommes partielles de blocs (essai de banc KIRARI_AB_ORDERED_REDUCTIONS) : au lieu
// d'une addition atomique par bloc, dont l'ordre suit l'ordonnancement des blocs et change le dernier bit
// d'une exécution à l'autre, chaque bloc écrit sa part et un seul bloc les additionne ensuite, toujours dans
// le même ordre (chaque fil une suite fixe de parts, en double, puis un arbre fixe en mémoire partagée).
// Même principe que reduce_kernel du découpage de K (kernels/conv/conv.cuh) et que les statistiques de GMFlow
// (nets/gmflow/backbone.cuh).
#pragma once

namespace kirari::gpu::cuda {

// La somme de values[i · stride] pour i de 0 à count − 1, sur un bloc de Threads fils (une dimension) ; le
// résultat vaut dans tous les fils. Chaque fil du bloc doit l'appeler.
template <unsigned Threads>
__device__ double ordered_sum(const float* values, unsigned count, unsigned stride) {
  static_assert((Threads & (Threads - 1U)) == 0U);
  __shared__ double lanes[Threads];
  double sum = 0.0;
  for (unsigned i = threadIdx.x; i < count; i += Threads) sum += static_cast<double>(values[i * stride]);
  lanes[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned half = Threads / 2U; half > 0U; half >>= 1U) {
    if (threadIdx.x < half) lanes[threadIdx.x] += lanes[threadIdx.x + half];
    __syncthreads();
  }
  return lanes[0];
}

}  // namespace kirari::gpu::cuda
