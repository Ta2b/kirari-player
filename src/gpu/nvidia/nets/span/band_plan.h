// Le calendrier des bandes du SPAN FP16 natif (nets/span/native16.cu), sans CUDA : le front d'une vague
// de couches. tests/unit/gpu/span_band_plan_test.cpp rejoue les vagues sur l'hôte et vérifie que chaque ligne
// lue vient de la couche attendue.
//
// Les tampons partagés d'un bloc à l'autre : T1 (c1 → c2), T2 (c2 → c3), et l'entrée x des blocs 2 et
// suivants, alternée entre X0 et X1 (écrite par c3 du bloc d'avant, lue par c1 et la porte de c3). Chaque
// ligne y passe d'un bloc au suivant : écrite par le bloc b, lue par ses lecteurs, puis réécrite par le bloc
// b + 1 trois couches plus loin. S0, K1, le T1 du dernier bloc et sa sortie restent : conv_cat et to_pixel
// les lisent.
#pragma once

#include <algorithm>

namespace kirari::gpu::cuda::span_bands {

// Des lignes de demi-résolution [from, to) d'une couche.
struct Rows {
  int from = 0, to = 0;
};

// Le front d'une vague de couches (les bandes) : end, la fin des lignes que la couche d'avant a faites ;
// next(r) rend les lignes que la suivante, de rayon r, peut faire maintenant, sans attendre, et avance. Une
// couche finit r lignes avant celle qu'elle lit (son halo), sauf au bas de l'image, où tout est là. done : la
// fin atteinte par chaque couche à la vague d'avant, d'où elle reprend.
struct Front {
  int fh = 0;
  int end = 0;
  int* done = nullptr;
  int layer = 0;
  Rows next(int radius, int quantum = 1) {
    const int available = std::max(0, end - radius);
    const int to = std::max(done[layer], end >= fh ? fh : available / quantum * quantum);
    const Rows rows{done[layer], to};
    done[layer++] = to;
    end = to;
    return rows;
  }
};

// La couche de la convolution i (0 : c1, 1 : c2, 2 : c3) du bloc b ; conv_1 est la couche 0.
constexpr int conv_layer(int block, int i) {
  return 1 + 3 * block + i;
}

}  // namespace kirari::gpu::cuda::span_bands
