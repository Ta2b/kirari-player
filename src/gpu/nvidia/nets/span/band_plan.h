// Le calendrier des bandes du SPAN FP16 natif (nets/span/native16.cu), sans CUDA : le front d'une vague
// de couches, et les lignes des tampons de travail que plus aucune couche ne lit (essai --span-l2-discard,
// docs/moteurs.md). tests/unit/gpu/span_band_plan_test.cpp rejoue les vagues sur l'hôte et vérifie
// qu'aucune ligne abandonnée n'est relue avant d'être réécrite.
//
// Les tampons partagés d'un bloc à l'autre : T1 (c1 → c2), T2 (c2 → c3), et l'entrée x des blocs 2 et
// suivants, alternée entre X0 et X1 (écrite par c3 du bloc d'avant, lue par c1 et la porte de c3). Chaque
// ligne y passe d'un bloc au suivant : écrite par le bloc b, lue par ses lecteurs, puis réécrite par le bloc
// b + 1 trois couches plus loin. Entre-temps, le L2 l'a déjà évincée, donc réécrite en mémoire, alors que
// personne ne la lira (docs/moteurs.md). S0, K1, le T1 du dernier bloc et sa sortie restent : conv_cat et
// to_pixel les lisent.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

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

// Ce qu'un lecteur relit au-dessous de sa fin à la vague suivante : la tuile verticale part de la ligne
// alignée à 4 sous son début, plus une ligne de halo (wino.cuh, vertical::convolution) ; la directe et
// F(2×2) moins. Huit lignes couvrent toutes les formes.
inline constexpr int kDeadMargin = 8;

enum class Buffer : int { kT1, kT2, kInput };

// Des lignes [from, to) d'un tampon à abandonner.
struct DeadRange {
  Buffer buffer = Buffer::kT1;
  int from = 0, to = 0;
};

struct DeadRows {
  std::array<DeadRange, 3> ranges{};
  int count = 0;
};

// Les lignes mortes des tampons du bloc b, une fois sa porte (c3) lancée, avant que le bloc b + 1 ne lance
// quoi que ce soit à cette vague. done : la fin de chaque couche (Front::done), à jour pour le bloc b et
// encore à la vague d'avant pour b + 1 ; dropped : par couche lectrice, jusqu'où ses lignes sont déjà
// abandonnées (remis à zéro à chaque image).
//
// Une ligne de T1 du bloc b est morte quand c2 de b l'a lue sans plus y revenir (sous done - kDeadMargin, ou
// toute l'image quand c2 a fini) ; elle reste celle du bloc b + 1 sous la fin que c1 de b + 1 a atteinte à la
// vague d'avant : celles-là sont vivantes, jamais abandonnées. De même pour T2 (c3 lit, c2 de b + 1 réécrit)
// et l'entrée x de b (c1 et c3 lisent, c3 de b + 1 réécrit). Au dernier bloc, rien ne réécrit : le plancher
// est nul.
inline DeadRows dead_rows(int block, int blocks, int fh, const int* done, int* dropped) {
  DeadRows dead;
  const bool last = block == blocks - 1;
  // key : la place de ce tampon dans dropped ; reader : la couche qui le lit en dernier.
  const auto add = [&](Buffer buffer, int key, int reader, int floor) {
    const int read = done[reader];
    const int upper = read >= fh ? fh : read - kDeadMargin;
    const int from = std::max(floor, dropped[key]);
    if (upper <= from) return;
    dropped[key] = upper;
    dead.ranges[static_cast<std::size_t>(dead.count++)] = DeadRange{buffer, from, upper};
  };
  // Le T1 du dernier bloc est lu par conv_cat.
  if (!last) add(Buffer::kT1, conv_layer(block, 1), conv_layer(block, 1), done[conv_layer(block + 1, 0)]);
  add(Buffer::kT2, conv_layer(block, 2), conv_layer(block, 2), last ? 0 : done[conv_layer(block + 1, 1)]);
  // Les entrées des blocs 0 et 1 sont S0 et K1, que conv_cat lit. c3 suit c1 : sa fin borne les deux.
  if (block >= 2)
    add(Buffer::kInput, conv_layer(block, 0), conv_layer(block, 2),
        last ? 0 : done[conv_layer(block + 1, 2)]);
  return dead;
}

}  // namespace kirari::gpu::cuda::span_bands
