// Poids déjà arrondis à la grille INT8 (import des Q/DQ INT8, onnx_int8.h) : retrouver leurs entiers de
// [-128, 127] et l'échelle de chaque canal de sortie, pour les noyaux INT8 (matrices coopératives, dot4).
// L'IR ne garde que les valeurs q × échelle.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "lower/ir.h"

namespace kirari::lower {

struct Int8Weights {
  std::vector<std::uint8_t> bytes;  // entiers INT8 en complément à deux, dans l'ordre des poids
  std::vector<float> scale;         // une échelle par canal de sortie
};

// nullopt si les poids ne sont pas rangés sur une grille INT8 à échelle par canal (à un arrondi float16
// près), ou s'ils ne sont pas de rang 4. L'échelle d'un canal vaut son maximum absolu / k, k entier de 1
// à 128 : 127 d'ordinaire (étalonnage symétrique par amax), plus petit quand le plus grand entier du
// canal l'est (échelle par tenseur, ou canal de petits poids).
std::optional<Int8Weights> recover_int8_weights(const Value& weights);

}  // namespace kirari::lower
