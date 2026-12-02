// La description d'une couche de convolution native, telle que prepare la lit : en-tête léger, sans code
// de périphérique, lu aussi par le C++ de l'hôte.
#pragma once

#include <vector>

namespace kirari::gpu::cuda {

// Une couche, telle que prepare::RifeNativeLayer la lit (poids [cout][kernel²][cin] en flottants).
struct RifeNativeConv {
  bool transposed = false;
  int cin = 0;
  int cout = 0;
  int stride = 1;
  std::vector<float> weights;
  std::vector<float> bias;
  std::vector<float> slope;  // vide : pas d'activation
  std::vector<float> scale;  // vide : pas de résiduel
};

}  // namespace kirari::gpu::cuda
