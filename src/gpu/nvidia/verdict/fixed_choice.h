// Le verdict sans chrono (ADR 0017 §10.4) : sur une architecture mesurée au banc, un choix natif contre
// TensorRT ne se chronomètre plus au chargement. Le bruit de l'essai minuté (jusqu'à 10 % entre deux
// lancements) faisait changer le choix, donc l'image, d'un lancement à l'autre. La justesse se contrôle
// toujours. Ada (sm_89, RTX 40) : TemporalFix (fenêtre 6,60 contre 7,50 ms, encodeur 0,37 contre 0,43),
// GMFlow (paire GMFSS 14,1 contre 24,6 ms), la queue de DistilDRBA, mesurés sur RTX 4070 Ti en décembre 2026.
#pragma once

#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

// La carte courante est-elle une architecture dont les choix natifs sont fixés ?
inline bool native_choice_fixed() {
  int device = 0;
  int major = 0;
  int minor = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
    return false;
  return major == 8 && minor == 9;
}

}  // namespace kirari::gpu::cuda
