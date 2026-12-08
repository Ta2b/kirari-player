// Ce que l'on voit d'un réseau natif de GMFSS (docs/moteurs.md), le GridNet de la fusion ou la paire : des
// morceaux dont les sommes se choisissent à part (nets/gmfss/plan.cuh). En-tête sans std::expected :
// il est lu par nvcc en C++20.
#pragma once

#include <cstdint>
#include <span>
#include <string>

#include "gpu/nvidia/kernels/conv/sums.h"

namespace kirari::gpu::cuda {

class GmfssNativeParts {
 public:
  virtual ~GmfssNativeParts() = default;
  virtual int pieces() const = 0;
  virtual std::string piece_name(int piece) const = 0;
  // Le morceau a-t-il une tête : des convolutions qui écrivent une sortie du réseau ?
  virtual bool has_head(int piece) const = 0;
  // Les sommes de chaque morceau (precisions[morceau]), la tête à part ; elles valent pour les lancements
  // suivants.
  virtual void use(std::span<const RifeNativePrecision> precisions) = 0;
  // Libère les poids rangés pour les tuiles que les sommes posées n'emploient pas : use ne doit plus en
  // changer.
  virtual void trim() = 0;
  virtual std::int64_t workspace_bytes() const = 0;
};

}  // namespace kirari::gpu::cuda
