// L'ancien nom du module, du temps de src/gpu/ir : les appelants qui écrivent gpu::ir ou ir:: dans
// kirari::gpu compilent sans changement. Chaque en-tête de lower l'inclut ; à retirer quand plus aucun
// appelant ne l'emploie (ADR 0017).
#pragma once

namespace kirari::lower {}

namespace kirari::gpu {
namespace ir = ::kirari::lower;
}  // namespace kirari::gpu
