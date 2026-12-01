// Les plans préconstruits locaux ne sont autorisés que par un manifeste signé de la version du lecteur.
#pragma once

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/prebuilt_plan.h"

namespace kirari::app::play {

// Absent : liste vide. Présent mais non authentique / invalide : refus. Le hash des plans eux-mêmes est
// vérifié au moment de leur copie dans le staging de la clé locale, pas au chargement de ce manifeste.
std::expected<std::vector<gpu::PrebuiltPlan>, Refusal> read_verified_prebuilt_bundle(
    const std::filesystem::path& bundle, std::string_view version, const std::vector<std::string>& keys);

}  // namespace kirari::app::play
