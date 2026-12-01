// Les fichiers des modèles d'une lecture : l'option de la ligne de commande l'emporte, puis le choix du menu
// (un nom de fichier à côté du modèle par défaut), puis le modèle par défaut ; le dossier du modèle par
// défaut donne la liste du menu. Le catalogue et les crans, eux, sont des règles de la chaîne
// (model_choice.h).
#pragma once

#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "app/play/chain/plan/model_choice.h"
#include "app/play/player/options.h"
#include "app/play/settings/settings.h"
#include "core/types.h"

namespace kirari::app::play {

struct PlayerPaths;

// SPAN : --model, sinon settings.model s'il est au catalogue, sinon le modèle par défaut ; le menu propose le
// catalogue présent dans le dossier. bundled : les modèles livrés avec le lecteur (default_model_candidates),
// cherchés en dernier.
std::expected<ModelChoice, Refusal> choose_model(const PlayOptions& options,
                                                 const std::filesystem::path& home,
                                                 const PlaySettings& settings,
                                                 const std::filesystem::path& bundled = {});
// RIFE : --rife-model, sinon settings.rife_model s'il est au catalogue, sinon le premier de
// preference présent. Un choix absent du dossier est signalé au journal et le défaut le remplace.
std::expected<ModelChoice, Refusal> choose_rife_model(
    const PlayOptions& options, const std::filesystem::path& home, const PlaySettings& settings,
    std::span<const std::string_view> preference = kRifeForRtx, const std::filesystem::path& bundled = {});
// Où chercher les graphes de DistilDRBA et de GMFSS : le dossier donné (--gmfss-dir), à côté du modèle RIFE
// choisi, dans les dossiers RIFE, puis dans ceux des modèles rangés hors du paquet (dossier des données,
// ~/kirari/models/rife). GMFSS cherche aussi le voisin « gmfss » de chacun (gmfss_places).
std::vector<std::filesystem::path> motion_model_dirs(const PlayerPaths& paths,
                                                     const std::optional<ModelChoice>& rife,
                                                     const std::optional<std::filesystem::path>& given = {});

}  // namespace kirari::app::play
