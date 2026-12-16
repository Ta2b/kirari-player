// Le registre des essais : les options de ligne de commande acceptées avec --debug seulement (P2.35), les
// cases « (test) » du menu (PlaySettings::experimental) et les variables de banc KIRARI_AB_, chacun avec sa
// nature, sa date de décision et l'endroit où il se décide. Règle de GUIDE.md : pas d'essai sans date,
// mesure et décision. tools/ci/check-trial-options.py lit ces tableaux et fait échouer les règles quand une
// date est passée : on décide alors (garder par défaut, garder en secours, supprimer) ou on repousse la date
// en le justifiant dans la PR.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string_view>

namespace kirari::app::play {

enum class Trial : std::uint8_t {
  Essai,    // une bascule à juger : défaut, secours ou suppression à la date dite
  Secours,  // l'ancien chemin d'un défaut, pour comparer ou se replier ; supprimé à la date sauf mesure
  Outil,    // une aide de mesure ou de diagnostic, sans date ; ne change pas le défaut
};

struct TrialOption {
  std::string_view name;  // l'option sans valeur (« --present »), ou la clé de play.toml (« experimental.… »)
  Trial kind;
  std::string_view until;  // AAAA-MM-JJ, la décision ; vide pour un outil
  std::string_view where;  // le document ou le chantier qui décide
};

// --- Le registre ---

// clang-format off
inline constexpr TrialOption kTrialOptions[]{
    // SPAN.
    {"--span-tiles-check",       Trial::Outil,   "",           "docs/moteurs.md"},
    // RIFE, DistilDRBA et le warp.
    {"--rife-image",             Trial::Outil,   "",           "docs/interpolation.md"},
    // GMFSS et GMFlow.
    {"--no-gmfss-feature-reuse", Trial::Secours, "2027-01-05", "docs/moteurs.md"},
    // L'anneau, les images tenues et le plan par plan.
    {"--ring-rgb10a2",           Trial::Essai,   "2027-01-15", "docs/decisions.md"},
    {"--no-ring-rgb10a2",        Trial::Essai,   "2027-01-15", "docs/decisions.md"},
    {"--no-skip-held",           Trial::Secours, "2027-01-31", "docs/interpolation.md"},
    {"--shot-plan",              Trial::Essai,   "2027-01-15", "docs/interpolation.md"},
    // La boucle d'affichage, l'horloge et la présentation (chantier 6).
    {"--no-present",             Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--display-loss-pressure",  Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--swap-mode",              Trial::Outil,   "",           "docs/interpolation.md"},
    {"--vrr-margin",             Trial::Outil,   "",           "docs/interpolation.md"},
    // La pré-analyse et le grade.
    {"--no-probe-nvdec",         Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--no-shot-cuts",           Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--no-anime-shots",         Trial::Secours, "2026-12-31", "docs/hdr-anime.md"},
    {"--no-hdr-metadata",        Trial::Secours, "2026-12-31", "docs/hdr-anime.md"},
    {"--no-emitters",            Trial::Secours, "2027-01-31", "docs/hdr-anime.md"},
    // Les outils de mesure et de diagnostic.
    {"--emitters-mask",          Trial::Outil,   "",           "docs/hdr-anime.md"},
    {"--hdr-metadata",           Trial::Outil,   "",           "docs/hdr-anime.md"},
    {"--present",                Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--no-vrr",                 Trial::Outil,   "",           "docs/interpolation.md"},
    {"--one-lane",               Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--profile-dispatches",     Trial::Outil,   "",           "docs/moteurs.md"},
    {"--smooth-drawings",        Trial::Outil,   "",           "docs/interpolation.md"},
    {"--pause-at",               Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--vk-no-matrix",           Trial::Outil,   "",           "docs/moteurs.md"},
    {"--vk-autotune",            Trial::Outil,   "",           "docs/moteurs.md"},
    {"--vk-int8-dot4",           Trial::Essai,   "2026-12-22", "docs/moteurs.md"},
    {"--vk-coopmat-m8",          Trial::Essai,   "2027-03-31", "docs/moteurs.md"},
    {"--vk-weights-columns",     Trial::Essai,   "2026-12-31", "docs/moteurs.md"},
};

// Les cases « (test) » du menu, gardées dans play.toml ([experimental]). Une option de ligne de commande peut
// en poser une pour une lecture.
inline constexpr TrialOption kTrialSettings[]{
    {"experimental.sharp1_winograd",     Trial::Secours, "2026-12-22", "docs/bancs.md"},
};

// Les variables d'environnement des essais A/B (marque « env: banc », tools/ci/check-no-getenv.sh) : la seule
// entorse à la règle « aucun getenv », tenue au même registre et aux mêmes dates.
inline constexpr TrialOption kTrialEnv[]{
    // SPAN, RIFE et DistilDRBA : décidés à leur migration.
    {"KIRARI_AB_SPAN_GATE_CAT",               Trial::Essai, "2026-12-22", "docs/moteurs.md"},
    {"KIRARI_AB_SPAN_L1_INPUT",               Trial::Essai, "2026-12-22", "docs/moteurs.md"},
    {"KIRARI_AB_SPAN_SHARP1_WINOGRAD",        Trial::Essai, "2026-12-22", "docs/bancs.md"},
    {"KIRARI_AB_RIFE_RESIDENT",               Trial::Essai, "2026-12-22", "docs/moteurs.md"},
    {"KIRARI_AB_WARP_PAN_ONCE",               Trial::Essai, "2026-12-31", "docs/moteurs.md"},
    {"KIRARI_AB_ORDERED_REDUCTIONS",          Trial::Essai, "2026-12-31", "docs/moteurs.md"},
    // Vulkan : sommes float16 du direct empaqueté vidées tous les 16, 32 ou 64 canaux (device/profile.h).
    {"KIRARI_AB_VK_F16P_FLUSH",               Trial::Essai, "2026-12-31", "docs/moteurs.md"},
    // Vulkan : Conv en produits float16 par paires à somme float (v_dot2_f32_f16, net/program.h,
    // Target::f16_dot2), par défaut sous RADV ; 0 l'éteint (secours, ABBA), 1 la force en GLSL sous le pilote
    // AMD (essai à mesurer sur Radeon 860M).
    {"KIRARI_AB_VK_F16_DOT2",                 Trial::Essai, "2027-01-31", "docs/moteurs.md"},
    // Vulkan : la file des réseaux sur la famille de calcul (« compute » : la deuxième, « compute0 » : celle de
    // libplacebo) au lieu de la famille graphique, que la carte alterne avec l'écran et le grade avant le warp.
    {"KIRARI_AB_VK_ENGINE_QUEUE",             Trial::Essai, "2027-01-15", "docs/moteurs.md"},
    // Vulkan : les passes de calcul de libplacebo (« off ») sur sa file graphique au lieu de la famille de
    // calcul, où elles tournent à côté des réseaux sous le grade.
    {"KIRARI_AB_PL_ASYNC_COMPUTE",            Trial::Essai, "2027-01-15", "docs/moteurs.md"},
    // Vulkan : statistiques du compilateur par pipeline (registres, mémoire scratch), un diagnostic
    // (compute/context_create.cpp, tools/vk/isa_audit.py).
    {"KIRARI_AB_VK_PIPELINE_STATS",           Trial::Outil, "",           "docs/moteurs.md"},
    // GMFSS et GMFlow.
    {"KIRARI_AB_GMFLOW_ATTN_PADDING",         Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_ATTN_STRICT_QUARTER",  Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_GLOBAL_PREFETCH",      Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_MLP_COMPACT96",        Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_MLP_PAIRS",            Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_MLP_STRICT64",         Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFSS_FEATURE_WIDTH",         Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFSS_GRID_TAIL",             Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFSS_PACKED_SPLATS",         Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFSS_SPLAT_CROP",            Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    // La présentation.
    {"KIRARI_AB_GRADE_QUEUE_WAIT",            Trial::Essai, "2026-12-31", "docs/interpolation.md"},
    {"KIRARI_AB_SWAP_DEPTH",                  Trial::Essai, "2026-12-31", "docs/interpolation.md"},
};
// clang-format on

// Vrai pour une option du registre, avec ou sans valeur (« --present=wait »).
inline bool is_trial(std::string_view arg) {
  const std::string_view name = arg.substr(0, arg.find('='));
  return std::ranges::find(kTrialOptions, name, &TrialOption::name) != std::ranges::end(kTrialOptions);
}

}  // namespace kirari::app::play
