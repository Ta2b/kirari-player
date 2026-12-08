// Le registre des essais : les options de ligne de commande acceptées avec --debug seulement (P2.35), les
// cases « (test) » du menu (PlaySettings::experimental) et les variables de banc KIRARI_AB_, chacun avec sa
// nature, sa date de décision et l'endroit où il se décide. Règle de CLAUDE.md : pas d'essai sans date,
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
    // TemporalFix : sa migration ouvre la série (ADR 0017, étape 3).
    // SPAN.
    {"--span-b-ahead",           Trial::Essai,   "2026-12-22", "docs/moteurs.md"},
    {"--span-early",             Trial::Essai,   "2026-12-31", "docs/moteurs.md"},
    {"--span-l2-discard",        Trial::Essai,   "2026-12-31", "docs/moteurs.md"},
    {"--no-span-reuse",          Trial::Secours, "2026-12-22", "docs/moteurs.md"},
    {"--no-span-tiles",          Trial::Secours, "2026-12-22", "docs/moteurs.md"},
    {"--span-tiles-check",       Trial::Outil,   "",           "docs/moteurs.md"},
    // RIFE, DistilDRBA et le warp.
    {"--rife-encode-all",        Trial::Secours, "2026-12-22", "docs/moteurs.md"},
    {"--rife-at-slot",           Trial::Secours, "2026-12-22", "docs/moteurs.md"},
    {"--rife-warm",              Trial::Essai,   "2026-12-22", "docs/moteurs.md"},
    {"--rife-calm-model",        Trial::Essai,   "2026-12-22", "docs/moteurs.md"},
    {"--no-pose-field",          Trial::Secours, "2026-12-22", "docs/interpolation.md"},
    {"--rife-image",             Trial::Outil,   "",           "docs/interpolation.md"},
    // GMFSS et GMFlow.
    {"--no-gmfss-feature-reuse", Trial::Secours, "2027-01-05", "docs/moteurs.md"},
    // L'ordonnancement et l'anneau (ADR 0017 : voies, réserve).
    {"--lanes",                  Trial::Essai,   "2026-12-22", "docs/adr/0017-runtime-et-arborescence.md"},
    {"--measure-lane",           Trial::Essai,   "2026-12-31", "docs/moteurs.md"},
    {"--interpolate-first",      Trial::Essai,   "2026-12-31", "docs/moteurs.md"},
    {"--marginal-service",       Trial::Essai,   "2026-12-31", "docs/interpolation.md"},
    // TemporalFix natif (CUDA).
    {"--tfix-tile48",            Trial::Essai,   "2026-12-31", "docs/moteurs.md"},
    {"--tfix-conf-fused",        Trial::Essai,   "2026-12-31", "docs/moteurs.md"},
    {"--ring-rgb10a2",           Trial::Essai,   "2027-01-15", "docs/decisions.md"},
    {"--no-ring-rgb10a2",        Trial::Essai,   "2027-01-15", "docs/decisions.md"},
    {"--no-skip-held",           Trial::Secours, "2027-01-31", "docs/interpolation.md"},
    {"--shot-plan",              Trial::Essai,   "2027-01-15", "docs/interpolation.md"},
    // La boucle d'affichage, l'horloge et la présentation (chantier 6).
    {"--no-ring-watcher",        Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--no-precise-wait",        Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--no-audio-pll",           Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--no-vsync-index",         Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--no-present",             Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--display-loss-pressure",  Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--swap-mode",              Trial::Outil,   "",           "docs/interpolation.md"},
    {"--vrr-margin",             Trial::Outil,   "",           "docs/interpolation.md"},
    // La pré-analyse et le grade.
    {"--no-probe-nvdec",         Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--no-shot-cuts",           Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--no-anime-shots",         Trial::Secours, "2026-12-31", "docs/hdr-anime.md"},
    {"--no-effect-highlights",   Trial::Secours, "2026-12-31", "docs/hdr-anime.md"},
    {"--no-hdr-metadata",        Trial::Secours, "2026-12-31", "docs/hdr-anime.md"},
    {"--effect-halo",            Trial::Essai,   "2027-02-15", "docs/hdr-anime.md"},
    {"--effect-spark-context",   Trial::Essai,   "2027-02-15", "docs/hdr-anime.md"},
    {"--effect-cap",             Trial::Essai,   "2027-02-15", "docs/hdr-anime.md"},
    // Les outils de mesure et de diagnostic.
    {"--hdr-metadata",           Trial::Outil,   "",           "docs/hdr-anime.md"},
    {"--present",                Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--no-vrr",                 Trial::Outil,   "",           "docs/interpolation.md"},
    {"--one-lane",               Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--profile-dispatches",     Trial::Outil,   "",           "docs/moteurs.md"},
    {"--effect-mask-view",       Trial::Outil,   "",           "docs/hdr-anime.md"},
    {"--effect-mask-raw",        Trial::Outil,   "",           "docs/hdr-anime.md"},
    {"--smooth-drawings",        Trial::Outil,   "",           "docs/interpolation.md"},
    {"--pause-at",               Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--vk-no-matrix",           Trial::Outil,   "",           "docs/moteurs.md"},
    {"--vk-autotune",            Trial::Outil,   "",           "docs/moteurs.md"},
    {"--vk-int8-dot4",           Trial::Essai,   "2026-12-22", "docs/moteurs.md"},
    {"--vk-float-twins",         Trial::Essai,   "2026-12-22", "docs/moteurs.md"},
    {"--vk-coopmat-m8",          Trial::Essai,   "2027-03-31", "docs/moteurs.md"},
    {"--vk-weights-columns",     Trial::Essai,   "2026-12-31", "docs/moteurs.md"},
    {"--vk-tile-weights",        Trial::Essai,   "2027-01-31", "docs/moteurs.md"},
    {"--vk-wino-cn",             Trial::Essai,   "2027-01-31", "docs/moteurs.md"},
    {"--vk-store16",             Trial::Essai,   "2027-01-31", "docs/moteurs.md"},
};

// Les cases « (test) » du menu, gardées dans play.toml ([experimental]). Leurs options de ligne de commande
// (--no-pose-field…) les posent pour une lecture. « Enhance local glows » (effect_glow) est un
// réglage, pas un essai : il n'est pas ici.
inline constexpr TrialOption kTrialSettings[]{
    {"experimental.sharp1_winograd",     Trial::Secours, "2026-12-22", "docs/bancs.md"},
    {"experimental.pose_field",          Trial::Secours, "2026-12-22", "docs/interpolation.md"},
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
    // GMFSS et GMFlow.
    {"KIRARI_AB_GMFLOW_ATTN_PADDING",         Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_ATTN_STRICT_QUARTER",  Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_GLOBAL_PREFETCH",      Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_MLP_COMPACT96",        Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_MLP_PAIRS",            Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFLOW_MLP_STRICT64",         Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFSS_FEATURE_WIDTH",         Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFSS_GRID_TAIL",             Trial::Essai, "2027-01-05", "docs/moteurs.md"},
    {"KIRARI_AB_GMFSS_JOIN_PHASES",           Trial::Essai, "2027-01-05", "docs/moteurs.md"},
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
