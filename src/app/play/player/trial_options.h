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
    {"--tfix-native",            Trial::Essai,   "2026-12-15", "docs/tfix-natif.md"},
    {"--no-tfix-fused",          Trial::Secours, "2026-12-15", "docs/temporalfix.md"},
    {"--no-tfix-cache",          Trial::Secours, "2026-12-15", "docs/temporalfix.md"},
    // SPAN.
    {"--no-span-native",         Trial::Secours, "2026-12-22", "docs/span-native16.md"},
    {"--span-native-edges",      Trial::Essai,   "2026-12-22", "docs/span-native16.md"},
    {"--span-fp8-native-blocks", Trial::Essai,   "2026-12-22", "docs/span-fp8-cutlass.md"},
    {"--span-b-ahead",           Trial::Essai,   "2026-12-22", "docs/span-native16.md"},
    {"--no-span-reuse",          Trial::Secours, "2026-12-22", "docs/tuiles-span.md"},
    {"--no-span-tiles",          Trial::Secours, "2026-12-22", "docs/tuiles-span.md"},
    {"--span-tiles-check",       Trial::Outil,   "",           "docs/tuiles-span.md"},
    // RIFE, DistilDRBA et le warp.
    {"--no-rife-native",         Trial::Secours, "2026-12-22", "docs/rife-natif.md"},
    {"--no-rife-hwc8",           Trial::Secours, "2026-12-22", "docs/interpolation.md"},
    {"--rife-encode-all",        Trial::Secours, "2026-12-22", "docs/rife-fusionne.md"},
    {"--rife-at-slot",           Trial::Secours, "2026-12-22", "docs/rife-fusionne.md"},
    {"--rife-warm",              Trial::Essai,   "2026-12-22", "docs/phase6-a-tester.md"},
    {"--rife-calm-model",        Trial::Essai,   "2026-12-22", "docs/phase6-a-tester.md"},
    {"--packed-warp",            Trial::Essai,   "2026-12-22", "docs/rife-natif.md"},
    {"--no-pose-field",          Trial::Secours, "2026-12-22", "docs/interpolation.md"},
    {"--rife-image",             Trial::Outil,   "",           "docs/interpolation.md"},
    // GMFSS et GMFlow.
    {"--no-gmfss-native",        Trial::Secours, "2027-01-05", "docs/gmfss-natif.md"},
    {"--no-gmfss-feature-reuse", Trial::Secours, "2027-01-05", "docs/gmfss-natif.md"},
    {"--gmfss-budget",           Trial::Essai,   "2026-12-15", "docs/interpolation.md"},
    // L'ordonnancement et l'anneau (ADR 0017 : voies, réserve).
    {"--lanes",                  Trial::Essai,   "2026-12-22", "docs/adr/0017-runtime-et-arborescence.md"},
    {"--ring-rgb10a2",           Trial::Essai,   "2027-01-15", "docs/adr/0008-anneau-rgb10a2.md"},
    {"--no-ring-rgb10a2",        Trial::Essai,   "2027-01-15", "docs/adr/0008-anneau-rgb10a2.md"},
    {"--no-skip-held",           Trial::Secours, "2027-01-31", "docs/interpolation.md"},
    {"--shot-plan",              Trial::Essai,   "2027-01-15", "docs/auto-par-plan.md"},
    {"--grain-split",            Trial::Essai,   "2027-01-15", "docs/grain-av1.md"},
    {"--grain",                  Trial::Essai,   "2027-01-15", "docs/grain-av1.md"},
    // La boucle d'affichage, l'horloge et la présentation (chantier 6).
    {"--no-ring-watcher",        Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--no-precise-wait",        Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--no-audio-pll",           Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--no-vsync-index",         Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--no-present",             Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--display-loss-pressure",  Trial::Secours, "2026-12-31", "docs/auto-libre.md"},
    {"--swap-mode",              Trial::Outil,   "",           "docs/auto-libre.md"},
    {"--vrr-margin",             Trial::Outil,   "",           "docs/auto-libre.md"},
    // La pré-analyse et le grade.
    {"--no-probe-nvdec",         Trial::Secours, "2026-12-31", "docs/auto-par-plan.md"},
    {"--no-shot-cuts",           Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--no-anime-shots",         Trial::Secours, "2026-12-31", "docs/hdr-anime.md"},
    {"--no-effect-highlights",   Trial::Secours, "2026-12-31", "docs/hdr-anime.md"},
    {"--no-hdr-metadata",        Trial::Secours, "2026-12-31", "docs/hdr-anime.md"},
    // Les outils de mesure et de diagnostic.
    {"--hdr-metadata",           Trial::Outil,   "",           "docs/hdr-anime.md"},
    {"--present",                Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--no-vrr",                 Trial::Outil,   "",           "docs/auto-libre.md"},
    {"--one-lane",               Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--profile-dispatches",     Trial::Outil,   "",           "docs/moteurs.md"},
    {"--effect-mask-view",       Trial::Outil,   "",           "docs/hdr-anime.md"},
    {"--smooth-drawings",        Trial::Outil,   "",           "docs/interpolation.md"},
    {"--pause-at",               Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--trt-cache-only",         Trial::Outil,   "",           "docs/moteurs.md"},
};

// Les cases « (test) » du menu, gardées dans play.toml ([experimental]). Leurs options de ligne de commande
// (--gmflow-fast, --packed-warp…) les posent pour une lecture. « Enhance local glows » (effect_glow) est un
// réglage, pas un essai : il n'est pas ici.
inline constexpr TrialOption kTrialSettings[]{
    {"experimental.sharp1_winograd",     Trial::Secours, "2026-12-22", "docs/banc-qualite.md"},
    {"experimental.rife_cuda_direct",    Trial::Essai,   "2026-12-22", "docs/rife-plafonds.md"},
    {"experimental.drba_native_tail",    Trial::Secours, "2026-12-22", "docs/drba-natif.md"},
    {"experimental.packed_warp",         Trial::Essai,   "2026-12-22", "docs/rife-natif.md"},
    {"experimental.pose_field",          Trial::Secours, "2026-12-22", "docs/interpolation.md"},
    {"experimental.gmfss_folded_tail",   Trial::Secours, "2027-01-05", "docs/gmfss-natif.md"},
    {"experimental.gmflow_fast",         Trial::Essai,   "2027-01-05", "docs/gmflow-natif.md"},
    {"experimental.gmfss_direct_splats", Trial::Essai,   "2027-01-05", "docs/gmfss-bilan.md"},
};

// Les variables d'environnement des essais A/B (marque « env: banc », tools/ci/check-no-getenv.sh) : la seule
// entorse à la règle « aucun getenv », tenue au même registre et aux mêmes dates.
inline constexpr TrialOption kTrialEnv[]{
    // SPAN, RIFE et DistilDRBA : décidés à leur migration.
    {"KIRARI_AB_SPAN_GATE_CAT",               Trial::Essai, "2026-12-22", "docs/span-native16.md"},
    {"KIRARI_AB_SPAN_L1_INPUT",               Trial::Essai, "2026-12-22", "docs/span-native16.md"},
    {"KIRARI_AB_SPAN_SHARP1_WINOGRAD",        Trial::Essai, "2026-12-22", "docs/banc-qualite.md"},
    {"KIRARI_AB_RIFE_RESIDENT",               Trial::Essai, "2026-12-22", "docs/rife-natif.md"},
    {"KIRARI_AB_DRBA_NATIVE_TAIL",            Trial::Essai, "2026-12-22", "docs/drba-natif.md"},
    // GMFSS et GMFlow.
    {"KIRARI_AB_GMFLOW_ATTN_PADDING",         Trial::Essai, "2027-01-05", "docs/gmflow-natif.md"},
    {"KIRARI_AB_GMFLOW_ATTN_STRICT_QUARTER",  Trial::Essai, "2027-01-05", "docs/gmflow-natif.md"},
    {"KIRARI_AB_GMFLOW_GLOBAL_PREFETCH",      Trial::Essai, "2027-01-05", "docs/gmflow-natif.md"},
    {"KIRARI_AB_GMFLOW_MLP_COMPACT96",        Trial::Essai, "2027-01-05", "docs/gmflow-natif.md"},
    {"KIRARI_AB_GMFLOW_MLP_PAIRS",            Trial::Essai, "2027-01-05", "docs/gmflow-natif.md"},
    {"KIRARI_AB_GMFLOW_MLP_STRICT64",         Trial::Essai, "2027-01-05", "docs/gmflow-natif.md"},
    {"KIRARI_AB_GMFSS_FEATURE_WIDTH",         Trial::Essai, "2027-01-05", "docs/gmfss-bilan.md"},
    {"KIRARI_AB_GMFSS_FOLDED_TAIL",           Trial::Essai, "2027-01-05", "docs/gmfss-bilan.md"},
    {"KIRARI_AB_GMFSS_GRID_RING",             Trial::Essai, "2027-01-05", "docs/gmfss-bilan.md"},
    {"KIRARI_AB_GMFSS_GRID_TAIL",             Trial::Essai, "2027-01-05", "docs/gmfss-bilan.md"},
    {"KIRARI_AB_GMFSS_JOIN_PHASES",           Trial::Essai, "2027-01-05", "docs/gmfss-bilan.md"},
    {"KIRARI_AB_GMFSS_PACKED_SPLATS",         Trial::Essai, "2027-01-05", "docs/gmfss-bilan.md"},
    {"KIRARI_AB_GMFSS_PLANAR_RING",           Trial::Essai, "2027-01-05", "docs/gmfss-bilan.md"},
    {"KIRARI_AB_GMFSS_SPLAT_CROP",            Trial::Essai, "2027-01-05", "docs/gmfss-bilan.md"},
    {"KIRARI_AB_GMFSS_UP192_GROUPED",         Trial::Essai, "2027-01-05", "docs/gmfss-bilan.md"},
    // La présentation.
    {"KIRARI_AB_GRADED_PQ_PEAK",              Trial::Essai, "2026-12-31", "docs/auto-libre.md"},
    {"KIRARI_AB_SWAP_DEPTH",                  Trial::Essai, "2026-12-31", "docs/auto-libre.md"},
};
// clang-format on

// Vrai pour une option du registre, avec ou sans valeur (« --present=wait »).
inline bool is_trial(std::string_view arg) {
  const std::string_view name = arg.substr(0, arg.find('='));
  return std::ranges::find(kTrialOptions, name, &TrialOption::name) != std::ranges::end(kTrialOptions);
}

}  // namespace kirari::app::play
