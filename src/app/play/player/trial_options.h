// The trial registry: the command-line options accepted only with --debug, the menu's "(test)" boxes
// (PlaySettings::experimental) and the KIRARI_AB_ bench variables, each with its kind, its decision date and
// where it is decided. Rule: no trial without a date, a measurement and a decision.
// tools/ci/check-trial-options.py reads these tables and makes the rules fail when a date has passed: one
// then decides (keep as default, keep as fallback, delete) or pushes the date back with a justification in
// the PR.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string_view>

namespace kirari::app::play {

enum class Trial : std::uint8_t {
  Essai,    // a toggle to judge: default, fallback or deletion at the given date
  Secours,  // the old path of a default, to compare or fall back; deleted at the date unless measured
  Outil,    // a measurement or diagnostic aid, without a date; does not change the default
};

struct TrialOption {
  std::string_view name;  // the option without a value ("--present"), or the play.toml key ("experimental.…")
  Trial kind;
  std::string_view until;  // YYYY-MM-DD, the decision; empty for a tool
  std::string_view where;  // the document or the work that decides
};

// --- The registry ---

// clang-format off
inline constexpr TrialOption kTrialOptions[]{
    // SPAN.
    {"--span-tiles-check",       Trial::Outil,   "",           "docs/engines.md"},
    // RIFE, DistilDRBA and the warp.
    {"--rife-image",             Trial::Outil,   "",           "docs/interpolation.md"},
    // GMFSS and GMFlow.
    {"--no-gmfss-feature-reuse", Trial::Secours, "2027-01-05", "docs/engines.md"},
    // The ring, the held frames and shot by shot.
    {"--ring-rgb10a2",           Trial::Essai,   "2027-01-15", "docs/ARCHITECTURE.md"},
    {"--no-ring-rgb10a2",        Trial::Essai,   "2027-01-15", "docs/ARCHITECTURE.md"},
    {"--no-skip-held",           Trial::Secours, "2027-01-31", "docs/interpolation.md"},
    {"--shot-plan",              Trial::Essai,   "2027-01-15", "docs/interpolation.md"},
    // The display loop, the clock and presentation.
    {"--no-present",             Trial::Secours, "2026-12-31", "docs/ARCHITECTURE.md"},
    {"--display-loss-pressure",  Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--swap-mode",              Trial::Outil,   "",           "docs/interpolation.md"},
    {"--vrr-margin",             Trial::Outil,   "",           "docs/interpolation.md"},
    // The pre-analysis and the grade.
    {"--no-probe-nvdec",         Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--no-shot-cuts",           Trial::Secours, "2026-12-31", "docs/interpolation.md"},
    {"--no-anime-shots",         Trial::Secours, "2026-12-31", "docs/anime-hdr.md"},
    {"--no-hdr-metadata",        Trial::Secours, "2026-12-31", "docs/anime-hdr.md"},
    {"--no-emitters",            Trial::Secours, "2027-01-31", "docs/anime-hdr.md"},
    // The measurement and diagnostic tools.
    {"--emitters-mask",          Trial::Outil,   "",           "docs/anime-hdr.md"},
    {"--hdr-metadata",           Trial::Outil,   "",           "docs/anime-hdr.md"},
    {"--present",                Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--no-vrr",                 Trial::Outil,   "",           "docs/interpolation.md"},
    {"--one-lane",               Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--profile-dispatches",     Trial::Outil,   "",           "docs/engines.md"},
    {"--smooth-drawings",        Trial::Outil,   "",           "docs/interpolation.md"},
    {"--pause-at",               Trial::Outil,   "",           "docs/ARCHITECTURE.md"},
    {"--vk-no-matrix",           Trial::Outil,   "",           "docs/engines.md"},
    {"--vk-autotune",            Trial::Outil,   "",           "docs/engines.md"},
    {"--vk-int8-dot4",           Trial::Essai,   "2026-12-22", "docs/engines.md"},
    {"--vk-coopmat-m8",          Trial::Essai,   "2027-03-31", "docs/engines.md"},
    {"--vk-weights-columns",     Trial::Essai,   "2026-12-31", "docs/engines.md"},
};

// The menu's "(test)" boxes, kept in play.toml ([experimental]). A command-line option can set one for one
// playback.
inline constexpr TrialOption kTrialSettings[]{
    {"experimental.sharp1_winograd",     Trial::Secours, "2026-12-22", "docs/engines.md"},
};

// The environment variables of the A/B trials ("env: bench" marker, tools/ci/check-no-getenv.sh): the only
// exception to the "no getenv" rule, held in the same registry and to the same dates.
inline constexpr TrialOption kTrialEnv[]{
    // SPAN, RIFE and DistilDRBA: decided at their migration.
    {"KIRARI_AB_SPAN_GATE_CAT",               Trial::Essai, "2026-12-22", "docs/engines.md"},
    {"KIRARI_AB_SPAN_L1_INPUT",               Trial::Essai, "2026-12-22", "docs/engines.md"},
    {"KIRARI_AB_SPAN_SHARP1_WINOGRAD",        Trial::Essai, "2026-12-22", "docs/engines.md"},
    {"KIRARI_AB_RIFE_RESIDENT",               Trial::Essai, "2026-12-22", "docs/engines.md"},
    // CUDA RIFE without a preset: tuned on the bench, same bits as the reference shape (nets/rife/engine.cpp).
    {"KIRARI_AB_RIFE_TUNE",                   Trial::Essai, "2027-01-31", "docs/engines.md"},
    {"KIRARI_AB_WARP_PAN_ONCE",               Trial::Essai, "2026-12-31", "docs/engines.md"},
    {"KIRARI_AB_ORDERED_REDUCTIONS",          Trial::Essai, "2026-12-31", "docs/engines.md"},
    // Vulkan: float16 sums of the packed direct path flushed every 16, 32 or 64 channels (device/profile.h).
    {"KIRARI_AB_VK_F16P_FLUSH",               Trial::Essai, "2026-12-31", "docs/engines.md"},
    // Vulkan: GMFSS splat by native atomic float addition (VK_EXT_shader_atomic_float, gmfss_splat.comp).
    {"KIRARI_AB_VK_ATOMIC_FLOAT",             Trial::Essai, "2027-01-31", "docs/engines.md"},
    // Vulkan: Conv as float16 products in pairs with a float sum (v_dot2_f32_f16, net/program.h,
    // Target::f16_dot2), by default under RADV; 0 turns it off (fallback, ABBA), 1 forces it in GLSL under
    // the AMD driver (trial to measure on a Radeon 860M).
    {"KIRARI_AB_VK_F16_DOT2",                 Trial::Essai, "2027-01-31", "docs/engines.md"},
    // Vulkan: compiler statistics per pipeline (registers, scratch memory), a diagnostic
    // (compute/context_create.cpp, tools/vk/isa_audit.py).
    {"KIRARI_AB_VK_PIPELINE_STATS",           Trial::Outil, "",           "docs/engines.md"},
    // GMFSS and GMFlow.
    {"KIRARI_AB_GMFLOW_ATTN_PADDING",         Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_ATTN_STRICT_QUARTER",  Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_GLOBAL_PREFETCH",      Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_MLP_COMPACT96",        Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_MLP_PAIRS",            Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_MLP_STRICT64",         Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFSS_FEATURE_WIDTH",         Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFSS_GRID_TAIL",             Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFSS_PACKED_SPLATS",         Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFSS_SPLAT_CROP",            Trial::Essai, "2027-01-05", "docs/engines.md"},
    // Presentation.
    {"KIRARI_AB_GRADE_QUEUE_WAIT",            Trial::Essai, "2026-12-31", "docs/interpolation.md"},
    {"KIRARI_AB_SWAP_DEPTH",                  Trial::Essai, "2026-12-31", "docs/interpolation.md"},
};
// clang-format on

// True for an option of the registry, with or without a value ("--present=wait").
inline bool is_trial(std::string_view arg) {
  const std::string_view name = arg.substr(0, arg.find('='));
  return std::ranges::find(kTrialOptions, name, &TrialOption::name) != std::ranges::end(kTrialOptions);
}

}  // namespace kirari::app::play
