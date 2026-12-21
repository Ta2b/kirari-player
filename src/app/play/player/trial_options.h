// The trial registry: the command-line options accepted only with --debug, the menu settings marked as
// trials (PlaySettings::experimental and the boxes whose tooltip says "A trial" or "experimental"), the
// KIRARI_AB_ bench variables, the compile-time gates of the chain plan, the switchless paths of the reference
// card and the bits of gpu::BackendInit::trials, each with its kind, its decision date and where it is
// decided. Rule: no trial without a date, a measurement and a decision. tools/ci/check-trial-options.py reads
// these tables and makes the rules fail when a date has passed or when the cited document does not name the
// entry: one then decides (keep as default, keep as fallback, delete) or pushes the date back with a
// justification in the PR.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string_view>

namespace kirari::app::play {

enum class Trial : std::uint8_t {
  Essai,    // a toggle to judge, off by default: default, fallback or deletion at the given date
  Secours,  // the old path of a default (the new path is on), to compare or fall back; deleted at the date
            // unless measured
  Outil,    // a measurement or diagnostic aid, without a date; does not change the default
};

struct TrialOption {
  std::string_view name;  // the option without a value ("--present"), or the play.toml key ("experimental.…")
  Trial kind;
  std::string_view until;  // YYYY-MM-DD, the decision; empty for a tool
  std::string_view where;  // the document that names it, with its measurement or its recipe
};

// A bit of gpu::BackendInit::trials (backend.h, rife_trials.h, gmfss_trials.h). set_by: the registry line
// that turns it on or off, or "reference card" (chain/plan/reference_card.h).
struct TrialBit {
  std::string_view name;  // the constant
  std::string_view set_by;
  std::string_view where;  // the document that names it
};

// --- The registry ---

// clang-format off
inline constexpr TrialOption kTrialOptions[]{
    // SPAN.
    {"--span-tiles-check",       Trial::Outil,   "",           "docs/engines.md"},
    // RIFE, DistilDRBA and the warp.
    {"--rife-image",             Trial::Outil,   "",           "docs/interpolation.md"},
    {"--exact-pose-time",        Trial::Outil,   "",           "docs/interpolation.md"},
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
    // The export.
    {"--export-vulkan-frames",   Trial::Essai,   "2027-02-28", "docs/ARCHITECTURE.md"},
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
    // Measure: bench.sh --a="--debug --vk-no-matrix" --b="--debug --vk-no-matrix --vk-int8-dot4", Vulkan, SPAN
    // Performance, 1080p, RTX 4070 Ti.
    {"--vk-int8-dot4",           Trial::Essai,   "2027-01-22", "docs/engines.md"},
    {"--vk-coopmat-m8",          Trial::Essai,   "2027-03-31", "docs/engines.md"},
    {"--vk-weights-columns",     Trial::Essai,   "2026-12-31", "docs/engines.md"},
};

// The menu's trial settings, by their play.toml key: the "(test)" boxes ([experimental]) and the settings
// whose model comment or tooltip calls them a trial or experimental. A command-line option can set one for
// one playback.
inline constexpr TrialOption kTrialSettings[]{
    // Measure: the ABBA of KIRARI_AB_SPAN_SHARP1_WINOGRAD below, which turns off the same path.
    {"experimental.sharp1_winograd",     Trial::Secours, "2027-01-22", "docs/engines.md"},
    {"interpolation.lighter_fast_pairs", Trial::Essai,   "2027-01-31", "docs/interpolation.md"},
    {"interpolation.fewer_fast_passes",  Trial::Essai,   "2027-01-31", "docs/interpolation.md"},
    {"hdr.bright_lights",                Trial::Essai,   "2027-01-31", "docs/anime-hdr.md"},
};

// The environment variables of the A/B trials ("env: bench" marker, tools/ci/check-no-getenv.sh): the only
// exception to the "no getenv" rule, held in the same registry and to the same dates.
inline constexpr TrialOption kTrialEnv[]{
    // A Secours line keeps a default path on and gives its former path back with "=0"; an Essai stays off
    // unless set. SPAN: measured with tools/bench/bench.sh --b-env="<variable>=0", CUDA, 1080p source,
    // RTX 4070 Ti.
    // Measure: --b-env="KIRARI_AB_SPAN_GATE_CAT=0", once on SPAN Balanced (b8f64), once on Sharp1 (b5f48).
    {"KIRARI_AB_SPAN_GATE_CAT",               Trial::Secours, "2027-01-22", "docs/engines.md"},
    // Measure: --b-env="KIRARI_AB_SPAN_L1_INPUT=0", SPAN Balanced (b8f64).
    {"KIRARI_AB_SPAN_L1_INPUT",               Trial::Secours, "2027-01-22", "docs/engines.md"},
    // Measure: --b-env="KIRARI_AB_SPAN_SHARP1_WINOGRAD=0", SPAN Sharp1 Performance (b5f48).
    {"KIRARI_AB_SPAN_SHARP1_WINOGRAD",        Trial::Secours, "2027-01-22", "docs/engines.md"},
    // CUDA RIFE without a preset: tuned on the bench, same bits as the reference shape (nets/rife/engine.cpp).
    {"KIRARI_AB_RIFE_TUNE",                   Trial::Essai, "2027-01-31", "docs/engines.md"},
    {"KIRARI_AB_WARP_PAN_ONCE",               Trial::Essai, "2026-12-31", "docs/engines.md"},
    {"KIRARI_AB_ORDERED_REDUCTIONS",          Trial::Essai, "2026-12-31", "docs/engines.md"},
    // CUDA TemporalFix: the sums of its convolutions, "mixed" or "f32" instead of f16, to measure the quality
    // f16 costs against the Vulkan reference and the time each option takes (docs/temporalfix.md).
    {"KIRARI_AB_TFIX_SUMS",                   Trial::Essai, "2027-01-31", "docs/temporalfix.md"},
    // Vulkan: float16 sums of the packed direct path flushed every 16, 32 or 64 channels (device/profile.h).
    {"KIRARI_AB_VK_F16P_FLUSH",               Trial::Essai, "2026-12-31", "docs/engines.md"},
    // Vulkan: GMFSS splat by native atomic float addition (VK_EXT_shader_atomic_float, gmfss_splat.comp).
    {"KIRARI_AB_VK_ATOMIC_FLOAT",             Trial::Essai, "2027-01-31", "docs/engines.md"},
    // Vulkan: Conv as float16 products in pairs with a float sum (v_dot2_f32_f16, net/program.h,
    // Target::f16_dot2), by default under RADV; 0 turns it off (fallback, ABBA), 1 forces it in GLSL under
    // the AMD driver (trial to measure on a Radeon 860M).
    {"KIRARI_AB_VK_F16_DOT2",                 Trial::Secours, "2027-01-31", "docs/engines.md"},
    // Vulkan: compiler statistics per pipeline (registers, scratch memory), a diagnostic
    // (compute/context_create.cpp, tools/vk/isa_audit.py).
    {"KIRARI_AB_VK_PIPELINE_STATS",           Trial::Outil, "",           "docs/engines.md"},
    // GMFSS and GMFlow.
    {"KIRARI_AB_GMFLOW_ATTN_PADDING",         Trial::Secours, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_ATTN_STRICT_QUARTER",  Trial::Secours, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_GLOBAL_PREFETCH",      Trial::Secours, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_MLP_COMPACT96",        Trial::Secours, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_MLP_PAIRS",            Trial::Secours, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFLOW_MLP_STRICT64",         Trial::Secours, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFSS_FEATURE_WIDTH",         Trial::Secours, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFSS_GRID_TAIL",             Trial::Secours, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFSS_PACKED_SPLATS",         Trial::Essai, "2027-01-05", "docs/engines.md"},
    {"KIRARI_AB_GMFSS_SPLAT_CROP",            Trial::Essai, "2027-01-05", "docs/engines.md"},
    // Presentation.
    {"KIRARI_AB_GRADE_QUEUE_WAIT",            Trial::Secours, "2026-12-31", "docs/anime-hdr.md"},
    {"KIRARI_AB_SWAP_DEPTH",                  Trial::Essai, "2026-12-31", "docs/interpolation.md"},
};

// The compile-time gates of the chain plan (auto_config.h): a path built and tested, kept out of Auto until
// its bench has spoken.
inline constexpr TrialOption kTrialConstants[]{
    {"kDistilDrbaInAuto",                     Trial::Essai, "2027-01-31", "docs/interpolation.md"},
    {"kLightSpanInAuto",                      Trial::Essai, "2027-01-31", "docs/engines.md"},
    {"kAnime4kInAuto",                        Trial::Essai, "2027-01-31", "docs/anime4k.md"},
};

// The kernel choices reserved to the reference card that have no switch: the comparison takes a build without
// them, through tools/bench/pr_bench.sh (frames and nsys time against the branch that keeps them).
inline constexpr TrialOption kTrialReservedPaths[]{
    // RIFE layer shapes of the RTX 4070 Ti at 1920 × 1088 (nets/rife/engine.cpp). Measure: pr_bench.sh on a
    // branch where native_preset returns nothing, RIFE 4.25 and 4.22 lite, 1080p, nsys "fused RIFE engine".
    {"native_preset",                         Trial::Secours, "2027-01-31", "docs/engines.md"},
    // The RGB read of the compact RIFE encoder by mma m16n8k8 on sm 8.9 (kernels/conv/pick.cu). Measure:
    // pr_bench.sh on a branch without it, RIFE 4.22 lite, 1080p, nsys "fused RIFE engine".
    {"mma_rgb_k8",                            Trial::Secours, "2027-01-31", "docs/engines.md"},
};

// The trial bits of gpu::BackendInit::trials, set by chain_backend_init (player_engines.cpp): each one is
// governed by a line of the tables above, or reserved to the reference card. The pose field is the default
// under RIFE since its measurement (docs/interpolation.md); --exact-pose-time turns it off.
inline constexpr TrialBit kTrialBits[]{
    {"kTrialPoseField",          "--exact-pose-time",        "docs/interpolation.md"},
    {"kTrialPackedWarp",         "reference card",           "docs/engines.md"},
    {"kTrialGmfssDirectSplats",  "reference card",           "docs/engines.md"},
    {"kTrialGmfssFeatureReuse",  "--no-gmfss-feature-reuse", "docs/engines.md"},
    {"kTrialVkNoMatrix",         "--vk-no-matrix",           "docs/engines.md"},
    {"kTrialVkAutotune",         "--vk-autotune",            "docs/engines.md"},
    {"kTrialVkInt8Dot4",         "--vk-int8-dot4",           "docs/engines.md"},
    {"kTrialVkCoopmatM8",        "--vk-coopmat-m8",          "docs/engines.md"},
    {"kTrialVkWeightsColumns",   "--vk-weights-columns",     "docs/engines.md"},
};
// clang-format on

// True for an option of the registry, with or without a value ("--present=wait").
inline bool is_trial(std::string_view arg) {
  const std::string_view name = arg.substr(0, arg.find('='));
  return std::ranges::find(kTrialOptions, name, &TrialOption::name) != std::ranges::end(kTrialOptions);
}

}  // namespace kirari::app::play
