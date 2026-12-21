// The trial registry: the command-line options accepted only with --debug, the menu settings marked as
// trials (PlaySettings::experimental and the boxes whose tooltip says "A trial" or "experimental"), the
// KIRARI_AB_ bench variables, the compile-time gates of the chain plan, the switchless paths of the reference
// card and the bits of gpu::BackendInit::trials, each with its kind, its decision date and where it is
// decided. Rule: no trial without a date, a measurement and a decision. tools/ci/check-trial-options.py reads
// these tables and makes the rules fail when a date has passed or when the cited document does not name the
// entry: one then decides (keep as default, keep as fallback, delete) or pushes the date back with a
// justification in the PR. A line whose document says it is not measured yet carries its "Measure:" recipe
// here; each tuned_card or tuned_device call under src/gpu/nvidia names its line ("reserved path: name").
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
  Retenu,   // a switchless path of the reference card, measured and kept as its default: no date, its
            // document holds the measurement (kTrialReservedPaths only)
};

struct TrialOption {
  std::string_view name;  // the option without a value ("--present"), or the play.toml key ("experimental.…")
  Trial kind;
  std::string_view until;  // YYYY-MM-DD, the decision; empty for a tool
  std::string_view where;  // the document that names it, with its measurement or its recipe
};

// A bit of gpu::BackendInit::trials (backend.h, rife_trials.h, gmfss_trials.h). set_by: the registry line
// that turns it on or off; a bit of the reference card (chain/plan/reference_card.h) names its line of
// kTrialReservedPaths.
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
    // RIFE, DistilDRBA and the warp: the former paths of two decided defaults.
    // Measure: --snapshot at the same PTS with and without it, RIFE 4.25 at 1080p, Vulkan and CUDA; deleted at
    // the date unless the image variant shows a fault the motion variant cannot fix.
    {"--rife-image",             Trial::Secours, "2027-01-31", "docs/interpolation.md"},
    // Measure: bench.sh --b="--debug --exact-pose-time" on a CUDA card other than the RTX 4070 Ti, warp time
    // and a --snapshot at the same PTS; deleted at the date without such a card.
    {"--exact-pose-time",        Trial::Secours, "2027-01-31", "docs/interpolation.md"},
    // The ring, the held frames and shot by shot.
    {"--ring-rgb10a2",           Trial::Essai,   "2027-01-15", "docs/ARCHITECTURE.md"},
    {"--no-ring-rgb10a2",        Trial::Essai,   "2027-01-15", "docs/ARCHITECTURE.md"},
    {"--no-skip-held",           Trial::Secours, "2027-01-31", "docs/interpolation.md"},
    {"--shot-plan",              Trial::Essai,   "2027-01-15", "docs/interpolation.md"},
    // The display loop, the clock and presentation.
    // Measure: bench.sh --b="--debug --no-present", frames lost and latency, HDR10 at 165 Hz, RTX 4070 Ti.
    {"--no-present",             Trial::Secours, "2027-01-31", "docs/ARCHITECTURE.md"},
    {"--swap-mode",              Trial::Outil,   "",           "docs/interpolation.md"},
    {"--vrr-margin",             Trial::Outil,   "",           "docs/interpolation.md"},
    // The pre-analysis and the grade.
    // Measure: the pre-analysis time with NVDEC and with --no-probe-nvdec on the test clip of [.shot_nvdec],
    // read in the log ("shots: ... analysed in").
    {"--no-probe-nvdec",         Trial::Secours, "2027-01-31", "docs/interpolation.md"},
    // Measure: by eye on the cut clips of tools/bench/clips.toml, --snapshot with and without it, SDR output.
    {"--no-anime-shots",         Trial::Secours, "2027-01-31", "docs/anime-hdr.md"},
    // Measure: HDR10 captures with and without it under KDE and Windows 11, on a 1,000-nit display.
    {"--no-hdr-metadata",        Trial::Secours, "2027-01-31", "docs/anime-hdr.md"},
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
    // Measure: ABBA on a Radeon 860M, bench.sh --b="--debug --vk-weights-columns", Vulkan, SPAN; deleted at the
    // date without that card.
    {"--vk-weights-columns",     Trial::Essai,   "2027-01-31", "docs/engines.md"},
};

// The menu's trial settings, by their play.toml key: the "(test)" boxes ([experimental]) and the settings
// whose model comment or tooltip calls them a trial or experimental. A command-line option can set one for
// one playback.
inline constexpr TrialOption kTrialSettings[]{
    // Measure: the ABBA of KIRARI_AB_SPAN_SHARP1_WINOGRAD below, which turns off the same path.
    {"experimental.sharp1_winograd",     Trial::Secours, "2027-01-22", "docs/engines.md"},
    // Measure: bench.sh on a long pan, off then on (its quality is measured, docs/interpolation.md).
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
    // Measure: --b-env="KIRARI_AB_SPAN_DIRECT_GATE_CAT=1", SPAN Balanced (b8f64) without the vertical
    // Winograd (another card than the RTX 4070 Ti, or KIRARI_AB_SPAN_GATE_CAT=0 on it).
    {"KIRARI_AB_SPAN_DIRECT_GATE_CAT",        Trial::Essai, "2027-01-22", "docs/engines.md"},
    // Measure: --b-env="KIRARI_AB_SPAN_L1_INPUT=0", SPAN Balanced (b8f64).
    {"KIRARI_AB_SPAN_L1_INPUT",               Trial::Secours, "2027-01-22", "docs/engines.md"},
    // Measure: --b-env="KIRARI_AB_SPAN_SHARP1_WINOGRAD=0", SPAN Sharp1 Performance (b5f48).
    {"KIRARI_AB_SPAN_SHARP1_WINOGRAD",        Trial::Secours, "2027-01-22", "docs/engines.md"},
    // CUDA RIFE without a preset: tuned on the bench, same bits as the reference shape (nets/rife/engine.cpp).
    // Measure: bench.sh with and without it on a 1920 × 800 clip, RIFE 4.25, nsys "fused RIFE engine" and the
    // load time in the log.
    {"KIRARI_AB_RIFE_TUNE",                   Trial::Essai, "2027-01-31", "docs/engines.md"},
    // Measure: nsys at x6 with and without KIRARI_AB_WARP_PAN_ONCE=1, the warp range, time per pair.
    {"KIRARI_AB_WARP_PAN_ONCE",               Trial::Essai, "2027-01-31", "docs/engines.md"},
    // Measure: ABBA of its cost with --b-env="KIRARI_AB_ORDERED_REDUCTIONS=1", and two playbacks of the same
    // clip bit-identical with it (--snapshot at the same PTS).
    {"KIRARI_AB_ORDERED_REDUCTIONS",          Trial::Essai, "2027-01-31", "docs/engines.md"},
    // CUDA TemporalFix: the sums of its convolutions, "f16" or "mixed" instead of the default f32, to measure
    // the quality each costs against the Vulkan reference and the time it saves (docs/temporalfix.md).
    {"KIRARI_AB_TFIX_SUMS",                   Trial::Essai, "2027-01-31", "docs/temporalfix.md"},
    // Vulkan: float16 sums of the packed direct path flushed every 16, 32 or 64 channels (device/profile.h).
    // Measure: ABBA and the strict gate on an RX 6500 XT; deleted at the date without that card.
    {"KIRARI_AB_VK_F16P_FLUSH",               Trial::Essai, "2027-01-31", "docs/engines.md"},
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
    // Measure: nsys with and without KIRARI_AB_GMFLOW_ATTN_PADDING=0, GMFSS alone at 1080p, the GMFlow range.
    {"KIRARI_AB_GMFLOW_ATTN_PADDING",         Trial::Secours, "2027-02-05", "docs/engines.md"},
    // Measure: nsys with and without KIRARI_AB_GMFSS_GRID_TAIL=0, GMFSS alone at 1080p, the GridNet range.
    {"KIRARI_AB_GMFSS_GRID_TAIL",             Trial::Secours, "2027-02-05", "docs/engines.md"},
    // Measure: the GMFSS cross parity ([gmfss], ctest -L parity) with KIRARI_AB_GMFSS_PACKED_SPLATS=1 (the order of
    // the sums), then made the default or deleted.
    {"KIRARI_AB_GMFSS_PACKED_SPLATS",         Trial::Essai, "2027-02-05", "docs/engines.md"},
    // Presentation.
    // Measure: ABBA of the display losses in HDR10, --b-env="KIRARI_AB_GRADE_QUEUE_WAIT=1".
    {"KIRARI_AB_GRADE_QUEUE_WAIT",            Trial::Secours, "2027-01-31", "docs/anime-hdr.md"},
    // Measure: the ABBA on current main the document asks for, depth 2 against 3, skips and latency.
    {"KIRARI_AB_SWAP_DEPTH",                  Trial::Essai, "2027-01-31", "docs/interpolation.md"},
};

// The compile-time gates of the chain plan (auto_config.h): a path built and tested, kept out of Auto until
// its bench has spoken.
inline constexpr TrialOption kTrialConstants[]{
    {"kDistilDrbaInAuto",                     Trial::Essai, "2027-01-31", "docs/interpolation.md"},
    {"kLightSpanInAuto",                      Trial::Essai, "2027-01-31", "docs/engines.md"},
    {"kAnime4kInAuto",                        Trial::Essai, "2027-01-31", "docs/anime4k.md"},
};

// The kernel choices reserved to the reference card (tuned_card, tuned_device: gpu/nvidia/card_rules.h) that
// have no switch: the comparison takes a build without them, through tools/bench/pr_bench.sh (frames and nsys
// time against the branch that keeps them), on the RTX 4070 Ti at 1080p. Kept if faster, deleted otherwise;
// Retenu: already measured and kept.
inline constexpr TrialOption kTrialReservedPaths[]{
    // RIFE layer shapes of the RTX 4070 Ti at 1920 × 1088 (nets/rife/engine.cpp). Measure: pr_bench.sh on a
    // branch where native_preset returns nothing, RIFE 4.25 and 4.22 lite, 1080p, nsys "fused RIFE engine".
    {"native_preset",                         Trial::Secours, "2027-01-31", "docs/engines.md"},
    // The RGB read of the compact RIFE encoder by mma m16n8k8 on sm 8.9 (kernels/conv/pick.cu). Measure:
    // pr_bench.sh on a branch without it, RIFE 4.22 lite, 1080p, nsys "fused RIFE engine".
    {"mma_rgb_k8",                            Trial::Secours, "2027-01-31", "docs/engines.md"},
    // RIFE's glue, finish and resident shapes (nets/rife/net.cu). Measure: pr_bench.sh on a branch where
    // tuned_ stays false, RIFE 4.25 and 4.22 lite, nsys "fused RIFE engine".
    {"rife_glue",                             Trial::Secours, "2027-02-28", "docs/engines.md"},
    // The compact 4K cubic warp (kernels/warp/warp_ops.cpp, gpu::kTrialPackedWarp).
    {"packed_warp",                           Trial::Retenu,  "",           "docs/engines.md"},
    // SPAN's vertical Winograd at 1080p (nets/span/backend.cpp). Measure: pr_bench.sh on a branch without it,
    // SPAN Balanced (b8f64) and Sharp1 (b5f48), nsys SPAN range.
    {"span_vertical_winograd",                Trial::Secours, "2027-02-28", "docs/engines.md"},
    // The 64-channel gate cache outside the vertical Winograd (nets/span/native16.cu). Measure: pr_bench.sh
    // on a branch without it, SPAN Balanced (b8f64), nsys SPAN range.
    {"span_gate_cache",                       Trial::Secours, "2027-02-28", "docs/engines.md"},
    // The b5f48 direct ReLU stores and compact second convolution (nets/span/native16.cu), and the direct
    // ReLU of Balanced in Standard precision (nets/span/engine.cpp). Measure: pr_bench.sh on a branch without
    // them, SPAN Sharp1 (b5f48) and Balanced, nsys SPAN range.
    {"span_direct_relu",                      Trial::Secours, "2027-02-28", "docs/engines.md"},
    // The DistilDRBA kernels dedicated to 1920 × 1088 (nets/drba/backend.cpp): hot and cold glue, interleaved
    // B0 → B1 glue, shared finish tile. Measure: pr_bench.sh on a branch without them, DistilDRBA at 1080p,
    // nsys "fused DistilDRBA".
    {"drba_dedicated_glue",                   Trial::Secours, "2027-02-28", "docs/engines.md"},
    // DistilDRBA's coarse blocks (nets/drba/coarse.cu). Measure: as drba_dedicated_glue.
    {"drba_coarse_blocks",                    Trial::Secours, "2027-02-28", "docs/engines.md"},
    // DistilDRBA's narrow tail grid (nets/drba/tail.cu). Measure: as drba_dedicated_glue.
    {"drba_tail_grid",                        Trial::Secours, "2027-02-28", "docs/engines.md"},
    // Fast GMFlow, f16 sums at the quarter (nets/gmflow/pair_flow_net.cpp).
    {"gmflow_fast",                           Trial::Retenu,  "",           "docs/engines.md"},
    // GMFlow's paired MLP, two hidden slices per pass (nets/gmflow/mlp_net.cu).
    {"gmflow_mlp_pairs",                      Trial::Retenu,  "",           "docs/engines.md"},
    // FeatureNet tiles of 32 then 64 channels (nets/gmfss/conv_plan.cu).
    {"gmfss_feature_width",                   Trial::Retenu,  "",           "docs/engines.md"},
    // GridNet's tile masks at 960 × 576 (nets/gmfss/conv_plan.cu). Measure: pr_bench.sh on a branch without
    // them, GMFSS alone at 1080p, nsys GridNet range.
    {"gmfss_grid_masks",                      Trial::Secours, "2027-02-28", "docs/engines.md"},
    // The splats written straight into the native GridNet's input (nets/gmfss/backend_fused.cpp,
    // gpu::kTrialGmfssDirectSplats). Measure: as gmfss_grid_masks, splats and fusion range.
    {"gmfss_direct_splats",                   Trial::Secours, "2027-02-28", "docs/engines.md"},
    // The indexed splats (nets/gmfss/backend.cpp). Measure: as gmfss_grid_masks, splats and fusion range.
    {"gmfss_indexed_splats",                  Trial::Secours, "2027-02-28", "docs/engines.md"},
    // The tiled unpack of the pair's outputs (nets/gmfss/pair_native_net.cu). Measure: as gmfss_grid_masks,
    // the pair range.
    {"gmfss_tiled_unpack",                    Trial::Secours, "2027-02-28", "docs/engines.md"},
};

// The bits of gpu::BackendInit::trials, set by chain_backend_init (player_engines.cpp): each one is governed by
// a line of the tables above. The pose field is the default under RIFE since its measurement
// (docs/interpolation.md); --exact-pose-time turns it off.
inline constexpr TrialBit kTrialBits[]{
    {"kPoseField",               "--exact-pose-time",        "docs/interpolation.md"},
    {"kTrialPackedWarp",         "packed_warp",              "docs/engines.md"},
    {"kTrialGmfssDirectSplats",  "gmfss_direct_splats",      "docs/engines.md"},
    {"kDisableSharp1Winograd",   "experimental.sharp1_winograd", "docs/engines.md"},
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
