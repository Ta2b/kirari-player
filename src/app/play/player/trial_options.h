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
  Candidate,  // a toggle to judge, off by default: default, fallback or deletion at the given date
  Fallback,   // the old path of a default (the new path is on), to compare or fall back; deleted at the date
              // unless measured
  Tool,       // a measurement or diagnostic aid, without a date; does not change the default
};

struct TrialOption {
  std::string_view name;  // the option without a value ("--present"), or the play.toml key ("experimental.…")
  Trial kind;
  std::string_view until;  // YYYY-MM-DD, the decision; empty for a tool
  std::string_view where;  // the document that names it, with its measurement or its recipe
};

// A bit of gpu::BackendInit::trials (backend.h). set_by: the registry line that turns it on or
// off.
struct TrialBit {
  std::string_view name;  // the constant
  std::string_view set_by;
  std::string_view where;  // the document that names it
};

// --- The registry ---

// clang-format off
inline constexpr TrialOption kTrialOptions[]{
    // SPAN.
    {"--span-tiles-check",       Trial::Tool,      "",           "docs/engines.md"},
    // RIFE: the former path of a decided default.
    // Measure: --snapshot at the same PTS with and without it, RIFE 4.25 at 1080p, Vulkan and CUDA; deleted at
    // the date unless the image variant shows a fault the motion variant cannot fix.
    {"--rife-image",             Trial::Fallback,  "2027-01-31", "docs/interpolation.md"},
    // GMFSS: the parallel lanes, a former default.
    // Measure: bench.sh --b="--debug --gmfss-lanes", GMFSS ×2 at 1080 lines on an RTX 4070 Ti, Windows and
    // Linux; deleted at the date with gpu/lanes.h, unless they give more images there.
    {"--gmfss-lanes",            Trial::Fallback,  "2027-01-31", "docs/engines.md"},
    // The ring, the held frames and shot by shot.
    {"--ring-rgb10a2",           Trial::Candidate, "2027-02-15", "docs/ARCHITECTURE.md"},
    {"--no-ring-rgb10a2",        Trial::Candidate, "2027-02-15", "docs/ARCHITECTURE.md"},
    {"--no-skip-held",           Trial::Fallback,  "2027-01-31", "docs/interpolation.md"},
    {"--shot-plan",              Trial::Candidate, "2027-02-15", "docs/interpolation.md"},
    // The display loop, the clock and presentation.
    // Measure: bench.sh --b="--debug --no-present", frames lost and latency, HDR10 at 165 Hz, RTX 4070 Ti.
    {"--no-present",             Trial::Fallback,  "2027-01-31", "docs/ARCHITECTURE.md"},
    {"--swap-mode",              Trial::Tool,      "",           "docs/interpolation.md"},
    {"--vrr-margin",             Trial::Tool,      "",           "docs/interpolation.md"},
    // The pre-analysis and the grade.
    // Measure: the pre-analysis time with NVDEC and with --no-probe-nvdec on the test clip of [.shot_nvdec],
    // read in the log ("shots: ... analysed in").
    {"--no-probe-nvdec",         Trial::Fallback,  "2027-01-31", "docs/interpolation.md"},
    // Measure: by eye on the cut clips of tools/bench/clips.toml, --snapshot with and without it, SDR output.
    {"--no-anime-shots",         Trial::Fallback,  "2027-01-31", "docs/anime-hdr.md"},
    // Measure: HDR10 captures with and without it under KDE and Windows 11, on a 1,000-nit display.
    {"--no-hdr-metadata",        Trial::Fallback,  "2027-01-31", "docs/anime-hdr.md"},
    {"--no-emitters",            Trial::Fallback,  "2027-01-31", "docs/anime-hdr.md"},
    // The export.
    {"--export-vulkan-frames",   Trial::Candidate, "2027-02-28", "docs/ARCHITECTURE.md"},
    // The measurement and diagnostic tools.
    {"--emitters-mask",          Trial::Tool,      "",           "docs/anime-hdr.md"},
    {"--hdr-metadata",           Trial::Tool,      "",           "docs/anime-hdr.md"},
    {"--present",                Trial::Tool,      "",           "docs/ARCHITECTURE.md"},
    {"--no-vrr",                 Trial::Tool,      "",           "docs/interpolation.md"},
    {"--profile-dispatches",     Trial::Tool,      "",           "docs/engines.md"},
    {"--smooth-drawings",        Trial::Tool,      "",           "docs/interpolation.md"},
    {"--pause-at",               Trial::Tool,      "",           "docs/ARCHITECTURE.md"},
    {"--vk-no-matrix",           Trial::Tool,      "",           "docs/engines.md"},
    {"--vk-autotune",            Trial::Tool,      "",           "docs/engines.md"},
    // Measure: ABBA on a Radeon 860M, bench.sh --b="--debug --vk-weights-columns", Vulkan, SPAN; deleted at the
    // date without that card.
    {"--vk-weights-columns",     Trial::Candidate, "2027-01-31", "docs/engines.md"},
};

// The menu's trial settings, by their play.toml key: the "(test)" boxes ([experimental]) and the settings
// whose model comment or tooltip calls them a trial or experimental. A command-line option can set one for
// one playback.
inline constexpr TrialOption kTrialSettings[]{
    // Decided with the vertical Winograd (span_vertical_winograd below), which it turns off for Sharp1.
    {"experimental.sharp1_winograd",     Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // Measure: bench.sh on a long pan, off then on (its quality is measured, docs/interpolation.md).
    {"interpolation.fewer_fast_passes",  Trial::Candidate, "2027-01-31", "docs/interpolation.md"},
    // Its other versions, AnimeRun and NeuFlow v2: each beside Fortuna Union, or in its place, or deleted.
    // Measure: by eye, in playback at the display's rate, the versions on the same scenes.
    {"interpolation.gmfss_version",      Trial::Candidate, "2027-02-28", "docs/interpolation.md"},
    {"hdr.bright_lights",                Trial::Candidate, "2027-01-31", "docs/anime-hdr.md"},
};

// The environment variables of the A/B trials ("env: bench" marker, tools/ci/check-no-getenv.sh): the only
// exception to the "no getenv" rule, held in the same registry and to the same dates.
inline constexpr TrialOption kTrialEnv[]{
    // A Fallback line keeps a default path on and gives its former path back with "=0"; a Candidate stays off
    // unless set. SPAN: they only change the vertical and direct kernels, tried where the resident Winograd
    // (nets/span/resident.cu) is not kept. Decided with the vertical Winograd (span_vertical_winograd below).
    {"KIRARI_AB_SPAN_GATE_CAT",               Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    {"KIRARI_AB_SPAN_DIRECT_GATE_CAT",        Trial::Candidate, "2027-02-28", "docs/engines.md"},
    {"KIRARI_AB_SPAN_L1_INPUT",               Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    {"KIRARI_AB_SPAN_SHARP1_WINOGRAD",        Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // Measure: ABBA of its cost with --b-env="KIRARI_AB_ORDERED_REDUCTIONS=1", and two playbacks of the same
    // clip bit-identical with it (--snapshot at the same PTS).
    {"KIRARI_AB_ORDERED_REDUCTIONS",          Trial::Candidate, "2027-01-31", "docs/engines.md"},
    // Vulkan: float16 sums of the packed direct path flushed every 16, 32 or 64 channels (device/profile.h).
    // Measure: ABBA and the strict gate on an RX 6500 XT; deleted at the date without that card.
    {"KIRARI_AB_VK_F16P_FLUSH",               Trial::Candidate, "2027-01-31", "docs/engines.md"},
    // Vulkan: GMFSS splat by native atomic float addition (VK_EXT_shader_atomic_float, gmfss_splat.comp).
    {"KIRARI_AB_VK_ATOMIC_FLOAT",             Trial::Candidate, "2027-01-31", "docs/engines.md"},
    // Vulkan: Conv as float16 products in pairs with a float sum (v_dot2_f32_f16, net/program.h,
    // Target::f16_dot2), by default under RADV; 0 turns it off (fallback, ABBA), 1 forces it in GLSL under
    // the AMD driver (trial to measure on a Radeon 860M).
    {"KIRARI_AB_VK_F16_DOT2",                 Trial::Fallback,  "2027-01-31", "docs/engines.md"},
    // Vulkan: Conv whose weights stay in registers (net/conv_resident.h, Target::resident), offered by default
    // without cooperative matrices under RADV and NVIDIA's driver, each large layer keeping it only if it is
    // the faster one there; 0 turns it off (fallback, ABBA), 1 offers it to every card able to run it.
    // Measured on a T4 without its matrices at 900 MHz, SPAN at 1080p: b8f64 334.4 ms against 180.8, b5f48
    // 165.5 against 77.5. Left to measure: ABBA on an RX 6500, bench.sh --b-env="KIRARI_AB_VK_RESIDENT=0",
    // Vulkan, SPAN b8f64 at 1080p; the log of a first opening on a Radeon 860M with --vk-no-matrix and
    // KIRARI_AB_VK_RESIDENT=1 (AMD's compiler). The same runs judge the kernel of the strides of 2
    // (net/conv_held_stride.h), which it offers too.
    {"KIRARI_AB_VK_RESIDENT",                 Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // Vulkan: ArtCNN by its own kernel or by the graph, the faster one on the card by default; 0 the graph
    // (fallback, ABBA), 1 the kernel, even where it is set aside (nets/artcnn/plan.h, suits).
    // Measure: ABBA "1" against "0" at 1080p on an RX 6500, a Radeon 860M and a T4 with --vk-no-matrix.
    {"KIRARI_AB_VK_ARTCNN",                   Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // Vulkan: 3 × 3 Conv through Winograd with one tile per lane (net/conv_lane_wino.h, Target::lane_wino),
    // offered by default without cooperative matrices under RADV, each large layer keeping it only if it is
    // the fastest one there; 0 turns it off (fallback, ABBA), 1 offers it to every card able to run it. Left
    // to measure: ABBA on an RX 6500, bench.sh --b-env="KIRARI_AB_VK_LANE_WINO=0", Vulkan, SPAN b8f64 at
    // 1080p.
    {"KIRARI_AB_VK_LANE_WINO",                Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // Vulkan: 3 × 3 Conv through Winograd on cooperative matrices (net/conv_matrix_wino.h, Target::matrix_wino),
    // offered by default under RADV, each large layer keeping it only if it is the faster one there; 0 turns it
    // off, with the windows of net/conv_window.h that NVIDIA's cards take too (fallback, ABBA), 1 offers it to
    // every card able to run it. Measured on an L4 at 900 MHz, SPAN b8f64 at 1080p: 32.9 ms against 32.8, its
    // known kernels kept on 25 layers of 26. Left to measure: ABBA on a Radeon 860M, SPAN b8f64 at 1080p under
    // Vulkan (under Windows, with =1 and without the variable).
    {"KIRARI_AB_VK_MATRIX_WINO",              Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // Vulkan: Conv whose weights stay in registers, on cooperative matrices (net/conv_resident_matrix.h,
    // Target::matrix_resident), offered by default under NVIDIA's driver, each large layer keeping it only if
    // it is the faster one there; 0 turns it off (fallback, ABBA), 1 offers it to every card able to run it.
    {"KIRARI_AB_VK_MATRIX_RESIDENT",          Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // Vulkan: Conv on products of eight rows, those of Intel's XMX (net/conv_m8.h, Target::matrix_m8), offered by
    // default under Mesa's Intel driver, each large layer keeping it only if it is the faster one there; 0 turns
    // it off (fallback, ABBA), 1 offers it under Intel's Windows driver too. Compiled for Arc A, Arc B and Lunar
    // Lake, never run on one. Left to measure: the log of a first opening on any of them, SPAN at 1080p.
    {"KIRARI_AB_VK_MATRIX_M8",                Trial::Fallback,  "2027-03-31", "docs/engines.md"},
    // Vulkan: SPAN's blocks with their weights in the registers of a whole unit, in waves (net/conv_relay.h,
    // tune/wave_choice.h, Target::relay), offered by default to a GeForce RTX, where each large layer keeps them
    // only if they are the faster there; 0 turns them off (fallback, ABBA), 1 says in the log why a card has none
    // of them. Left to measure: ABBA on an RTX 4070 Ti, bench.sh --b-env="KIRARI_AB_VK_RELAY=0", Vulkan, SPAN
    // b8f64 at 1080p.
    {"KIRARI_AB_VK_RELAY",                    Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // Vulkan: compiler statistics per pipeline (registers, scratch memory), a diagnostic
    // (compute/context_create.cpp, tools/vk/isa_audit.py).
    {"KIRARI_AB_VK_PIPELINE_STATS",           Trial::Tool,      "",           "docs/engines.md"},
    // Presentation.
    // Measure: the ABBA on current main the document asks for, depth 2 against 3, skips and latency.
    {"KIRARI_AB_SWAP_DEPTH",                  Trial::Candidate, "2027-01-31", "docs/interpolation.md"},
};

// The compile-time gates of the chain plan (auto_config.h): a path built and tested, kept out of Auto until
// its bench has spoken.
inline constexpr TrialOption kTrialConstants[]{
    {"kDistilDrbaInAuto",                     Trial::Candidate, "2027-01-31", "docs/interpolation.md"},
    {"kLightSpanInAuto",                      Trial::Candidate, "2027-01-31", "docs/engines.md"},
    {"kAnime4kInAuto",                        Trial::Candidate, "2027-01-31", "docs/anime4k.md"},
};

// The kernel choices reserved to the reference card (tuned_card, tuned_device: gpu/nvidia/card_rules.h) that
// have no switch: the comparison takes a build without them, through tools/bench/pr_bench.sh (frames and nsys
// time against the branch that keeps them), on the RTX 4070 Ti at 1080p. A kernel choice is made for every card
// (docs/engines.md): at its date, a path below is opened to all of them or deleted.
inline constexpr TrialOption kTrialReservedPaths[]{
    // SPAN's vertical Winograd at 1080p (nets/span/backend.cpp), only tried where the resident one
    // (nets/span/resident.cu) is not kept. Measure: pr_bench.sh of the resident Winograd against the commit
    // before it, SPAN Balanced (b8f64) and Performance (b5f48), nsys SPAN range; the vertical one is deleted if
    // the resident one is faster, with the two paths below and their switches.
    {"span_vertical_winograd",                Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // The 64-channel gate cache outside the vertical Winograd (nets/span/native16.cu).
    {"span_gate_cache",                       Trial::Fallback,  "2027-02-28", "docs/engines.md"},
    // The b5f48 direct ReLU stores and compact second convolution (nets/span/native16.cu), and the direct
    // ReLU of Balanced in Standard precision (nets/span/engine.cpp).
    {"span_direct_relu",                      Trial::Fallback,  "2027-02-28", "docs/engines.md"},
};

// The bits of gpu::BackendInit::trials, set by chain_backend_init (player_engines.cpp): each one is governed by
// a line of the tables above.
inline constexpr TrialBit kTrialBits[]{
    {"kDisableSharp1Winograd",   "experimental.sharp1_winograd", "docs/engines.md"},
    {"kTrialVkNoMatrix",         "--vk-no-matrix",           "docs/engines.md"},
    {"kTrialVkAutotune",         "--vk-autotune",            "docs/engines.md"},
    {"kTrialVkWeightsColumns",   "--vk-weights-columns",     "docs/engines.md"},
};
// clang-format on

// True for an option of the registry, with or without a value ("--present=wait").
inline bool is_trial(std::string_view arg) {
  const std::string_view name = arg.substr(0, arg.find('='));
  return std::ranges::find(kTrialOptions, name, &TrialOption::name) != std::ranges::end(kTrialOptions);
}

}  // namespace kirari::app::play
