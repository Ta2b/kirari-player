// The help for the player's commands (options.h), apart from reading the options.
#include <format>
#include <optional>
#include <string>

#include "app/play/player/options.h"
#include "app/play/settings/settings.h"
#include "app/play/system/updater.h"

namespace kirari::app::play {

// The help, in English like the default interface: written before the settings and the language are read.
std::string compare_usage() {
  return "kirari compare <file> --a=\"OPTIONS\" --b=\"OPTIONS\" [options]   two chains side by side, sound "
         "off\n"
         "  --a, --b            \"kirari play\" options of each variant, e.g. --a=\"--rife=3\" "
         "--b=\"--rife=4\"\n"
         "  --a-settings=FILE, --b-settings=FILE   starting play.toml (DRBA poses, interpolation engine…)\n"
         "  --seconds=S         length of one run (5 to 120, default 12); A, B, B, A: the worse of two "
         "passes\n"
         "  --report=FILE       the report, besides standard output; --windowed: in a window\n";
}

std::string bench_usage() {
  return "kirari bench [file] [options]   rates the machine at each level, sound off, hidden window; without "
         "a "
         "file, the player's test sequence\n"
         "  --seconds=S      length of one run (5 to 120, default 12)\n"
         "  --report=FILE    the report, besides standard output\n"
         "  --windowed       plays in a window instead of full screen\n"
         "  --visible        shows the runs' window (hidden by default)\n"
         "The result is kept in bench.toml (card, driver, level, date) and replaces the card's estimate.\n";
}

namespace {

std::string trial_usage();

}  // namespace

std::string play_usage(bool debug) {
  const std::string usage = std::format(
      "kirari play [file] [options]   (without a file: home screen, Open a video); kirari --version\n"
      "  --model=FILE.onnx      SPAN ×2 model (default: {})\n"
      "  --no-upscale           source picture, reduced only to the working resolution\n"
      "  --no-restore-lines     a source above the working resolution keeps its detail, no SPAN\n"
      "  --window=WxH           window size (default 1280x720)\n"
      "  --fullscreen           full screen from the start\n"
      "  --start=S              start position, in seconds (otherwise, where playback stopped)\n"
      "  --no-resume            neither resume nor remember the position for this playback\n"
      "  --seconds=S            quits after S seconds of playback, from the first frame shown\n"
      "  --fullscreen-after=S   goes full screen after S seconds\n"
      "  --stats=FILE           timing of each presented frame\n"
      "  --snapshot=FILE        the window as PPM, after --snapshot-at=S seconds (3) of playback,\n"
      "                         or of an engine build if it lasts that long; on an HDR10\n"
      "                         output, only a .pq.ppm name keeps the graded picture\n"
      "  --snapshot-frames=N    N presentations in a row (FILE-001.ppm…), for flicker\n"
      "  --sdr                  SDR output even on an HDR screen (SDR grade tests)\n"
      "  --bake-looks=FILE.cube writes play.toml's LUT stack (strengths included) as a single\n"
      "                         65-point LUT, then stops\n"
      "  --anime-contrast=N, --anime-saturation=N\n"
      "                         the anime grade's punch: contrast and saturation, 0 to 200% (100: as is)\n"
      "  --software-gpu         accepts a software Vulkan (lavapipe), for tests without a GPU\n"
      "  --no-kernel-check      kernels serve unchecked: no CUDA verdict against Vulkan, no Vulkan\n"
      "                         layer check nor end-to-end gate (Vulkan then keeps float sums)\n"
      "  --mute                 sound off for this playback\n"
      "  --data-dir=FOLDER      settings and log in this folder (engines and models shared)\n"
      "  --bench-level=N        plays the chain of level 0 to 4 (or auto); --bench-out=FILE writes the\n"
      "                         measurements there\n"
      "  --display-hz=HZ        with --hidden: simulates a screen at this refresh rate\n"
      "  --first-run            first-launch assistant (preferences and calibration), even if already\n"
      "                         seen\n"
      "  --hidden               hidden window (silent benchmark runs)\n"
      "  --log-debug            kirari.log keeps the debug lines too (when support asks for them)\n"
      "  --keys=S:key,…         keys pressed automatically (tests), e.g. 3:Right,5:Space;\n"
      "                         export or export=FILE.mkv (or .mp4, .mov) starts exporting\n"
      "                         the current chain (export-lossless=FILE.mkv: lossless FFV1);\n"
      "                         size=WxH resizes the window\n"
      "  --work-height=N        shrinks the source to N lines before SPAN (default: the preset's; 0 never)\n"
      "  --rife=N               ×N interpolation (0 none, 1, 1.5 to 9.5 by halves, 10; default: preset's)\n"
      "  --rife-model=FILE      RIFE model (default: the preset's, {} without one)\n"
      "  --motion=rife|drba|gmfss  RIFE, DistilDRBA or GMFSS union alone (default: the preset's)\n"
      "  --gmfss-dir=FOLDER     GMFSS union's two graphs from this folder (default: beside RIFE, or the\n"
      "                         gmfss folder next to RIFE's)\n"
      "  --truehdr-peak=NITS    peak aimed at by the HDR grade, {} to {} (0 or default: the screen's,\n"
      "                         else 1000)\n"
      "kirari --register           registers the player with the system (\"Open with\", default\n"
      "                         player); --unregister removes this registration\n"
      "Keys: space pause, ← → seek 5 s, ↑ ↓ volume, m mute, f, F11 or Alt+Enter full screen (Esc leaves\n"
      "  it), q quit, a next audio track, j next subtitles, Ctrl+← / Ctrl+→ previous / next subtitle line,\n"
      "  n / Shift+n next / previous episode, s / Shift+s screenshot with / without subtitles,\n"
      "  Page↑ / Page↓ next / previous chapter, o skip the credits, . and , frame by frame, z / x\n"
      "  subtitle delay, Ctrl+- / Ctrl++ audio delay, p settings, Tab statistics, Ctrl+0 neither grade nor\n"
      "  interpolation (the upscaling stays), Ctrl+G grade, Ctrl+I interpolation.\n"
      "Other commands: kirari bench (rates the machine), kirari compare (two chains side by side),\n"
      "  kirari calibrate (the measure of Video > General > Calibration); kirari bench --help,\n"
      "  kirari compare --help, kirari calibrate --help\n",
      kDefaultModelFile, kDefaultRifeFile, limits::kTrueHdrPeak.lo, limits::kTrueHdrPeak.hi);
  if (!debug) return usage + "Trial options: kirari --debug --help\n";
  return usage + trial_usage();
}

namespace {

// The trial options (--debug), apart from play_usage: the list grows with each trial.
std::string trial_usage() {
  return "Trial options, with --debug:\n"
         "  --rife-image           image RIFE at every instant (without the motion variant)\n"
         "  --exact-pose-time      CUDA: instant of kept poses per output pixel, as under Vulkan\n"
         "                         (default: computed on the flow, then interpolated)\n"
         "  --ring-rgb10a2         RGB10A2 ring under CUDA (half the memory, banding not\n"
         "                         measured yet); default and --no-ring-rgb10a2: RGBA16\n"
         "  --hdr-metadata[=NITS]  HDR10 output with its metadata, KWin's compression done by the\n"
         "                         grade (NITS: KDE's SDR brightness, read from KDE without a value);\n"
         "                         default on Linux and Windows; --no-hdr-metadata: compression\n"
         "                         left to KWin (Windows: clipping at the screen's peak)\n"
         "  --no-probe-nvdec       shot pre-analysis decoded in software (default: NVDEC at 256x144)\n"
         "  --no-shot-cuts         interpolation cuts measured by RIFE alone (default: the pre-analysis\n"
         "                         shots decide, RIFE when they do not cover the pair)\n"
         "  --shot-plan            trial: Auto per shot, DistilDRBA on limited animation, RIFE on\n"
         "                         sakuga, TemporalFix only on grainy still shots (pre-analysis rhythm)\n"
         "  --one-lane             a single compute queue for GMFSS alone too (the default elsewhere):\n"
         "                         the GPU profile gives each engine's own cost\n"
         "  --profile-dispatches   Vulkan engine: GPU time and dispatch count per shader of each network,\n"
         "                         logged when the network is unloaded\n"
         "  --no-skip-held         playback: an instant identical to the shown frame is written again\n"
         "                         (fallback; by default it is neither computed nor written)\n"
         "  --no-anime-shots       fixed lift on SDR output too (default: the grade decided per shot;\n"
         "                         on HDR output the lift is always fixed)\n"
         "  --smooth-drawings      a drawing held 2 to 6 frames blends into motion (motion RIFE; the\n"
         "                         Video menu option \"Held drawings\" > \"Smooth\" for this playback)\n"
         "  --export-vulkan-frames export: rendered straight into the Vulkan Video encoder's images\n"
         "                         (AMD, Intel; default: host buffers the encoder uploads)\n"
         "  --no-emitters          Bright lights off for this playback (the saved setting stays)\n"
         "  --emitters-mask        tool: heat map of the Bright lights mask (playback and HDR10 export)\n"
         "  --vk-no-matrix         tool: Vulkan as on a card without cooperative matrices (RX 6500)\n"
         "  --vk-autotune          tool: Vulkan times every layer and rebuilds its networks instead of\n"
         "                         taking the shipped tables of its GPU family (fills the tables)\n"
         "  --vk-int8-dot4         trial: SPAN Performance (INT8) on a card without cooperative matrices\n"
         "  --vk-coopmat-m8        trial: Vulkan offers its 8x16x16 cooperative-matrix tiles (Intel Xe2)\n"
         "  --vk-weights-columns   trial: on RDNA 3 and 4, Vulkan stores matrix weights by column (same\n"
         "                         output, fewer loads)\n"
         "  --span-tiles-check     measurement: 1 in 24 tiled SPAN frames also computed whole and compared\n"
         "  --no-gmfss-feature-reuse trial: recompute FeatureNet on both sides of every GMFSS pair\n"
         "  --pause-at=S           pauses on the first source image at S seconds or later, the same\n"
         "                         image from one run to the next (to compare two --snapshot runs)\n"
         "  --present=LEVEL        presentation feedback wait (default), auto, timing, timing-absolute\n"
         "                         (timing with a target date), wayland or open; --no-present: open, the\n"
         "                         former presentation; trials: bare (extensions only), poll (present\n"
         "                         ids and waits only), timing-plain (timing, default swapchain)\n"
         "  --no-vrr               fixed refresh screen even if VRR is armed (Auto mode tool)\n"
         "  --swap-mode=MODE       swapchain present mode: fifo (default), mailbox, immediate, relaxed\n"
         "  --vrr-margin=N         Auto mode stays N % under a VRR screen's maximum (default 1)\n"
         "  --display-loss-pressure  frames the display lost while ready widen the Auto step too\n"
         "                         (former count)\n";
}

}  // namespace

std::optional<std::string> help_or_version(const PlayOptions& options) {
  if (options.help) return play_usage(options.debug);
  if (options.version) return std::format("kirari {}\n", installed_version());
  return std::nullopt;
}

}  // namespace kirari::app::play
