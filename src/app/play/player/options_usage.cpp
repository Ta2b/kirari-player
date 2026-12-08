// L'aide des commandes du lecteur (options.h), à part de la lecture des options.
#include <format>
#include <optional>
#include <string>

#include "app/play/player/options.h"
#include "app/play/settings/settings.h"
#include "app/play/system/updater.h"

namespace kirari::app::play {

// L'aide, en anglais comme l'interface par défaut : écrite avant la lecture des réglages et de la langue.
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
      "  --anime-contrast=N, --anime-saturation=N, --anime-highlights=N\n"
      "                         the anime grade's punch: contrast, saturation, highlights, 0 to 200% (100: "
      "as is)\n"
      "  --software-gpu         accepts a software Vulkan (lavapipe), for tests without a GPU\n"
      "  --no-kernel-check      native CUDA kernels serve without their check against Vulkan\n"
      "  --mute                 sound off for this playback\n"
      "  --data-dir=FOLDER      settings and log in this folder (engines and models shared)\n"
      "  --bench-level=N        plays the chain of level 0 to 4 (or auto); --bench-out=FILE writes the\n"
      "                         measurements there\n"
      "  --first-run            welcome screen (engines), even if already seen\n"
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
      "Keys: space pause, ← → seek 5 s, ↑ ↓ volume, m mute, f full screen (Esc leaves it), q quit,\n"
      "  a next audio track, j next subtitles, n / Shift+n next / previous episode,\n"
      "  Page↑ / Page↓ next / previous chapter, o skip the credits, . and , frame by frame, z / x\n"
      "  subtitle delay, Ctrl+- / Ctrl++ audio delay, p settings, Tab statistics, Ctrl+0 neither grade nor\n"
      "  interpolation (the upscaling stays), Ctrl+G grade, Ctrl+I interpolation.\n"
      "Other commands: kirari bench (rates the machine), kirari compare (two chains side by side),\n"
      "  kirari calibrate (the bench of the Results page); kirari bench --help, kirari compare --help\n",
      kDefaultModelFile, kDefaultRifeFile, limits::kTrueHdrPeak.lo, limits::kTrueHdrPeak.hi);
  if (!debug) return usage + "Trial options: kirari --debug --help\n";
  return usage + trial_usage();
}

namespace {

// Les options d'essai (--debug), à part de play_usage : la liste s'allonge à chaque essai.
std::string trial_usage() {
  return "Trial options, with --debug:\n"
         "  --rife-image           image RIFE at every instant (without the motion variant)\n"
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
         "  --one-lane             a single compute queue (the default): the GPU profile gives each\n"
         "                         engine's own cost\n"
         "  --lanes                three compute queues instead of one\n"
         "  --interpolate-first    trial, with --lanes: the interpolation queue before the upscaling\n"
         "                         one (CUDA stream priorities); same output\n"
         "  --tfix-tile48          trial, CUDA: TemporalFix layers with 48 outputs in one tile of 48\n"
         "                         instead of three of 16; same output\n"
         "  --tfix-conf-fused      trial, CUDA: TemporalFix block-2 flow stored apart and the confidence\n"
         "                         head input at 24 channels; same output\n"
         "  --profile-dispatches   Vulkan engine: GPU time and dispatch count per shader of each network,\n"
         "                         logged when the network is unloaded\n"
         "  --no-skip-held         playback: an instant identical to the shown frame is written again\n"
         "                         (fallback; by default it is neither computed nor written)\n"
         "  --no-anime-shots       fixed lift on SDR output too (default: the grade decided per shot;\n"
         "                         on HDR output the lift is always fixed)\n"
         "  --smooth-drawings      a drawing held 2 to 6 frames blends into motion (motion RIFE; the\n"
         "                         Video menu option \"Smooth held drawings\" for this playback)\n"
         "  --rife-calm-model=FILE trial: a lighter RIFE for the middle pass of calm pairs (motion RIFE)\n"
         "  --rife-encode-all      measurement: fused RIFE encodes both images at every pass (same output)\n"
         "  --no-span-reuse        measurement: SPAN on every frame, held drawings included\n"
         "  --vk-no-matrix         tool: Vulkan as on a card without cooperative matrices (RX 6500)\n"
         "  --vk-autotune          tool: Vulkan times every layer and rebuilds its networks instead of\n"
         "                         taking the shipped tables of its GPU family (fills the tables)\n"
         "  --vk-int8-dot4         trial: SPAN Performance (INT8) on a card without cooperative matrices\n"
         "  --vk-coopmat-m8        trial: Vulkan offers its 8x16x16 cooperative-matrix tiles (Intel Xe2)\n"
         "  --vk-float-twins       trial: Vulkan also offers float-sum twins of the packed fp16 tunings\n"
         "                         (several pixels, subgroup size, K split), kept by the strict gate\n"
         "  --vk-weights-columns   trial: on RDNA 3 and 4, Vulkan stores matrix weights by column (same\n"
         "                         output, fewer loads)\n"
         "  --vk-tile-weights      trial: Vulkan cooperative-matrix layers read their weights by 16x16 tile\n"
         "  --vk-wino-cn           trial: Vulkan 3x3 layers of 16 to 96 channels take the vertical Winograd\n"
         "                         kernel (float sums where the strict gate applies)\n"
         "  --vk-store16           trial: Vulkan cooperative-matrix epilogues write 16 bytes at once\n"
         "  --no-span-tiles        measurement: whole-frame SPAN only (--span-tiles-check: 1 in 24 tiled\n"
         "                         frames also computed whole and compared)\n"
         "  --rife-at-slot         measurement: each RIFE pass of a strong pair waits for the ring slot\n"
         "                         of its image instead of being queued when the pair arrives (same output)\n"
         "  --span-b-ahead         trial: enqueue source B SPAN before waiting for its first slot\n"
         "  --measure-lane         trial: pair measurements read back by the host on their own queue,\n"
         "                         even with a single compute queue (same scores)\n"
         "  --span-early           trial: enqueue source B SPAN when its pair arrives, before the next\n"
         "                         source (TemporalFix, DistilDRBA too); same output\n"
         "  --marginal-service     trial: Fast mode plans each pair from its fixed cost and the cost of\n"
         "                         one image instead of the mean service time; same images, more of them\n"
         "  --span-l2-discard      trial, CUDA: native SPAN drops dead rows of its buffers from the L2\n"
         "                         instead of writing them back to memory; same output\n"
         "  --no-gmfss-feature-reuse trial: recompute FeatureNet on both sides of every GMFSS pair\n"
         "  --no-effect-highlights no higher highlights on glows seen in the picture\n"
         "  --effect-mask-view     trial: the grade shows lights red, local glows green, sparks blue\n"
         "  --effect-mask-raw      the bare emitter map, 0 to 1 per channel (SDR output; tools/bench)\n"
         "  --effect-halo          trial: a light with hard edges keeps at most 40 % of its rise\n"
         "  --effect-spark-context trial: a spark counts only beside a light or among other sparks\n"
         "  --effect-cap           trial: no rise when much of the picture looks like a light\n"
         "  --pause-at=S           pauses on the first source image at S seconds or later, the same\n"
         "                         image from one run to the next (to compare two --snapshot runs)\n"
         "  --no-pose-field        trial: kept-pose timing computed at every output pixel (slower warp)\n"
         "  --rife-warm            trial: calm pairs reuse the coarse RIFE blocks of the previous pair;\n"
         "                         trades quality for speed, neither measured (ghosting if a calm shot\n"
         "                         speeds up)\n"
         "  --no-ring-watcher      the display polls the ring (default: a thread waits for its writes)\n"
         "  --no-precise-wait      waits for the next frame to the millisecond (default: a few tens of µs\n"
         "                         on Linux, a high-resolution timer on Windows)\n"
         "  --no-audio-pll         the raw audio clock (default: filtered by a phase-locked loop)\n"
         "  --no-vsync-index       frame chosen by the clock (default: by its measured vblank number)\n"
         "  --present=LEVEL        presentation feedback wait (default), auto, timing, timing-absolute\n"
         "                         (timing with a target date), wayland or open; --no-present: open, the\n"
         "                         former presentation; trials: bare (extensions only), poll (present\n"
         "                         ids and waits only), timing-plain (timing, default swapchain)\n"
         "  --no-vrr               fixed refresh screen even if VRR is armed (Instant mode trial)\n"
         "  --swap-mode=MODE       swapchain present mode: fifo (default), mailbox, immediate, relaxed\n"
         "  --vrr-margin=N         Instant mode stays N % under a VRR screen's maximum (default 1)\n"
         "  --display-loss-pressure  frames the display lost while ready widen the Instant step too\n"
         "                         (former count)\n";
}

}  // namespace

std::optional<std::string> help_or_version(const PlayOptions& options) {
  if (options.help) return play_usage(options.debug);
  if (options.version) return std::format("kirari {}\n", installed_version());
  return std::nullopt;
}

}  // namespace kirari::app::play
