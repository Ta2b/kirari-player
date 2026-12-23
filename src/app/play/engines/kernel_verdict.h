// The verdict of the native CUDA kernels: each network loaded under CUDA runs the verdict's frames at its
// playback size, and its output is compared with that of the same model under Vulkan in reference mode
// (gpu::kReferenceKernels: each layer's direct kernel, float sums). This file holds the frames, the
// measurement, the thresholds and the cache; the passes are in verdict_probes.h, the decision in
// verdict_judge.h, the player's side in live/chain_verdict.h.
//
// The measurement is not a PSNR alone: a PSNR dilutes what the audits proved visible and still above 30 dB
// (a uniform shift of 8 levels, a colour cast of 13 levels, a 3 × 3 blur, one wrong full-width row, a seam
// every 128 columns). Each of these defects has its own criterion below, deduced from the FP16 rounding and
// from the defects it must catch. The floors of RIFE and DistilDRBA are measured, between right kernels and
// kernels broken on purpose (docs/engines.md, "Kernel verdict"); the cross parity
// (tests/unit/backend_cuda/cross_parity.h) judges with the same floors.
#pragma once

#include <cstdint>
#include <ctime>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "kernels/image.h"

namespace kirari::app::play {

// --- Thresholds ---

// Under this PSNR (peak 1.0, over the three planes), the output is no longer the network's: a wrong kernel.
// 30 dB let a uniform noise of 7.6 levels RMS through (30.5 dB), 34 dB one of 5 levels. A refusal too many
// only sends the chain to Vulkan.
inline constexpr double kKernelVerdictMinDb = 40.0;
// The same judgement tile by tile: a global PSNR dilutes over a 4K image (a wrong 128 × 128 tile keeps 33 dB
// there). A 64 × 64 tile under 25 dB (squared deviation of 0.056) is no longer an FP16 difference.
inline constexpr double kKernelVerdictTileMinDb = 25.0;
inline constexpr int kKernelVerdictTile = 64;
// The same judgement along a whole row and a whole column: a wrong full-width row of 0.4 keeps 41 dB in a 4K
// PSNR and 26 dB on its tiles, but 8 dB on its own row; a seam every 128 columns, 10 dB on its columns. FP16
// rounding spreads evenly: a row stays near the global PSNR.
inline constexpr double kKernelVerdictLineMinDb = 25.0;

// The three floors of a network's images.
struct VerdictFloors {
  double image_db = kKernelVerdictMinDb;
  double tile_db = kKernelVerdictTileMinDb;
  double line_db = kKernelVerdictLineMinDb;
};
// RIFE and DistilDRBA, measured on an NVIDIA L4. From 640 × 360 to 2560 × 1440, right kernels keep at least
// 55.1 and 65.5 dB over the image, 35.0 dB on a tile, 32.7 on a row or a column. With a fault in one of eight
// layers (a weight lost for sixteen channels, a channel 10 % too strong, a cell not written), at most 48.9
// and 52.1 dB are left on the worst image, which the floor above let through.
inline constexpr VerdictFloors kRifeVerdictFloors{.image_db = 50.0};
inline constexpr VerdictFloors kDrbaVerdictFloors{.image_db = 58.0};
// GMFSS. A dark line one pixel wide, as long as the image, keeps 22 dB on its own row or column once it lands
// a tenth of a pixel away, and FP16 rounding separates two right computations of the flow by as much: the
// reference keeps 20.0 dB against float sums at 640 × 360 and 24.7 dB at 1920 × 800 (NVIDIA L4). A wrong row
// and a seam stay under 11 dB.
inline constexpr VerdictFloors kGmfssVerdictFloors{.line_db = 16.0};

// The mean signed deviation of a whole plane: a level shift or a colour cast moves it, FP16 rounding does
// not (its errors average out, well under 0.1 level). One 8-bit level.
inline constexpr double kKernelVerdictPlaneBias = 1.0 / 255.0;
// The same on each 64 × 64 tile: a wrong tile shifted by 0.05 (13 levels) keeps 26 dB, above the tile
// threshold. Four levels.
inline constexpr double kKernelVerdictTileBias = 4.0 / 255.0;
// The detail kept: the energy of the differences between neighbouring pixels of the output, against the
// reference's. A 3 × 3 blur keeps under a half of it, FP16 rounding changes it by a fraction of a percent; a
// noisy output raises it.
inline constexpr double kKernelVerdictMinDetail = 0.85;
inline constexpr double kKernelVerdictMaxDetail = 1.25;
// Banding: the distinct 10-bit levels of each plane over the top third of the frame (verdict_image's sky
// gradient), output against reference. A 6-bit quantization keeps 47 dB but about a sixteenth of the levels,
// an 8-bit one a quarter; FP16 keeps them all (its step under 0.5 is finer than 10 bits). Judged only where
// the reference has enough levels to count.
inline constexpr double kKernelVerdictMinLevels = 0.5;
inline constexpr int kKernelVerdictLevelsFrom = 64;

// --- Frames ---

// The verdict's image: flat areas, one-pixel dark lines, gradient and fine noise, like an anime image, with a
// band of saturated primaries and pure black and white flats (where FP16 overflows and clamps show); the same
// at each call for a given size.
kernels::RgbImage verdict_image(int width, int height);

// Image index of a short anime scene: verdict_image's background sliding, a ringed shape crossing it in the
// opposite direction (two motions, occlusions, thin lines). The interpolation and stabilization networks
// read consecutive frames of it.
kernels::RgbImage verdict_scene_frame(int index, int width, int height);
// Frames first to first + count - 1 of the same scene, its background drawn once: the same images as
// verdict_scene_frame, for the cost of one background (a 4K background is most of a frame's time).
std::vector<kernels::RgbImage> verdict_scene_frames(int first, int count, int width, int height);

// --- Measurement ---

// PSNR of b against a (peak 1.0); infinite if equal. Different sizes: 0.
double verdict_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b);
// The lowest PSNR of the tile × tile pixel tiles (those at the border, smaller, count too).
double verdict_worst_tile_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b,
                               int tile = kKernelVerdictTile);

// Every criterion of output against reference. A NaN or an infinity counts as a whole error.
struct VerdictMeasure {
  double psnr_db = 0.0;
  double tile_db = 0.0;     // worst kKernelVerdictTile tile
  double line_db = 0.0;     // worst whole row or column
  double plane_bias = 0.0;  // largest |mean signed deviation| of a plane
  double tile_bias = 0.0;   // largest |mean signed deviation| of a plane on one tile
  double detail = 1.0;      // energy of the neighbour differences, output / reference
  double levels = 1.0;      // distinct levels of the top third, output / reference (banding)
  bool same_size = false;
};
VerdictMeasure measure_verdict(const kernels::RgbImage& reference, const kernels::RgbImage& output);
// The first criterion that refuses, in words for the log; empty: the output passes.
std::string verdict_failure(const VerdictMeasure& m, const VerdictFloors& floors = {});
// The lowest of the three PSNR, the number the cache and the log keep.
double verdict_score_db(const VerdictMeasure& m);
// "41.2 dB, tile 33.0, line 36.4, bias 0.0003/0.0011, detail 1.002", for the log and the report.
std::string verdict_measure_text(const VerdictMeasure& m);

// --- Tensor bytes ---

// The bytes of an NCHW tensor (batch 1) of the image, in F16 or F32; and the reverse.
std::vector<std::byte> tensor_bytes(const kernels::RgbImage& image, gpu::TensorType type);
kernels::RgbImage image_from_bytes(std::span<const std::byte> bytes, int width, int height,
                                   gpu::TensorType type);

// --- Cache ---

// What identifies the verdict of one network: changing the card, driver, module, model, size, native variant
// or trial bits that touch the network's CUDA kernels redoes it.
struct KernelVerdictKey {
  std::string network;  // "span", "temporalfix", "rife-motion", "rife-image", "drba", "gmfss"…
  std::string card;
  std::string driver;
  // The CUDA module as it was loaded (module_stamp: name, size and date at opening), not as it is on the disk
  // now: a module replaced during the session does not lend its name to the verdict of the old one. The
  // player adds the Vulkan module of the reference (live/chain_verdict.cpp).
  std::string module;
  std::filesystem::path model;  // the model (size and date enter the key)
  int width = 0;
  int height = 0;
  int variant = -1;  // SpanVariantKind of SPAN's native variant, -1 without a variant
  // gpu::BackendInit::trials. The bits read by the Vulkan backend alone never enter the key, nor the bits
  // that the network's CUDA kernels do not read (SPAN's Winograd outside SPAN, the warp's bits outside RIFE
  // and DistilDRBA, "Speed over precision" outside GMFSS).
  std::uint32_t trials = 0;
  // The KIRARI_AB_ bench variables set that change the CUDA kernels (player/bench_env.h): a bench pass does
  // not read the verdict of the default kernels, nor leave its own to playback. Empty outside a bench, where
  // the key text is the same as without it.
  std::string bench;
};

// A file's name, size and date: what makes a module or a model the same.
std::string verdict_file_stamp(const std::filesystem::path& file);
std::string module_stamp(const std::filesystem::path& file, std::uintmax_t size,
                         std::filesystem::file_time_type time);

// The key on one line, without a tab.
std::string verdict_key_text(const KernelVerdictKey& key);

enum class VerdictState : std::uint8_t {
  Passed,
  Refused,
  // The Vulkan reference was missing or refused (no module, device or build refused): nothing was judged.
  // Kept for kVerdictNoReferenceDays, so that each opening does not pay the attempt again. A reference out of
  // video memory is not kept, like a CUDA pass out of memory (verdict_judge.h).
  NoReference,
  // A chain's crash key (live/chain_verdict.h): the chain plays under Vulkan until the line expires or
  // "Retry" forgets it. Crashed: an error that names a fault of our kernels (cuda_loss.h), kept
  // kVerdictCrashDays. LostTwice: a second loss of the device with the same chain within kVerdictLossWindowS
  // (a TDR, an error of the environment), kept kVerdictLostTwiceDays.
  Crashed,
  LostTwice,
  // One loss of the device with this chain: not a refusal, only the first of two (kVerdictLossWindowS).
  LossSeen,
};
inline constexpr int kVerdictNoReferenceDays = 1;
inline constexpr int kVerdictCrashDays = 30;
inline constexpr int kVerdictLostTwiceDays = 3;
inline constexpr std::time_t kVerdictLossWindowS = 30 * 60;
// How long a line of this state is read, in seconds; nothing: until the key changes (card, driver, module,
// model) or "Retry" forgets it.
std::optional<std::time_t> verdict_life_s(VerdictState state);

struct KernelVerdictRecord {
  VerdictState state = VerdictState::Refused;
  double psnr_db = 0.0;  // verdict_score_db
  std::time_t kept = 0;  // when it was written (seconds since the epoch); 0 for an older line
  bool passed() const { return state == VerdictState::Passed; }
};

// The verdict kept in file for key; nothing if it is missing, if the file does not read, or if its life
// (verdict_life_s) has expired at now.
std::optional<KernelVerdictRecord> cached_verdict(const std::filesystem::path& file,
                                                  const KernelVerdictKey& key,
                                                  std::time_t now = std::time(nullptr));
// Keeps the verdict: replaces the line with the same key and drops those that nothing will read again,
// expired or of the same card under another driver or module. Atomic write, under a lock shared with the
// other processes (player and export).
std::expected<void, Refusal> keep_verdict(const std::filesystem::path& file, const KernelVerdictKey& key,
                                          KernelVerdictRecord record);
// The verdicts read at an opening go behind the others, so that a full file loses first what is no longer
// opened. Written only if one of them is out of the latest half of the lines: an opening usually only reads.
std::expected<void, Refusal> refresh_verdicts(const std::filesystem::path& file,
                                              std::span<const KernelVerdictKey> keys);
// "Retry" (live/chain.cpp): every line but the passed verdicts is dropped (refusals, crashes, losses, missing
// references), so that the next opening judges CUDA again. A missing file is not an error.
std::expected<void, Refusal> forget_refusals(const std::filesystem::path& file);

}  // namespace kirari::app::play
