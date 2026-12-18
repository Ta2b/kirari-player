// The verdict of the native CUDA kernels: a network loaded under CUDA runs a whole image at playback size,
// and its output is compared with that of the same model under Vulkan in reference mode
// (gpu::kReferenceKernels: each layer's direct kernel, float sums). A broken kernel (wrong index, wrong
// layout) falls well under the threshold; the FP16 precision difference stays above it. The verdict is kept
// under the key card × driver × module × model × shape (kernel-verdicts.tsv).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "kernels/image.h"

namespace kirari::app::play {

// Under this PSNR (peak 1.0, over the three planes), the output is no longer the network's: a wrong kernel.
// Native FP16 measures well above it against the float computation (more than 40 dB expected: deduced, to be
// measured on the card).
inline constexpr double kKernelVerdictMinDb = 30.0;
// The same judgement tile by tile: a global PSNR dilutes over a 4K image (a wrong 128 × 128 tile keeps 33 dB
// there, a wrong seam line 39 dB). A 64 × 64 tile under 25 dB (squared deviation of 0.056) is no longer an
// FP16 difference, which stays around 40 dB and above on a tile of lines.
inline constexpr double kKernelVerdictTileMinDb = 25.0;
inline constexpr int kKernelVerdictTile = 64;

// The verdict's image: flat areas, one-pixel dark lines, gradient and fine noise, like an anime image; the
// same at each call for a given size.
kernels::RgbImage verdict_image(int width, int height);

// PSNR of b against a (peak 1.0); infinite if equal. Different sizes: 0.
double verdict_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b);
// The lowest PSNR of the tile × tile pixel tiles (those at the border, smaller, count too).
double verdict_worst_tile_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b,
                               int tile = kKernelVerdictTile);

// The bytes of an NCHW tensor (batch 1) of the image, in F16 or F32; and the reverse.
std::vector<std::byte> tensor_bytes(const kernels::RgbImage& image, gpu::TensorType type);
kernels::RgbImage image_from_bytes(std::span<const std::byte> bytes, int width, int height,
                                   gpu::TensorType type);

// What identifies a verdict: changing the card, driver, module, model, native variant or trial bits (some
// change the kernel: Winograd, L2 eviction, strict precision) redoes it.
struct KernelVerdictKey {
  std::string card;
  std::string driver;
  std::filesystem::path module;  // the CUDA backend's library (size and date enter the key)
  std::filesystem::path model;   // the model (size and date too)
  int width = 0;
  int height = 0;
  int variant = 0;  // SpanVariantKind of the native variant, -1 without a variant
  // gpu::BackendInit::trials. The interpolation ones (RIFE's warp, GMFSS) do not touch SPAN's kernels: the
  // key ignores them, otherwise changing the interpolation engine or factor replayed the verdict.
  std::uint32_t trials = 0;
};

// The key on one line, without a tab.
std::string verdict_key_text(const KernelVerdictKey& key);

struct KernelVerdictRecord {
  bool passed = false;
  double psnr_db = 0.0;
};

// The verdict kept in file for key; nothing if it is missing or if the file does not read.
std::optional<KernelVerdictRecord> cached_verdict(const std::filesystem::path& file,
                                                  const KernelVerdictKey& key);
// Keeps the verdict (replaces the line with the same key; atomic write).
std::expected<void, Refusal> keep_verdict(const std::filesystem::path& file, const KernelVerdictKey& key,
                                          KernelVerdictRecord record);

// Runs input through engine (one input, one output of out_width × out_height, tensors of type) on backend,
// and returns the output. Refusals: allocation, copy, enqueue, or a backend without host copies.
std::expected<kernels::RgbImage, Refusal> run_for_verdict(gpu::Backend& backend, gpu::Engine& engine,
                                                          const kernels::RgbImage& input, int out_width,
                                                          int out_height, gpu::TensorType type);

}  // namespace kirari::app::play
