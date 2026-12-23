// The SPAN variants: "<name>-<infix><first 16 digits of the model's SHA-256>.span8", a weight package of the
// native SPAN in FP16, with f16 sums ("-fp16c2-", the Balance level) or f32 sums ("-fp32n2-", the Quality
// level), which the player draws from the ONNX in the "modeles" folder of its data, without calibration or
// receipt. Measured on real pictures against ONNX Runtime in FP32 (1080p to 4K, docs/engines.md): 75 to 78 dB
// with the f16 sums (66 to 69 on an RTX 20), 78 to 82 with the f32 sums for about twice the time.
//
// Retired: the INT8 SPAN ("-int8-", the Performance level under Vulkan: a loss of 36.1 dB at worst against
// FP16 for a speed gain never measured), FP8 (native "-fp8c-", "-fp8-" by Q/DQ) and TensorRT's FP32
// ("-fp32-"); an old file is no longer read.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chain/plan/precision.h"
#include "core/types.h"

namespace kirari::app::play {

// Fp16Native: the whole SPAN in FP16 by the native kernels (docs/engines.md), "-fp16c2-" package as ".span8"
// drawn from the ONNX (the package's fp16 flag), without calibration, gate or receipt: it quantizes nothing.
// Fp32Native: the same with f32 sums (acc32 flag), "-fp32n2-" package.
enum class SpanVariantKind : std::uint8_t { Fp16Native, Fp32Native };

struct SpanVariant {
  SpanVariantKind kind = SpanVariantKind::Fp16Native;
  std::filesystem::path onnx;  // the ".span8" package
};

// What the engine can compute, for the order of the variants (BackendCaps).
struct SpanVariantCaps {
  bool native16 = false;  // span_fp16_cutlass and an AnimeJaNai SPAN, or native ArtCNN
  bool acc32 = false;     // a package with f32 sums exists for the model (span_native_model: not ArtCNN)
};

// The SPAN variants to try for a level, in order: with the native kernels, f16 sums at Balance, f32 sums then
// f16 sums as a fallback at Quality; nothing otherwise (the shipped SPAN).
std::vector<SpanVariantKind> span_variant_order(PrecisionTier tier, const SpanVariantCaps& caps);

// The native SPAN package of span in dir (kind: Fp16Native, or Fp32Native for f32 sums), written from the
// ONNX if it is missing or no longer reads (atomic write). ArtCNN (span_native_model false): in Fp16Native
// only, the ".artcnn" copy of the ONNX that the backend computes with its kernels (nets/artcnn). Once a file
// is written, the copies of the same name and kind drawn from another SHA-256 (a replaced model) are removed.
// Refusals: unreadable ONNX, disk, Fp32Native for ArtCNN.
std::expected<SpanVariant, Refusal> native_variant(SpanVariantKind kind, const std::filesystem::path& span,
                                                   const std::filesystem::path& dir);

// The wanted variants of span, made one after the other in dir as the engine refuses the previous one.
class SpanVariantQueue {
 public:
  SpanVariantQueue(std::vector<SpanVariantKind> wanted, std::filesystem::path span, std::filesystem::path dir)
      : wanted_(std::move(wanted)), span_(std::move(span)), dir_(std::move(dir)) {}

  // The next one, skipping those that cannot be made (ArtCNN, disk); nothing after the last.
  std::optional<SpanVariant> next();
  // The engine refused the one next() gave.
  void refuse(const Refusal& refusal) { refusal_ = refusal; }
  // Why the last one does not play. The engine of the native kernels reads no other SPAN: asked for the ONNX
  // itself, it would answer that the card cannot, whatever the disk or the memory lacked. Nothing when no
  // variant is wanted: the ONNX is then the SPAN to load.
  const std::optional<Refusal>& refusal() const { return refusal_; }

 private:
  std::vector<SpanVariantKind> wanted_;
  std::filesystem::path span_;
  std::filesystem::path dir_;
  std::size_t at_ = 0;
  std::optional<Refusal> refusal_;
};

// The ".span8" package of the native kernels only knows AnimeJaNai's SPANs (gpu/span_fp8/onnx_weights.h):
// ArtCNN, wrapped in RGB, is not one. Read from the file name, like the catalogue (model_choice.h).
bool span_native_model(const std::filesystem::path& span);

// What the machine can compute for the SPAN levels: native, the native SPAN (BackendCaps::span_fp16_cutlass).
struct TierEngine {
  bool native = false;
};

// The SPAN levels offered: Quality with the native SPAN, except with ArtCNN (span_native_model).
TierSupport span_tiers(const std::filesystem::path& span, const TierEngine& engine = {});

// The file of span's variant that has this SHA-256 (the model's): dir/<name>-<infix><16 digits>.span8.
std::filesystem::path span_variant_path(SpanVariantKind kind, const std::filesystem::path& span,
                                        const std::filesystem::path& dir, std::string_view sha256);

// "FP16 native", "FP32 native": for the chain's labels.
std::string_view variant_text(SpanVariantKind kind);

// "2x_…_Performance.onnx" for "2x_…_Performance-fp16c2-0123456789abcdef.span8" (or -fp32n2-); nothing for
// another name. The cache badges name the original model this way. kind returns the
// recognized variant.
std::optional<std::string> span_variant_source(const std::string& file, SpanVariantKind* kind = nullptr);

}  // namespace kirari::app::play
