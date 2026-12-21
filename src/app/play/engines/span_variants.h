// The SPAN variants: "<name>-<infix><first 16 digits of the model's SHA-256>.<extension>".
// - "-fp16c2-" and "-fp32n2-" (".span8", a weight package): the native SPAN in FP16, with f16 or f32 sums
//   (Quality level), which the player draws from the ONNX in the "modeles" folder of its data, without
//   calibration or receipt;
// - "-int8-" (".onnx", INT8 Q/DQ that lower/onnx_int8.h folds): the Performance level, under Vulkan only
//   (dot4 kernels and INT8 tiles). Made outside the player (tools/span/quantize_span.py), shipped next to
//   SPAN or placed in "modeles". A speed option without a quality gate: its loss against FP16 is in the
//   receipts (tools/span/models/*-int8-*.toml: 38.5 to 41.8 dB on average, 36.1 dB at worst, said in the
//   menu), its speed gain is not measured. The name carries the source SPAN's SHA-256, which the player
//   checks; Balanced stays FP16.
//
// Retired: FP8 (native "-fp8c-", "-fp8-" by Q/DQ) and TensorRT's FP32 ("-fp32-"); an old file is no longer
// read.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chain/plan/precision.h"
#include "core/types.h"

namespace kirari::app::play {

// Fp16Native: the whole SPAN in FP16 by the native kernels (docs/engines.md), "-fp16c2-" package as ".span8"
// drawn from the ONNX (the package's fp16 flag), without calibration, gate or receipt: it quantizes nothing.
// Fp32Native: the same with f32 sums (acc32 flag), "-fp32n2-" package, the Quality level. Int8: the INT8 Q/DQ
// ONNX ("-int8-"), Performance level under Vulkan.
enum class SpanVariantKind : std::uint8_t { Fp16Native, Fp32Native, Int8 };

struct SpanVariant {
  SpanVariantKind kind = SpanVariantKind::Fp16Native;
  std::filesystem::path onnx;  // the ".span8" package, or the INT8 ONNX
};

// What the engine can compute, for the order of the variants (BackendCaps).
struct SpanVariantCaps {
  bool native16 = false;  // span_fp16_cutlass and an AnimeJaNai SPAN: native SPAN
  bool int8 = false;      // the Vulkan engine and its INT8 kernels (BackendCaps::int8)
};

// The SPAN variants to try, in order, for a level: Performance the INT8 if int8, Quality the native SPAN with
// f32 sums, then for each level the native FP16; nothing else (the shipped SPAN).
std::vector<SpanVariantKind> span_variant_order(PrecisionTier tier, const SpanVariantCaps& caps);

// The native SPAN package of span in dir (kind: Fp16Native, or Fp32Native for f32 sums), written from the
// ONNX if it is missing or no longer reads (atomic write). ArtCNN (span_native_model false): in Fp16Native
// only, the ".artcnn" copy of the ONNX that the backend computes with its kernels (nets/artcnn). Refusals:
// unreadable ONNX, disk, Fp32Native for ArtCNN.
std::expected<SpanVariant, Refusal> native_variant(SpanVariantKind kind, const std::filesystem::path& span,
                                                   const std::filesystem::path& dir);

// The ".span8" package of the native kernels only knows AnimeJaNai's SPANs (gpu/span_fp8/onnx_weights.h):
// ArtCNN, wrapped in RGB, is not one. Read from the file name, like the catalogue (model_choice.h).
bool span_native_model(const std::filesystem::path& span);

// The INT8 SPAN of span: "<name>-int8-<16 digits>.onnx" next to span, otherwise in dir, whose name carries
// span's SHA-256. FileUnreadable refusal: no file, or a file from another SPAN (different SHA).
std::expected<SpanVariant, Refusal> int8_variant(const std::filesystem::path& span,
                                                 const std::filesystem::path& dir);

// A "<name>-int8-*.onnx" file of span, next to it or in dir, without reading or hashing the model: for the
// menu, which the chain checks at load time (int8_variant).
bool int8_variant_present(const std::filesystem::path& span, const std::filesystem::path& dir);

// What the machine can compute for the SPAN levels: native_engine, the native SPAN
// (BackendCaps::span_fp16_cutlass); int8_engine, the Vulkan engine; int8_dir, the "modeles" folder.
struct TierEngine {
  bool native = false;
  bool int8 = false;
  std::filesystem::path int8_dir;
};

// The SPAN levels offered: Quality with the native SPAN, except with ArtCNN (span_native_model); Performance
// under Vulkan when the INT8 SPAN is there (int8_variant_present).
TierSupport span_tiers(const std::filesystem::path& span, const TierEngine& engine = {});

// The file of span's variant that has this SHA-256 (the model's): dir/<name>-<infix><16 digits>.span8 (.onnx
// for INT8).
std::filesystem::path span_variant_path(SpanVariantKind kind, const std::filesystem::path& span,
                                        const std::filesystem::path& dir, std::string_view sha256);

// "FP16 native", "FP32 native", "INT8": for the chain's labels.
std::string_view variant_text(SpanVariantKind kind);

// "2x_…_Performance.onnx" for "2x_…_Performance-fp16c2-0123456789abcdef.span8" (or -fp32n2-, and -int8- as
// ".onnx"); nothing for another name. The cache badges name the original model this way. kind returns the
// recognized variant.
std::optional<std::string> span_variant_source(const std::string& file, SpanVariantKind* kind = nullptr);

}  // namespace kirari::app::play
