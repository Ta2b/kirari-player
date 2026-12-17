// Contract of the YUV ↔ RGB conversions: formats, matrices, ranges, siting and quantization.
//
// The matrix, range and siting rules for untagged sources follow the-database/mpv
// video/filter/vf_animejanai.c:337-366. Tests: tests/unit/kernels/color_test.cpp.
//
// All formulas are evaluated in float, in the written order, without FMA contraction.
#pragma once

#include <cstdint>
#include <optional>

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

enum class Format : std::uint8_t {
  Nv12,       // 8-bit 4:2:0, interleaved CbCr chroma
  P010,       // 10 bits in 16, MSB-aligned (6 low bits zero), interleaved 4:2:0
  P016,       // 16-bit 4:2:0, interleaved chroma
  Yuv420p,    // 8 bits 4:2:0 planaire
  Yuv420p10,  // 10 bits in 16, LSB-aligned, planar 4:2:0
  Yuv444p16,  // 16 bits 4:4:4 planaire
};

enum class Matrix : std::uint8_t { Bt601, Bt709, Bt2020Ncl };
enum class Range : std::uint8_t { Limited, Full };
// Position of the 4:2:0 chroma samples relative to the luma.
enum class Siting : std::uint8_t {
  Left,     // MPEG-2/4, H.264: aligned on the even column, vertically centered
  Center,   // MPEG-1, JPEG: at the center of the four lumas
  TopLeft,  // HEVC/UHD BT.2020: aligned on the even column and row
};

// What a format stores in its memory.
struct FormatInfo {
  int bits = 8;             // significant depth: 8, 10 or 16
  int shift = 0;            // MSB alignment: 6 for P010, 0 otherwise
  int bytes = 1;            // size of a sample
  bool subsampled = true;   // 4:2:0 chroma, of dimensions (w/2, h/2)
  bool interleaved = true;  // CbCr interleaved in a single plane
};

constexpr FormatInfo info(Format f) {
  switch (f) {
    case Format::Nv12:
      return {.bits = 8, .shift = 0, .bytes = 1, .subsampled = true, .interleaved = true};
    case Format::P010:
      return {.bits = 10, .shift = 6, .bytes = 2, .subsampled = true, .interleaved = true};
    case Format::P016:
      return {.bits = 16, .shift = 0, .bytes = 2, .subsampled = true, .interleaved = true};
    case Format::Yuv420p:
      return {.bits = 8, .shift = 0, .bytes = 1, .subsampled = true, .interleaved = false};
    case Format::Yuv420p10:
      return {.bits = 10, .shift = 0, .bytes = 2, .subsampled = true, .interleaved = false};
    case Format::Yuv444p16:
      return {.bits = 16, .shift = 0, .bytes = 2, .subsampled = false, .interleaved = false};
  }
  return {};
}

// Largest valid code of the container: (2^bits − 1) << shift.
constexpr std::uint32_t max_code(Format f) {
  const FormatInfo i = info(f);
  return ((1U << i.bits) - 1U) << i.shift;
}

// Container units worth one 8-bit level: 2^(bits − 8) << shift.
constexpr std::uint32_t level_unit(Format f) {
  const FormatInfo i = info(f);
  return (1U << (i.bits - 8)) << i.shift;
}

// Luma coefficients of the matrix: Y = kr R + (1 − kr − kb) G + kb B.
struct Coefficients {
  float kr = 0.0F;
  float kb = 0.0F;
};

constexpr Coefficients coefficients(Matrix m) {
  switch (m) {
    case Matrix::Bt601:
      return {.kr = 0.299F, .kb = 0.114F};
    case Matrix::Bt709:
      return {.kr = 0.2126F, .kb = 0.0722F};
    case Matrix::Bt2020Ncl:
      return {.kr = 0.2627F, .kb = 0.0593F};
  }
  return {};
}

// Normalization in raw container units (P010 keeps its 6-bit shift):
//   Y = (raw − yoff) / yscale,  Cb, Cr = (raw − coff) / cscale.
// Limited range: 16, 219, 128, 224 8-bit levels, scaled by level_unit. Full range: 0, 2^bits − 1, 2^(bits −
// 1), 2^bits − 1, shifted by shift.
struct YuvScale {
  float yoff = 0.0F;
  float yscale = 1.0F;
  float coff = 0.0F;
  float cscale = 1.0F;
};

constexpr YuvScale yuv_scale(Format f, Range r) {
  const FormatInfo i = info(f);
  if (r == Range::Limited) {
    const auto unit = static_cast<float>(level_unit(f));
    return {.yoff = 16.0F * unit, .yscale = 219.0F * unit, .coff = 128.0F * unit, .cscale = 224.0F * unit};
  }
  const auto peak = static_cast<float>(max_code(f));
  const auto middle = static_cast<float>((1U << (i.bits - 1)) << i.shift);
  return {.yoff = 0.0F, .yscale = peak, .coff = middle, .cscale = peak};
}

// Exact quantization (kernels.cu quant):
//   code = clamp(round_even(v / qdiv), 0, qmax) × qdiv,
// with qdiv = 2^shift and qmax = 2^bits − 1. P010 is therefore quantized to true 10 bits, then shifted.
// Rounding goes to nearest, ties to even (rintf in CUDA, roundEven in GLSL). NaN and negative values give 0,
// +∞ gives qmax. No dithering.
struct Quantizer {
  float qdiv = 1.0F;
  float qmax = 255.0F;
};

constexpr Quantizer quantizer(Format f) {
  const FormatInfo i = info(f);
  return {.qdiv = static_cast<float>(1U << i.shift), .qmax = static_cast<float>((1U << i.bits) - 1U)};
}

// Round to nearest, ties to even, for 0 ≤ x < 2^24 (exact in float).
constexpr float round_half_even(float x) {
  const auto whole = static_cast<std::int64_t>(x);
  const auto lower = static_cast<float>(whole);
  const float fraction = x - lower;
  if (fraction > 0.5F) return lower + 1.0F;
  if (fraction < 0.5F) return lower;
  return whole % 2 == 0 ? lower : lower + 1.0F;
}

constexpr std::uint16_t quantize(float raw, Format f) {
  const Quantizer q = quantizer(f);
  const float x = raw / q.qdiv;
  float code = 0.0F;
  if (x >= q.qmax) {
    code = q.qmax;
  } else if (x > 0.0F) {
    code = round_half_even(x);
  }
  return static_cast<std::uint16_t>(code * q.qdiv);
}

// Dithering of the quantized output. None: quantize, round to nearest. Bayer8: an 8 × 8 ordered threshold per
// position (quantize_dithered), for the export (the dithering libplacebo applied there): slow gradients show
// no visible steps in 8 bits.
enum class Dither : std::uint8_t { None, Bayer8 };

// Order-8 Bayer matrix at position (x, y): 16 m(x₀, y₀) + 4 m(x₁, y₁) + m(x₂, y₂), where x_k and y_k are the
// bits of x and y modulo 8 and m(a, b) = 2 (a ⊕ b) + b (order-2 matrix [[0, 2], [3, 1]]). Each value from 0
// to 63 once per 8 × 8 block; first row 0 32 8 40 2 34 10 42.
constexpr int bayer8(int x, int y) {
  const auto m = [](int a, int b) { return 2 * (a ^ b) + b; };
  return 16 * m(x & 1, y & 1) + 4 * m((x >> 1) & 1, (y >> 1) & 1) + m((x >> 2) & 1, (y >> 2) & 1);
}

// Threshold of the position: (bayer8 + 1/2) / 64, in ]0, 1[, with mean 1/2 over a block.
constexpr float bayer8_threshold(int x, int y) {
  return (static_cast<float>(bayer8(x, y)) + 0.5F) / 64.0F;
}

// Dithered quantization: v = raw / qdiv + threshold; code = qmax if v ≥ qmax, ⌊v⌋ if v > 0, 0 otherwise (NaN
// included), then × qdiv. A threshold of 1/2 rounds to nearest, ties up; the mean of a flat area's codes over
// an 8 × 8 block is raw / qdiv within 1/64.
constexpr std::uint16_t quantize_dithered(float raw, Format f, float threshold) {
  const Quantizer q = quantizer(f);
  const float v = raw / q.qdiv + threshold;
  float code = 0.0F;
  if (v >= q.qmax) {
    code = q.qmax;
  } else if (v > 0.0F) {
    code = static_cast<float>(static_cast<std::int64_t>(v));
  }
  return static_cast<std::uint16_t>(code * q.qdiv);
}

// Normalized pixel: Y in [0, 1], Cb and Cr in [−1/2, 1/2] for an in-gamut pixel.
struct Yuv {
  float y = 0.0F;
  float u = 0.0F;
  float v = 0.0F;
};

// Non-linear RGB, [0, 1] in gamut. Nothing is clamped before the final quantization: an out-of-gamut color
// goes to the networks as it is, as in zimg.
struct Rgb {
  float r = 0.0F;
  float g = 0.0F;
  float b = 0.0F;
};

constexpr Yuv normalize(float y, float u, float v, const YuvScale& s) {
  return {.y = (y - s.yoff) / s.yscale, .u = (u - s.coff) / s.cscale, .v = (v - s.coff) / s.cscale};
}

// k_pre_combine: R = Y + 2(1 − kr) Cr, B = Y + 2(1 − kb) Cb, G = Y − (2 kb (1 − kb) Cb + 2 kr (1 − kr) Cr) /
// (1 − kr − kb).
constexpr Rgb to_rgb(const Yuv& p, const Coefficients& k) {
  const float kg = 1.0F - k.kr - k.kb;
  return {
      .r = p.y + 2.0F * (1.0F - k.kr) * p.v,
      .g = p.y - (2.0F * k.kb * (1.0F - k.kb) * p.u + 2.0F * k.kr * (1.0F - k.kr) * p.v) / kg,
      .b = p.y + 2.0F * (1.0F - k.kb) * p.u,
  };
}

// k_post_matrix: Y = kr R + (1 − kr − kb) G + kb B, Cb = (B − Y) / (2(1 − kb)), Cr = (R − Y) / (2(1 − kr)).
constexpr Yuv to_yuv(const Rgb& p, const Coefficients& k) {
  const float y = k.kr * p.r + (1.0F - k.kr - k.kb) * p.g + k.kb * p.b;
  return {.y = y, .u = (p.b - y) / (2.0F * (1.0F - k.kb)), .v = (p.r - y) / (2.0F * (1.0F - k.kr))};
}

constexpr std::uint16_t encode_luma(float y, Format f, const YuvScale& s) {
  return quantize(y * s.yscale + s.yoff, f);
}

constexpr std::uint16_t encode_chroma(float c, Format f, const YuvScale& s) {
  return quantize(c * s.cscale + s.coff, f);
}

// The same, dithered at the threshold of their position (bayer8_threshold): the luma at the pixel's, Cb and
// Cr at the chroma sample's, the same threshold for both.
constexpr std::uint16_t encode_luma_dithered(float y, Format f, const YuvScale& s, float threshold) {
  return quantize_dithered(y * s.yscale + s.yoff, f, threshold);
}

constexpr std::uint16_t encode_chroma_dithered(float c, Format f, const YuvScale& s, float threshold) {
  return quantize_dithered(c * s.cscale + s.coff, f, threshold);
}

// RGBA16 UNORM output of the ring: code = trunc(clamp(v, 0, 1) × 65535 + 0.5), alpha = 65535. The clamp
// follows fminf(fmaxf(v, 0), 1): NaN gives 0 (a GLSL port handles it explicitly, clamp() being undefined for
// NaN there).
inline constexpr float kUnorm16Max = 65535.0F;
inline constexpr std::uint16_t kOpaqueAlpha16 = 65535;

constexpr float clamp_unit(float v) {
  if (!(v > 0.0F)) return 0.0F;
  return v < 1.0F ? v : 1.0F;
}

constexpr std::uint16_t unorm16(float v) {
  // The value is positive: truncating after + 0.5 rounds to nearest, ties up.
  const float biased = clamp_unit(v) * kUnorm16Max + 0.5F;
  return static_cast<std::uint16_t>(biased);
}

// The source's tags (vf_animejanai.c:337-366). std::nullopt: absent or unknown. Untagged matrix: BT.601 for
// an SD image, BT.709 otherwise. SD: fewer than 1280 columns and at most 576 rows, the rule of mpv and
// libplacebo. The player's only rule: media/color.cpp, the export (export/av_handles.cpp) and the subtitle
// colors (app/play/player/pipeline.cpp) read it here.
inline constexpr int kSdWidthLimit = 1280;  // exclue
inline constexpr int kSdMaxHeight = 576;    // incluse

constexpr bool sd_size(int width, int height) {
  return width < kSdWidthLimit && height <= kSdMaxHeight;
}

constexpr Matrix effective_matrix(std::optional<Matrix> tagged, int width, int height) {
  if (tagged) return *tagged;
  return sd_size(width, height) ? Matrix::Bt601 : Matrix::Bt709;
}

// Untagged range: limited.
constexpr Range effective_range(std::optional<Range> tagged) {
  return tagged.value_or(Range::Limited);
}

// Untagged siting: left.
constexpr Siting effective_siting(std::optional<Siting> tagged) {
  return tagged.value_or(Siting::Left);
}

// The 4:2:0 output is always subsampled with left siting, whatever the source's tag: the reference chain's
// resize.Spline36(format=YUV420) does not propagate the chroma position from RGB.
inline constexpr Siting kOutputSiting = Siting::Left;

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
