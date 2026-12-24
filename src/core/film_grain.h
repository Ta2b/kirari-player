// AV1 film grain synthesis parameters (section 7.18.3 of the specification), as the decoder exports them
// instead of applying the grain (docs/av1-grain.md). A plain copy, without FFmpeg: the chain works on the
// clean image and the display resynthesizes the grain from them.
#pragma once

#include <array>
#include <cstdint>

namespace kirari {

enum class ColorMatrix : std::uint8_t;  // core/frame.h
enum class ColorRange : std::uint8_t;

struct Av1Grain {
  // The decoded image the grain assumes: its size, its depth and its YCbCr matrix. The display synthesizes
  // the grain at this size and in this space, whatever the size of the upscaled image.
  int width = 0;
  int height = 0;
  int bit_depth = 8;
  ColorMatrix matrix{};
  ColorRange range{};
  std::uint64_t seed = 0;
  int num_y_points = 0;
  std::array<std::array<std::uint8_t, 2>, 14> y_points{};  // value, scaling
  bool chroma_scaling_from_luma = false;
  std::array<int, 2> num_uv_points{};  // Cb, Cr
  std::array<std::array<std::array<std::uint8_t, 2>, 10>, 2> uv_points{};
  int scaling_shift = 8;
  int ar_coeff_lag = 0;
  std::array<std::int8_t, 24> ar_coeffs_y{};
  std::array<std::array<std::int8_t, 25>, 2> ar_coeffs_uv{};
  int ar_coeff_shift = 6;
  int grain_scale_shift = 0;
  std::array<int, 2> uv_mult{};
  std::array<int, 2> uv_mult_luma{};
  std::array<int, 2> uv_offset{};
  bool overlap = false;
  bool limit_output_range = false;
  friend bool operator==(const Av1Grain&, const Av1Grain&) = default;
};

// Does the grain change the image? Without a scaling point or chroma derived from luma, synthesis adds
// nothing.
constexpr bool grain_visible(const Av1Grain& grain) {
  return grain.num_y_points > 0 || grain.chroma_scaling_from_luma || grain.num_uv_points[0] > 0 ||
         grain.num_uv_points[1] > 0;
}

// The seed of a frame at instant t = t_num / t_den in its pair: 0 for a source frame (the decoder's own
// grain), fresh grain for an intermediate frame, the same for the same instant of the same pair. The display
// and the export read it in RingFrame::grain_salt.
constexpr std::uint64_t grain_salt(std::int64_t t_num, std::int64_t t_den) {
  return t_num != 0 ? (static_cast<std::uint64_t>(t_num) << 32U) ^ static_cast<std::uint64_t>(t_den) : 0;
}

}  // namespace kirari
