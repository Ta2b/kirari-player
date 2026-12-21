// 3D LUT in .cube format (Adobe/Resolve): parsing, validation and the texture text that the look hook reads.
// A LUT is a table of size³ RGB colors; the first component (R) varies fastest, then G, then B.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::render {

inline constexpr int kLutMinSize = 17;
inline constexpr int kLutMaxSize = 65;
// Most LUTs chained: the anime HDR look stack with its sliders at maximum (1 base, 6 + 8 for contrast, 3 for
// highlights, 1 "skin fix") needs 19, the minimum.
inline constexpr std::size_t kLookSlots = 19;
inline constexpr std::size_t kLutMaxBytes = 16U * 1024U * 1024U;  // a 65³ .cube weighs ~5 MB

struct CubeLut {
  int size = 0;            // points per axis (17 to 65)
  std::vector<float> rgb;  // size³ × 3, the outputs as the file gives them
  // The input domain (DOMAIN_MIN, DOMAIN_MAX, LUT_3D_INPUT_RANGE): an input c reads the grid at (c −
  // domain_min) / (domain_max − domain_min). The outputs do not depend on it.
  std::array<float, 3> domain_min{0.0F, 0.0F, 0.0F};
  std::array<float, 3> domain_max{1.0F, 1.0F, 1.0F};
  std::string title;  // the file's TITLE, empty if absent
  friend bool operator==(const CubeLut&, const CubeLut&) = default;
};

// Named refusal: file too large, 1D LUT (LUT_1D_SIZE), size outside 17 to 65, number of lines that is not
// size³, unreadable or non-finite value, inconsistent DOMAIN_MIN/MAX.
std::expected<CubeLut, Refusal> parse_cube(std::string_view text);

// A LUT stack and the strength of each, in order: a missing LUT or one with strength 0 is skipped.
struct LookChain {
  std::span<const CubeLut* const> luts;
  std::span<const double> mixes;
  bool active() const;  // at least one LUT applies
};

// The color `c` passed through the stack as in the look hook: at each LUT, input clamped to [0, 1], trilinear
// lookup, blend at its strength. The shader's computation for c in [0, 1]; `c` itself is clamped here, the
// shader's blend is not.
std::array<float, 3> sample_chain(const LookChain& chain, std::array<float, 3> c);

// A LUT stack reduced to a single table of size³ points (--bake-looks, for another player). An approximation:
// between two points the table interpolates the whole stack instead of walking it, up to 18 10-bit PQ codes
// off at 65 points for the shipped stack. The player itself reads it from a 129-point table built on the GPU
// (render/look_table.h), with the exact stack as a fallback. A stack of a single 17- or 33-point LUT is
// redone at 65 points without error.
CubeLut compose_luts(std::span<const CubeLut* const> luts, std::span<const double> mixes,
                     int size = kLutMaxSize);

// The .cube text of a LUT (TITLE, LUT_3D_SIZE, then the points, red fastest), readable again by parse_cube to
// within 1e-6.
std::string write_cube(const CubeLut& lut);

// The text of a libplacebo //!TEXTURE block (rgba32f, linear, clamped edges) named `name`, data included.
std::string lut_texture_block(const CubeLut& lut, std::string_view name);

// The LUT entries that are never used: some HDR LUTs return (0, 0, 0) for colors outside their input gamut (a
// third of the cube for "HDR grading base"). Interpolation between a valid area and this black darkens pixels
// near the edge; these entries (black output for an input that is not) are copied from the nearest valid
// neighbor. Returns the number of entries replaced.
std::size_t fill_unreachable(CubeLut& lut);

// The trilinear lookup of the texture (like the look hook): point c, clamped to [0, 1]³, falls at c × (size −
// 1) in the grid.
std::array<float, 3> sample_lut(const CubeLut& lut, const std::array<float, 3>& c);

// The neutral LUT (identity) of `size` points.
CubeLut identity_lut(int size);

// A LUT whose name or title has one of the whole words "pq", "hdr", "hdr10", "st2084", "2084", "bt2020" or
// "rec2020" expects PQ BT.2020 (graded for HDR); any other is read as an SDR BT.709 LUT ("look_2020" is a
// dated SDR LUT).
bool look_is_pq(std::string_view name, std::string_view title);

}  // namespace kirari::render
