// The GLSL of an image's light (source_light.h), checked against pl_render_image by grade_pass_gpu_test.cpp.
#include "render/source_light.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <string_view>

namespace kirari::render {
namespace {

// The transfers an SDR source or target may carry: the exponent of the power, and what goes around it.
struct Transfer {
  double exponent = 2.2;
  bool srgb = false;  // straight near black
};

std::optional<Transfer> sdr_transfer(pl_color_transfer transfer) {
  switch (transfer) {
    case PL_COLOR_TRC_SRGB:
      return Transfer{.exponent = 2.4, .srgb = true};
    case PL_COLOR_TRC_BT_1886:
    case PL_COLOR_TRC_GAMMA24:
      return Transfer{.exponent = 2.4};
    case PL_COLOR_TRC_GAMMA18:
      return Transfer{.exponent = 1.8};
    case PL_COLOR_TRC_GAMMA20:
      return Transfer{.exponent = 2.0};
    case PL_COLOR_TRC_GAMMA22:
      return Transfer{.exponent = 2.2};
    case PL_COLOR_TRC_GAMMA26:
      return Transfer{.exponent = 2.6};
    case PL_COLOR_TRC_GAMMA28:
      return Transfer{.exponent = 2.8};
    default:
      return std::nullopt;
  }
}

// Black and white of a color space, 1 being 203 nits; libplacebo's sentinel of an infinite contrast is 0.
struct Range {
  double lo = 0.0;
  double hi = 1.0;
};

Range range_of(const pl_color_space& space) {
  float lo = 0.0F;
  float hi = 1.0F;
  pl_nominal_luma_params params{};
  params.color = &space;
  params.metadata = PL_HDR_METADATA_HDR10;
  params.scaling = PL_HDR_NITS;
  params.out_min = &lo;
  params.out_max = &hi;
  pl_color_space_nominal_luma_ex(&params);
  return {.lo = lo <= PL_COLOR_HDR_BLACK ? 0.0 : static_cast<double>(lo) / PL_COLOR_SDR_WHITE,
          .hi = static_cast<double>(hi) / PL_COLOR_SDR_WHITE};
}

// BT.1886 as a × (code + b)^2.4.
struct Bt1886 {
  double a = 1.0;
  double b = 0.0;
};

Bt1886 bt1886(const Range& range) {
  const double lb = std::pow(range.lo, 1.0 / 2.4);
  const double lw = std::pow(range.hi, 1.0 / 2.4);
  return {.a = std::pow(lw - lb, 2.4), .b = lb / (lw - lb)};
}

// The statements that turn `c`, codes, into light, and back.
std::string decode(const pl_color_space& space, const Transfer& transfer) {
  const Range range = range_of(space);
  std::string out = "    c = max(c, 0.0);\n";
  if (space.transfer == PL_COLOR_TRC_BT_1886) {
    const auto [a, b] = bt1886(range);
    return out + std::format("    c = {:.9e} * pow(c + {:.9e}, vec3(2.4));\n", a, b);
  }
  if (transfer.srgb)
    out += "    c = mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), lessThan(vec3(0.04045), c));\n";
  else
    out += std::format("    c = pow(c, vec3({:.9e}));\n", transfer.exponent);
  return out + std::format("    c = {:.9e} * c + {:.9e};\n", range.hi - range.lo, range.lo);
}

std::string encode(const pl_color_space& space, const Transfer& transfer) {
  const Range range = range_of(space);
  if (space.transfer == PL_COLOR_TRC_BT_1886) {
    const auto [a, b] = bt1886(range);
    return std::format("    c = pow({:.9e} * max(c, 0.0), vec3(1.0 / 2.4)) - {:.9e};\n", 1.0 / a, b);
  }
  std::string out =
      std::format("    c = max({:.9e} * (c - {:.9e}), 0.0);\n", 1.0 / (range.hi - range.lo), range.lo);
  if (transfer.srgb)
    return out +
           "    c = mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, lessThanEqual(vec3(0.0031308), "
           "c));\n";
  return out + std::format("    c = pow(c, vec3({:.9e}));\n", 1.0 / transfer.exponent);
}

// The statement that takes `c` from one set of primaries to the other; nothing if they are the same.
std::string convert(pl_color_primaries from, pl_color_primaries to) {
  if (from == to) return {};
  const pl_matrix3x3 m = pl_get_color_mapping_matrix(pl_raw_primaries_get(from), pl_raw_primaries_get(to),
                                                     PL_INTENT_RELATIVE_COLORIMETRIC);
  std::string out = "    c = mat3(";
  for (int column = 0; column < 3; ++column)
    for (int row = 0; row < 3; ++row)
      out += std::format("{:.9e}{}", m.m[row][column], column == 2 && row == 2 ? ") * c;\n" : ", ");
  return out;
}

// The renderer would only change curves and primaries between these spaces (completed by
// pl_color_space_infer_map): neither the range of the light nor the gamut needs a mapping.
bool plain(const pl_color_space& source, const pl_color_space& target) {
  const pl_raw_primaries& from = *pl_raw_primaries_get(source.primaries);
  const Range in = range_of(source);
  const Range out = range_of(target);
  return !pl_color_space_is_hdr(&source) && pl_raw_primaries_equal(&source.hdr.prim, &from) &&
         pl_primaries_superset(&target.hdr.prim, &from) &&
         pl_cie_xy_equal(&target.hdr.prim.white, &from.white) &&
         std::abs(in.lo - out.lo) * PL_COLOR_SDR_WHITE < 1e-4 && in.hi <= out.hi;
}

constexpr std::string_view kSdrLight =
    "    const mat3 to2020 = mat3(0.6274040, 0.0690970, 0.0163916,\n"
    "                             0.3292820, 0.9195400, 0.0880132,\n"
    "                             0.0433136, 0.0113612, 0.8955950);\n"
    "    return to2020 * (pow(clamp(c, 0.0, 1.0), vec3(kg_sdr_gamma)) * kg_sdr_white);\n";

}  // namespace

std::string encoded_light_glsl(bool sdr) {
  return std::format("vec3 kg_source(vec3 c) {{\n{}}}\n", sdr ? kSdrLight : "    return kg_nits(c);\n");
}

std::optional<std::string> source_light_glsl(pl_color_space source, pl_color_space target) {
  const bool sdr = target.transfer != PL_COLOR_TRC_PQ;
  pl_color_space_infer_map(&source, &target);
  if (sdr && pl_color_space_equal(&source, &target)) return encoded_light_glsl(true);
  const std::optional<Transfer> from = sdr_transfer(source.transfer);
  if (!from || !plain(source, target)) return std::nullopt;
  std::string body = decode(source, *from) + convert(source.primaries, target.primaries);
  if (!sdr) {
    body += std::format("    return {:.1f} * c;\n", PL_COLOR_SDR_WHITE);
  } else {
    const std::optional<Transfer> to = sdr_transfer(target.transfer);
    if (!to) return std::nullopt;
    body += encode(target, *to);
    body += kSdrLight;
  }
  return std::format("vec3 kg_source(vec3 c) {{\n{}}}\n", body);
}

}  // namespace kirari::render
