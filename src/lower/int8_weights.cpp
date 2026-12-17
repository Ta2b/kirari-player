#include "lower/int8_weights.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "lower/int8.h"

namespace kirari::lower {
namespace {

// Do the values of [first, last) fall on the INT8 grid of this scale? Up to a float16 rounding (2^-10 of the
// value: a float16 model stores q × scale in half floats); a wrong scale leaves gaps of half a grid step
// (1/254 of amax at least).
bool on_grid(const std::vector<float>& values, std::size_t first, std::size_t last, float scale, float amax) {
  constexpr float kHalfSubnormalError = 0x1p-25F;
  for (std::size_t k = first; k < last; ++k) {
    const float rebuilt = quant_round(values[k], scale);
    const float tolerance =
        std::max({std::ldexp(std::fabs(values[k]), -10), std::ldexp(amax, -21), kHalfSubnormalError});
    if (!(std::fabs(rebuilt - values[k]) <= tolerance)) return false;
  }
  return true;
}

float max_abs(const std::vector<float>& values, std::size_t first, std::size_t last) {
  float amax = 0.0F;
  for (std::size_t k = first; k < last; ++k) amax = std::max(amax, std::fabs(values[k]));
  return amax;
}

// The weights of a rank-4 Conv, finite: the number of output channels, otherwise 0.
std::size_t channels_of(const Value& weights) {
  if (weights.type == DataType::I64 || weights.dims.size() != 4 || weights.f.empty()) return 0;
  const auto cout = static_cast<std::size_t>(weights.dims[0]);
  if (cout == 0 || weights.f.size() % cout != 0) return 0;
  if (std::ranges::any_of(weights.f, [](float v) { return !std::isfinite(v); })) return 0;
  return cout;
}

// A channel's INT8 scale: amax / k for the first k (from 128 to 1) that puts the whole channel on the grid.
// 128 first: a channel whose largest absolute value is -128 × scale (rounding saturating at 127 rules out a
// +128, on_grid refuses it).
std::optional<float> int8_scale(const std::vector<float>& values, std::size_t first, std::size_t last) {
  const float amax = max_abs(values, first, last);
  if (!(amax > 0.0F)) return 1.0F;
  for (int k = 128; k >= 1; --k) {
    const float scale = amax / static_cast<float>(k);
    if (on_grid(values, first, last, scale, amax)) return scale;
  }
  return std::nullopt;
}

}  // namespace

std::optional<Int8Weights> recover_int8_weights(const Value& weights) {
  const std::size_t cout = channels_of(weights);
  if (cout == 0) return std::nullopt;
  const std::size_t per_channel = weights.f.size() / cout;
  Int8Weights out;
  out.scale.assign(cout, 1.0F);
  out.bytes.resize(weights.f.size());
  for (std::size_t c = 0; c < cout; ++c) {
    const std::size_t first = c * per_channel;
    const std::size_t last = first + per_channel;
    const std::optional<float> scale = int8_scale(weights.f, first, last);
    if (!scale) return std::nullopt;
    out.scale[c] = *scale;
    for (std::size_t k = first; k < last; ++k) {
      const auto q = static_cast<std::int32_t>(round_to_int8(weights.f[k] / *scale));
      out.bytes[k] = static_cast<std::uint8_t>(q & 0xFF);
    }
  }
  return out;
}

}  // namespace kirari::lower
