// The interpolation factor: its form (whole or half), its bounds and its text. Read from the command line
// (--rife-factor), from play.toml and from the menu; the chain takes it as is.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "core/profile.h"

namespace kirari::app::play {

namespace limits {
inline constexpr core::Range<int> kRifeFactor{0, 10};
}  // namespace limits

// What rife_factor holds in Auto, where it is only a switch: the display decides the multiplier, beyond ×10
// too (top_factor, chain_shape.h).
inline constexpr int kAutoFactor = limits::kRifeFactor.hi;

// Default interpolation: ×3. On the RTX 4070 Ti, a moving pair costs 2 RIFE at 720p and 3 SPAN, about 31 ms
// out of 41.7: 8 frames skipped over 25 s of opening, against 304 at ×4.
inline constexpr int kDefaultRifeFactor = 3;

// An interpolation factor written "3", "1.5" or "1,5": num / den, den being 1 or 2 (a half: odd num from 3 to
// 19). Nothing outside 0 to 10 or for another fraction.
struct Factor {
  int num = 0;
  int den = 1;
  friend bool operator==(const Factor&, const Factor&) = default;
};
std::optional<Factor> parse_factor(std::string_view text);
// Is the factor allowed (0 or 1: no interpolation)?
bool valid_factor(Factor factor);
// The factor for a log, in English like the rest of the log, whatever the interface language: "×3", "×2.5",
// "×3.44".
std::string factor_log(Factor factor);

}  // namespace kirari::app::play
