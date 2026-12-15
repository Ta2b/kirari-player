// Le facteur d'interpolation ; le contrat est dans factor.h.
#include "chain/plan/factor.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "core/charconv.h"

namespace kirari::app::play {

bool valid_factor(Factor factor) {
  if (factor.den == 1) return limits::kRifeFactor.contains(factor.num);
  return factor.den == 2 && factor.num % 2 == 1 && factor.num >= 3 && factor.num < 2 * limits::kRifeFactor.hi;
}

std::optional<Factor> parse_factor(std::string_view text) {
  Factor factor;
  const std::size_t point = text.find_first_of(".,");
  if (point == std::string_view::npos) {
    const auto whole = core::parse_int(text);
    if (!whole) return std::nullopt;
    factor.num = *whole;
  } else {
    const auto whole = core::parse_int(text.substr(0, point));
    const std::string_view fraction = text.substr(point + 1);
    if (!whole || (fraction != "5" && fraction != "0")) return std::nullopt;
    factor = fraction == "5" ? Factor{.num = 2 * *whole + 1, .den = 2} : Factor{.num = *whole, .den = 1};
  }
  if (!valid_factor(factor)) return std::nullopt;
  return factor;
}

std::string factor_log(Factor factor) {
  if (factor.den <= 1 || factor.num % factor.den == 0)
    return std::format("×{}", factor.num / std::max(factor.den, 1));
  const long centi = std::lround(100.0 * factor.num / factor.den);
  if (centi % 10 == 0) return std::format("×{},{}", centi / 100, centi % 100 / 10);
  return std::format("×{},{:02}", centi / 100, centi % 100);
}

}  // namespace kirari::app::play
