// Le facteur d'interpolation ; le contrat est dans factor.h.
#include "app/play/chain/plan/factor.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <system_error>

#include "app/play/i18n/i18n.h"
#include "core/charconv.h"

namespace kirari::app::play {

namespace {

std::optional<int> whole_number(std::string_view text) {
  int value = 0;
  const auto [end, error] = core::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
  return value;
}

}  // namespace

bool valid_factor(Factor factor) {
  if (factor.den == 1) return limits::kRifeFactor.contains(factor.num);
  return factor.den == 2 && factor.num % 2 == 1 && factor.num >= 3 && factor.num < 2 * limits::kRifeFactor.hi;
}

std::optional<Factor> parse_factor(std::string_view text) {
  Factor factor;
  const std::size_t point = text.find_first_of(".,");
  if (point == std::string_view::npos) {
    const auto whole = whole_number(text);
    if (!whole) return std::nullopt;
    factor.num = *whole;
  } else {
    const auto whole = whole_number(text.substr(0, point));
    const std::string_view fraction = text.substr(point + 1);
    if (!whole || (fraction != "5" && fraction != "0")) return std::nullopt;
    factor = fraction == "5" ? Factor{.num = 2 * *whole + 1, .den = 2} : Factor{.num = *whole, .den = 1};
  }
  if (!valid_factor(factor)) return std::nullopt;
  return factor;
}

std::string factor_text(Factor factor) {
  if (factor.den == 2) return std::format("×{}{}5", factor.num / 2, i18n::decimal_point());
  if (factor.den <= 1 || factor.num % factor.den == 0)
    return std::format("×{}", factor.num / std::max(factor.den, 1));
  // Un facteur de l'Auto (palier fin ou fraction exacte d'un écran fixe) : deux décimales, « ×3,44 ».
  const long centi = std::lround(100.0 * factor.num / factor.den);
  return std::format("×{}{}{:02}", centi / 100, i18n::decimal_point(), centi % 100);
}

}  // namespace kirari::app::play
