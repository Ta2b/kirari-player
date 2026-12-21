// The chain's texts for the interface; the contract is in chain_labels.h.
#include "app/play/ui/chain_labels.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

std::string_view label(Preset preset) {
  return i18n::tr_view(label_key(preset));
}

// The menu's names (auto_config.h: chain_level), so that the assistant and the menu name the same level:
// Tier::Fast is the Fast level, Tier::Quality the Quality level: the names follow the menu's.
std::string_view tier_label(Tier tier) {
  switch (tier) {
    case Tier::Economy:
      return i18n::tr("Economy");
    case Tier::Fast:
      return i18n::tr("Fast");
    case Tier::Normal:
      return i18n::tr("Normal");
    case Tier::Quality:
      return i18n::tr("Quality");
    case Tier::Ultra:
      return i18n::tr("Ultra");
  }
  return i18n::tr("Normal");
}

std::string_view tier_summary(Tier tier) {
  switch (tier) {
    case Tier::Economy:
      return i18n::tr(
          "HDR grade only: upscaling and interpolation stay off, the card keeps up with any video.");
    case Tier::Fast:
      return i18n::tr("HDR grade, upscaling from 540p and interpolation up to the display refresh rate.");
    case Tier::Normal:
      return i18n::tr("HDR grade, upscaling from 720p and interpolation up to the display refresh rate.");
    case Tier::Quality:
    case Tier::Ultra:
      return i18n::tr(
          "HDR grade, upscaling from the source up to 1080p with the finest models, and interpolation "
          "up to the display refresh rate.");
  }
  return {};
}

std::string factor_text(Factor factor) {
  if (factor.den == 2 && factor.num % 2 != 0)
    return std::format("×{}{}5", factor.num / 2, i18n::decimal_point());
  if (factor.den <= 1 || factor.num % factor.den == 0)
    return std::format("×{}", factor.num / std::max(factor.den, 1));
  // An Auto factor (fine step or exact fraction of a fixed-rate screen): two decimals, "×3.44".
  const long centi = std::lround(100.0 * factor.num / factor.den);
  return std::format("×{}{}{:02}", centi / 100, i18n::decimal_point(), centi % 100);
}

}  // namespace kirari::app::play
