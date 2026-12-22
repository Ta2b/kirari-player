// The chain's texts for the interface; the contract is in chain_labels.h.
#include "app/play/ui/chain_labels.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <string>
#include <vector>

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

std::string tier_summary(Tier tier, int display_height, const PlaySettings& settings, bool hdr_screen) {
  const bool stages = tier != Tier::Economy;
  std::vector<std::string> played;
  if (settings.grade && hdr_screen) played.emplace_back(i18n::tr("HDR grade"));
  if (settings.temporal_fix != TemporalFix::Off) played.emplace_back(i18n::tr("temporal stabilization"));
  if (stages && settings.auto_sharper)
    played.push_back(
        tier >= Tier::Quality
            ? std::string(i18n::tr("upscaling from the source up to 1080p with the finest models"))
            : i18n::tr_format("upscaling from {}", resolution_text(level_work_height(tier, display_height))));
  if (stages && settings.auto_smoother)
    played.emplace_back(i18n::tr("interpolation up to the display refresh rate"));
  std::string list;
  for (const std::string& part : played) list += (list.empty() ? "" : ", ") + part;
  std::string out = list.empty() ? std::string() : i18n::tr_format("Auto plays: {}.", list);
  if (!stages && (settings.auto_sharper || settings.auto_smoother)) {
    if (!out.empty()) out += ' ';
    out += i18n::tr("Upscaling and interpolation stay off: the card keeps up with any video.");
  }
  return out;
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
