// Les textes de la chaîne pour l'interface ; le contrat est dans chain_labels.h.
#include "app/play/ui/chain_labels.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "chain/plan/free_engines.h"

namespace kirari::app::play {

std::string_view label(Preset preset) {
  return i18n::tr_view(label_key(preset));
}
std::string_view label(Priority priority) {
  return i18n::tr_view(label_key(priority));
}

// Les noms du menu (auto_config.h : chain_level), pour que l'assistant et le menu disent le même niveau :
// Tier::Fast est le niveau Rapide, Tier::Quality le niveau Qualité : les noms suivent ceux du menu.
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
      return i18n::tr("HDR grade, upscaling from 540p and interpolation up to ×2.");
    case Tier::Normal:
      return i18n::tr("HDR grade, upscaling from 720p and interpolation up to ×3.");
    case Tier::Quality:
    case Tier::Ultra:
      return i18n::tr(
          "HDR grade, upscaling from the source up to 1080p with the finest models, and interpolation "
          "up to ×4.");
  }
  return {};
}

std::string factor_text(Factor factor) {
  if (factor.den == 2) return std::format("×{}{}5", factor.num / 2, i18n::decimal_point());
  if (factor.den <= 1 || factor.num % factor.den == 0)
    return std::format("×{}", factor.num / std::max(factor.den, 1));
  // Un facteur de l'Auto (palier fin ou fraction exacte d'un écran fixe) : deux décimales, « ×3,44 ».
  const long centi = std::lround(100.0 * factor.num / factor.den);
  return std::format("×{}{}{:02}", centi / 100, i18n::decimal_point(), centi % 100);
}

std::string free_refusal(MotionEngine engine) {
  if (free_instants_limit(engine) == 0)
    return i18n::tr_format("{} cannot compute at a free instant", label(engine));
  return {};
}

}  // namespace kirari::app::play
