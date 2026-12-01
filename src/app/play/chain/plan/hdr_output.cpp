// La sortie HDR et la crête du grade ; le contrat est dans hdr_output.h.
#include "app/play/chain/plan/hdr_output.h"

#include <algorithm>
#include <cmath>

namespace kirari::app::play {

static_assert(limits::kTrueHdrPeak.lo == static_cast<int>(kMinHdrPeakNits));  // un seul seuil (P3.66)

bool system_hdr(std::optional<double> peak_nits) {
  return peak_nits && std::isfinite(*peak_nits) && *peak_nits >= kMinHdrPeakNits;
}

bool hdr_wanted(HdrMode mode, bool forced_sdr, std::optional<double> peak_nits) {
  if (forced_sdr || mode == HdrMode::Off) return false;
  if (mode == HdrMode::On) return peak_nits && std::isfinite(*peak_nits) && *peak_nits > 0.0;
  return system_hdr(peak_nits);
}

int auto_peak_nits(std::optional<double> detected) {
  constexpr double kUnknown = 1000.0;
  constexpr double kLow = 200.0;
  constexpr double kHigh = static_cast<double>(limits::kTrueHdrPeak.hi);  // B37-09 : 4000
  if (!detected || !std::isfinite(*detected) || *detected <= 0.0) return static_cast<int>(kUnknown);
  return static_cast<int>(std::lround(std::clamp(*detected, kLow, kHigh)));
}
}  // namespace kirari::app::play
