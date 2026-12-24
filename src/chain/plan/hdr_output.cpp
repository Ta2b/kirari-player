// HDR output and the grade's peak; the contract is in hdr_output.h.
#include "chain/plan/hdr_output.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace kirari::app::play {

static_assert(limits::kTrueHdrPeak.lo == static_cast<int>(kMinHdrPeakNits));  // a single threshold

bool system_hdr(std::optional<double> peak_nits) {
  return peak_nits && std::isfinite(*peak_nits) && *peak_nits >= kMinHdrPeakNits;
}

bool hdr_wanted(HdrMode mode, bool forced_sdr, std::optional<double> peak_nits) {
  if (forced_sdr || mode == HdrMode::Off) return false;
  if (mode == HdrMode::On) return peak_nits && std::isfinite(*peak_nits) && *peak_nits > 0.0;
  return system_hdr(peak_nits);
}

bool opening_hdr(HdrMode mode, bool forced_sdr, const std::function<std::optional<double>()>& read_peak) {
  if (forced_sdr || mode == HdrMode::Off) return false;
  return hdr_wanted(mode, forced_sdr, read_peak());
}

std::string sdr_cause(HdrMode mode, bool forced_sdr) {
  if (forced_sdr) return "--sdr";
  if (mode == HdrMode::Off) return "setting off";
  if (mode == HdrMode::On) return "setting on, system HDR missing or off";
  return std::format("setting auto, system HDR missing, off or below {} nits", kMinHdrPeakNits);
}

int auto_peak_nits(std::optional<double> detected) {
  constexpr double kUnknown = 1000.0;
  constexpr double kLow = 200.0;
  constexpr double kHigh = static_cast<double>(limits::kTrueHdrPeak.hi);  // 4000
  if (!detected || !std::isfinite(*detected) || *detected <= 0.0) return static_cast<int>(kUnknown);
  return static_cast<int>(std::lround(std::clamp(*detected, kLow, kHigh)));
}
}  // namespace kirari::app::play
