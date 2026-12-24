// HDR output and the grade's peak, decided from the peak the display announces (screen/host_facts.h reads
// it). Pure rules: the reading stays on the display side, the decision here (deciding apart from executing).
#pragma once

#include <functional>
#include <optional>
#include <string>

#include "chain/plan/chain_settings.h"

namespace kirari::app::play {

// The grade's "automatic" peak: the display's bounded to 200-4000 nits (a 310-nit HDR display does not get a
// 400 target; a 3000-nit television is used); 1000 if unknown.
int auto_peak_nits(std::optional<double> detected);
// HDR follows the system, without a setting: the output is HDR10 when the display receives it (Windows or the
// compositor enabled it) and its peak reaches kMinHdrPeakNits. Below that, a display that calls itself HDR
// but lacks the light for highlights (300 nits): the image stays in SDR, graded. HDR turned off in the system
// on an HDR display: SDR too. --sdr forces SDR.
inline constexpr double kMinHdrPeakNits = 350.0;
bool system_hdr(std::optional<double> peak_nits);
// The wanted HDR output (Video > General): Auto follows system_hdr; On takes HDR as soon as the system
// receives it (peak_nits known), even under kMinHdrPeakNits; Off and --sdr (forced_sdr) keep SDR.
bool hdr_wanted(HdrMode mode, bool forced_sdr, std::optional<double> peak_nits);
// The output the screen opens in, before any video: hdr_wanted. The peak is only read (read_peak, a few
// milliseconds) when the answer depends on it. Opened in HDR10 whatever they say, a driver that offers it on
// an SDR desktop would switch the display to HDR, then back at the first video.
bool opening_hdr(HdrMode mode, bool forced_sdr, const std::function<std::optional<double>()>& read_peak);
// Why hdr_wanted refused, for the log: what the launch or the setting asks, before what the system lacks.
std::string sdr_cause(HdrMode mode, bool forced_sdr);

}  // namespace kirari::app::play
