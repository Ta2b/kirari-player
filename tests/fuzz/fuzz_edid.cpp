// The screen's EDID (read by the driver, as the screen gives it): arbitrary bytes, CTA-861 and DisplayID
// extension blocks included, read without crashing or reading outside the buffer.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "app/play/screen/display_edid.h"
#include "fuzz_check.h"
#include "fuzz_targets.h"

int kirari::fuzz::edid(const std::uint8_t* data, std::size_t size) {
  // A copy at the exact size: ASan sees any read beyond it.
  const std::vector<std::uint8_t> edid(data, data + size);
  const kirari::app::play::DisplayFacts facts = kirari::app::play::parse_edid(edid);
  // This peak sets the HDR grade: finite and bounded (the highest CTA-861 byte gives 12,540).
  if (facts.peak_nits) {
    kirari::fuzz::require(std::isfinite(*facts.peak_nits), "une luminance de crête lue est finie");
    kirari::fuzz::require(*facts.peak_nits > 0.0 && *facts.peak_nits <= 12'600.0,
                          "une luminance de crête lue est positive et bornée");
  }
  return 0;
}
