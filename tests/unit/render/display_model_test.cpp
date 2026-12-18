// The display model (render/display_model.h): KWin's scale, peak in content units, limiter curve of an OLED
// panel.
#include "render/display_model.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using Catch::Matchers::WithinRel;
using kirari::render::DisplayModel;

TEST_CASE("Display model: KWin's peak in content units", "[render][display]") {
  // SDR brightness at 300: the content's 203 white is displayed at 300; a displayed peak of 1000 is targeted
  // at 677.
  const DisplayModel kwin{.panel_peak_nits = 1000.0, .reference_nits = 300.0};
  CHECK_THAT(kwin.scale(), WithinRel(300.0 / 203.0, 1e-9));
  CHECK_THAT(kwin.content_peak_nits(), WithinRel(1000.0 * 203.0 / 300.0, 1e-9));
  // Reference at 203 (or Windows): nothing changes.
  CHECK_THAT(DisplayModel{.panel_peak_nits = 800.0}.content_peak_nits(), WithinRel(800.0, 1e-9));
}

TEST_CASE("Display model: limiter of an OLED panel, peak held by an LCD", "[render][display]") {
  const auto qd = kirari::render::default_abl(1016.0, true);
  CHECK_THAT(qd.at(0), WithinRel(1016.0, 1e-9));
  CHECK_THAT(qd.at(1), WithinRel(460.0, 1e-9));
  CHECK_THAT(qd.at(4), WithinRel(261.0, 1e-9));
  CHECK(kirari::render::oled_abl_ratio(0.01) == kirari::render::oled_abl_ratio(0.02));
  // Decreasing between two measurements.
  CHECK(kirari::render::oled_abl_ratio(0.05) < 1.0);
  CHECK(kirari::render::oled_abl_ratio(0.05) > 460.0 / 1016.0);
  CHECK(kirari::render::oled_abl_ratio(0.3) < kirari::render::oled_abl_ratio(0.25));
  for (const double nits : kirari::render::default_abl(1000.0, false)) CHECK(nits == 1000.0);
}

// The curve is scaled to the panel's peak, as the header says. Before, an 800 cd/m² OLED received at full
// field the 261 of a 1016 QD-OLED, and too high a MaxFALL.
TEST_CASE("Display model: an OLED's limiter follows its peak (C41-06)", "[render][display]") {
  const auto woled = kirari::render::default_abl(800.0, true);
  CHECK(woled.at(0) == 800.0);
  CHECK_THAT(woled.at(4), WithinRel(800.0 * 261.0 / 1016.0, 1e-9));
  const auto bright = kirari::render::default_abl(1500.0, true);
  CHECK_THAT(bright.at(4), WithinRel(1500.0 * 261.0 / 1016.0, 1e-9));
}

TEST_CASE("The --hdr-metadata option: the announced maximum is the content's peak", "[render][display]") {
  const kirari::render::KwinHint kde = kirari::render::kwin_hint(1000.0, 300.0);
  CHECK(kde.max_content_nits == 1000.0);
  CHECK_THAT(kde.panel_peak_nits, Catch::Matchers::WithinAbs(1477.8, 0.1));
  const kirari::render::KwinHint identity = kirari::render::kwin_hint(1000.0, 203.0);
  CHECK_THAT(identity.panel_peak_nits, Catch::Matchers::WithinAbs(1000.0, 1e-9));
  CHECK(identity.max_content_nits == 1000.0);
}

TEST_CASE("contract: k = 1.305, C_pk = 766, MaxFALL = 197 in content units", "[render][display]") {
  // KDE at 265 nits of reference on a 1000 OLED: the limiter's full screen (1000 × 261 / 1016 = 257) is 197
  // in content units.
  kirari::render::DisplayContract c{.reference_nits = 265.0, .panel_peak_nits = 1000.0};
  c.oled = true;
  c.abl = kirari::render::default_abl(c.panel_peak_nits, c.oled);
  CHECK_THAT(c.k(), WithinRel(265.0 / 203.0, 1e-9));
  CHECK_THAT(c.content_peak_nits(), WithinRel(766.0, 1e-3));
  CHECK_THAT(c.abl.back(), WithinRel(1000.0 * 261.0 / 1016.0, 1e-9));
  CHECK_THAT(c.content_frame_average_nits(), WithinRel(196.8, 0.01));
  CHECK(c.abl.front() == 1000.0);
  // An LCD panel holds its peak over any area.
  for (const double nits : kirari::render::default_abl(600.0, false)) CHECK(nits == 600.0);
}

TEST_CASE("v2 contract metadata: C_pk announced, MaxFALL and black in content units", "[render][display]") {
  kirari::render::DisplayContract c{.reference_nits = 265.0, .panel_peak_nits = 1000.0};
  c.oled = true;
  c.min_nits = 0.0005 * 265.0 / 203.0;
  c.abl = kirari::render::default_abl(c.panel_peak_nits, c.oled);
  const kirari::render::ContractMetadata meta = kirari::render::contract_metadata(c);
  CHECK_THAT(meta.max_luma, WithinRel(766.0, 1e-3));
  CHECK(meta.max_cll == meta.max_luma);
  CHECK_THAT(meta.max_fall, WithinRel(196.8, 0.01));
  CHECK_THAT(meta.min_luma, WithinRel(0.0005, 1e-9));
  CHECK(meta.primaries == kirari::render::kDisplayP3);  // without EDID primaries
  c.primaries = kirari::render::Chromaticities{0.68, 0.30, 0.25, 0.71, 0.15, 0.06, 0.3135, 0.3291};
  CHECK(kirari::render::contract_metadata(c).primaries == *c.primaries);
}

TEST_CASE("limiter: the curve goes from the peak to the full field the display reports (C11-04)",
          "[render][display]") {
  // 800-nit WOLED, 150 at full field: from 800 at 2% to 150 at 100%, always decreasing.
  const auto woled = kirari::render::abl_to_full_frame(800.0, 150.0);
  CHECK_THAT(woled.front(), WithinRel(800.0, 1e-9));
  CHECK_THAT(woled.back(), WithinRel(150.0, 1e-9));
  for (std::size_t i = 1; i < woled.size(); ++i) CHECK(woled[i] < woled[i - 1]);
  // The reference QD-OLED curve comes back with its own ends.
  const auto qd = kirari::render::abl_to_full_frame(1016.0, 261.0);
  CHECK_THAT(qd[1], WithinRel(460.0, 1e-6));
  CHECK_THAT(qd[3], WithinRel(310.0, 1e-6));
  // A full field at the peak (LCD) or unknown: the peak everywhere.
  for (const double nits : kirari::render::abl_to_full_frame(600.0, 600.0)) CHECK(nits == 600.0);
  for (const double nits : kirari::render::abl_to_full_frame(600.0, 0.0)) CHECK(nits == 600.0);
}
