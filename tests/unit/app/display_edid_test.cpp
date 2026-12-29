#include "app/play/screen/display_edid.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <spdlog/spdlog.h>

#if defined(__linux__)
#include <drm/drm.h>
#include <drm/drm_mode.h>
#endif

#include "../../support/scratch_dir.h"
#include "app/play/screen/display_contract.h"
#include "app/play/screen/display_gpu.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/system_peak.h"
#include "app/play/screen/wayland_output.h"
#include "french_ui.h"

using namespace kirari::app::play;
using Catch::Approx;
using Catch::Matchers::WithinAbs;

namespace {

// EDID of the reference 4K QD-OLED (MSI MAG 272U E16, CND 0x8CD7): base block, CTA-861 (static HDR: PQ, max
// content 1037 nits, average 265, black code 2), DisplayID 1.x (timings only, no 0x21 block).
constexpr std::array<std::uint8_t, 384> kQdOledEdid{
    0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x0d, 0xc4, 0xd7, 0x8c, 0x01, 0x01, 0x01, 0x01, 0x0a,
    0x24, 0x01, 0x04, 0xb5, 0x3b, 0x21, 0x78, 0xfb, 0x00, 0xf5, 0xaf, 0x4e, 0x40, 0xb7, 0x25, 0x0f, 0x50,
    0x54, 0x25, 0x4f, 0x00, 0x3b, 0x80, 0x81, 0x80, 0x95, 0x00, 0xb3, 0x00, 0xd1, 0xc0, 0xd1, 0xfc, 0x01,
    0x01, 0x01, 0x01, 0x4d, 0xd0, 0x00, 0xa0, 0xf0, 0x70, 0x3e, 0x80, 0x30, 0x20, 0x35, 0x00, 0x4e, 0x4d,
    0x21, 0x00, 0x00, 0x1a, 0x00, 0x00, 0x00, 0xfd, 0x0c, 0x64, 0xa5, 0x83, 0x83, 0xa0, 0x01, 0x0a, 0x20,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x4d, 0x41, 0x47, 0x20, 0x32, 0x37, 0x32,
    0x55, 0x20, 0x45, 0x31, 0x36, 0x0a, 0x00, 0x00, 0x00, 0xff, 0x00, 0x0a, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x02, 0x81, 0x02, 0x03, 0x36, 0x61, 0x46, 0x03, 0x12, 0x04,
    0x2f, 0x90, 0x3f, 0x23, 0x09, 0x07, 0x07, 0x83, 0x01, 0x00, 0x00, 0xe2, 0x00, 0xea, 0x74, 0x1a, 0x00,
    0x00, 0x03, 0x03, 0x64, 0xa5, 0x00, 0xa0, 0x8c, 0x02, 0x4d, 0x02, 0xa5, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0xe3, 0x05, 0xc0, 0x01, 0xe6, 0x06, 0x05, 0x01, 0x8c, 0x4d, 0x02, 0x56, 0x5e, 0x00, 0xa0, 0xa0,
    0xa0, 0x29, 0x50, 0x30, 0x20, 0x35, 0x00, 0x4e, 0x4d, 0x21, 0x00, 0x00, 0x1a, 0x6f, 0xc2, 0x00, 0xa0,
    0xa0, 0xa0, 0x55, 0x50, 0x30, 0x20, 0x35, 0x00, 0x4e, 0x4d, 0x21, 0x00, 0x00, 0x1a, 0xa4, 0x9c, 0x80,
    0xa0, 0x70, 0x38, 0x59, 0x40, 0x30, 0x20, 0x35, 0x00, 0x4e, 0x4d, 0x21, 0x00, 0x00, 0x1a, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xd3, 0x70, 0x12, 0x79, 0x03, 0x00, 0x03, 0x01, 0x3c, 0x7f, 0x9c, 0x01, 0x04, 0xff, 0x0e, 0x9f, 0x00,
    0x2f, 0x80, 0x1f, 0x00, 0x6f, 0x08, 0x27, 0x00, 0x05, 0x00, 0x09, 0x00, 0xa9, 0x5f, 0x02, 0x04, 0xff,
    0x0e, 0x9f, 0x00, 0x2f, 0x80, 0x1f, 0x00, 0x6f, 0x08, 0xc4, 0x00, 0x05, 0x00, 0x09, 0x00, 0x3d, 0x11,
    0x01, 0x04, 0xff, 0x09, 0x9f, 0x00, 0x2f, 0x80, 0x1f, 0x00, 0x9f, 0x05, 0x76, 0x00, 0x02, 0x00, 0x04,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x33, 0x90,
};

// A minimal EDID followed by a DisplayID 2.0 extension whose 0x21 block says AMOLED.
std::vector<std::uint8_t> oled_edid() {
  std::vector<std::uint8_t> edid(256, 0);
  edid[0] = 0x00;
  edid[1] = 0xFF;
  edid[128] = 0x70;  // DisplayID
  edid[129] = 0x20;  // version 2.0
  edid[130] = 3 + 29;
  std::vector<std::uint8_t> block(3 + 29, 0);
  block[0] = 0x21;
  block[2] = 29;
  block[0x1E] = 0b0'010'0'101;  // technologie AMOLED (bits 6:4), profondeur native (bits 2:0)
  block[0x1C] = 0x66;           // black 0.0001 nit as a half float (0x068E)
  block[0x1D] = 0x06;
  for (std::size_t i = 0; i < block.size(); ++i) edid[133 + i] = block[i];
  return edid;
}

}  // namespace

TEST_CASE("EDID of the reference QD-OLED: known model, OLED", "[app][display]") {
  kirari::app::play::FrenchUi french;
  const DisplayFacts d = parse_edid(kQdOledEdid);
  CHECK(d.vrr_min_hz == 100);  // 0xFD descriptor: 100 to 165 Hz
  // The AMD FreeSync block of its CTA says 100 to 165 Hz.
  CHECK(d.vrr_range == DisplayFacts::VrrRange{.min_hz = 100, .max_hz = 165});
  CHECK(d.vrr_floor_hz() == 100);
  CHECK(d.name == "MAG 272U E16");
  CHECK(d.manufacturer == "CND");
  CHECK(d.product == 0x8CD7);
  CHECK(d.pq);
  REQUIRE(d.peak_nits);
  CHECK(*d.peak_nits == Approx(1037.0).epsilon(0.01));
  REQUIRE(d.frame_average_nits);
  CHECK(*d.frame_average_nits == Approx(265.0).epsilon(0.01));
  REQUIRE(d.min_code);
  CHECK(*d.min_code == 2);
  CHECK_FALSE(d.displayid_oled);
  CHECK(d.source == OledSource::KnownModel);
  CHECK(d.panel == "QD-OLED");
  CHECK(d.oled);
  CHECK(describe(d).find("QD-OLED (modèle connu)") != std::string::npos);
}

// The compositor or the driver may have turned VRR off on a display that supports it (vrr_armed).
TEST_CASE("Display line: VRR says what the display supports, not what is on", "[app][display]") {
  kirari::app::play::FrenchUi french;
  DisplayFacts d = parse_edid(kQdOledEdid);
  d.vrr = true;
  d.vrr_armed = false;
  CHECK(describe(d).ends_with(" · VRR pris en charge"));
  d.vrr = false;
  CHECK(describe(d).ends_with(" · pas de VRR"));
}

TEST_CASE("Heuristic: black code ≤ 2 and a full-screen limiter give OLED, otherwise not", "[app][display]") {
  kirari::app::play::FrenchUi french;
  std::array<std::uint8_t, 384> edid = kQdOledEdid;
  // Another model (name and product id changed) with the same measurements: the heuristic alone.
  edid[10] = 0x00;
  for (std::size_t i = 54; i + 18 <= 126; i += 18) {
    if (edid[i + 3] == 0xFC) edid[i + 5] = 'X';
  }
  const DisplayFacts same = parse_edid(edid);
  CHECK(same.source == OledSource::Heuristic);
  CHECK(same.oled);
  // Black code 10: not OLED.
  for (std::size_t i = 128; i + 6 < 256; ++i) {
    if (edid[i] == 0xE6 && edid[i + 1] == 0x06) edid[i + 6] = 10;
  }
  CHECK_FALSE(parse_edid(edid).oled);
}

TEST_CASE("DisplayID 2.0, block 0x21: AMOLED is definitive", "[app][display]") {
  kirari::app::play::FrenchUi french;
  const DisplayFacts d = parse_edid(oled_edid());
  REQUIRE(d.displayid_oled);
  CHECK(*d.displayid_oled);
  CHECK(d.oled);
  CHECK(d.source == OledSource::DisplayId);
  REQUIRE(d.min_nits);
  CHECK(*d.min_nits < 0.001);
}

TEST_CASE("EDID too short: OLED unknown", "[app][display]") {
  kirari::app::play::FrenchUi french;
  CHECK(parse_edid(std::span<const std::uint8_t>(kQdOledEdid).first(64)).source == OledSource::Unknown);
}

TEST_CASE("EDID: primaries from bytes 0x19 to 0x22", "[app][display]") {
  const DisplayFacts d = parse_edid(kQdOledEdid);
  REQUIRE(d.primaries);
  CHECK_THAT(d.primaries->rx, WithinAbs(0.6836, 1e-4));
  CHECK_THAT(d.primaries->ry, WithinAbs(0.3047, 1e-4));
  CHECK_THAT(d.primaries->gx, WithinAbs(0.2500, 1e-4));
  CHECK_THAT(d.primaries->gy, WithinAbs(0.7148, 1e-4));
  CHECK_THAT(d.primaries->bx, WithinAbs(0.1475, 1e-4));
  CHECK_THAT(d.primaries->by, WithinAbs(0.0615, 1e-4));
  CHECK_THAT(d.primaries->wx, WithinAbs(0.3135, 1e-4));
  CHECK_THAT(d.primaries->wy, WithinAbs(0.3291, 1e-4));
}

TEST_CASE("Display contract: KWin, then SDL's headroom, then the EDID", "[app][display]") {
  const DisplayFacts d = parse_edid(kQdOledEdid);
  // KDE dimmed: reference 83, no peak set, SDL headroom 4 → peak 332.
  const auto dim = contract_of(d, KwinOutput{.reference = 83.0}, 4.0);
  CHECK(dim.reference_nits == 83.0);
  CHECK(dim.from_compositor);
  CHECK_THAT(dim.panel_peak_nits, WithinAbs(332.0, 1e-9));
  CHECK(dim.oled);
  CHECK(dim.primaries == d.primaries);
  for (const double nits : dim.abl) CHECK(nits <= dim.panel_peak_nits);
  // The peak set in KDE wins over the headroom.
  CHECK(contract_of(d, KwinOutput{.peak_override = 900.0, .reference = 203.0}, 4.0).panel_peak_nits == 900.0);
  // Without KWin or headroom: the EDID and 203.
  const auto bare = contract_of(d, std::nullopt, 1.0);
  CHECK(bare.reference_nits == 203.0);
  CHECK_FALSE(bare.from_compositor);
  CHECK(bare.panel_peak_nits == d.peak_nits.value_or(1000.0));
  CHECK(describe(dim).find("reference 83 nits (KDE") != std::string::npos);
  CHECK(describe(dim).find("peak 332 nits (SDL headroom") != std::string::npos);
  // Nothing read (lavapipe under Xvfb, screen without an HDR EDID): the log says default values.
  const std::string defaults = describe(contract_of(DisplayFacts{}, std::nullopt, 1.0));
  CHECK(defaults.find("reference 203 nits (default") != std::string::npos);
  CHECK(defaults.find("peak 1000 nits (default") != std::string::npos);
  CHECK(describe(bare).find("nits (EDID") != std::string::npos);
}

TEST_CASE("F22-04: DisplayID technology 000b (unspecified) leaves OLED to the other sources",
          "[app][display]") {
  std::vector<std::uint8_t> edid = oled_edid();
  edid[133 + 0x1E] = 0b0'000'0'101;  // unspecified
  CHECK_FALSE(parse_edid(edid).displayid_oled);
  edid[133 + 0x1E] = 0b0'001'0'101;  // LCD: said
  const DisplayFacts lcd = parse_edid(edid);
  REQUIRE(lcd.displayid_oled);
  CHECK_FALSE(*lcd.displayid_oled);
}

TEST_CASE("DisplayID 2.0: an infinite or absurd luminance is not kept (A11-05)", "[app][display]") {
  std::vector<std::uint8_t> edid = oled_edid();
  edid[133 + 0x1A] = 0x00;  // peak: half-float 0x7C00, infinity
  edid[133 + 0x1B] = 0x7C;
  const DisplayFacts d = parse_edid(edid);
  CHECK_FALSE(d.peak_nits.has_value());  // before: an infinite peak, and the output stayed in SDR on Windows
  REQUIRE(d.min_nits);                   // the black, plausible, stays read
  edid[133 + 0x1A] = 0xFF;               // 0x7BFF: 65,504 nits, beyond PQ
  edid[133 + 0x1B] = 0x7B;
  CHECK_FALSE(parse_edid(edid).peak_nits.has_value());
  edid[133 + 0x1A] = 0xD0;  // 0x63D0: 1,000 nits
  edid[133 + 0x1B] = 0x63;
  REQUIRE(parse_edid(edid).peak_nits);
  CHECK(*parse_edid(edid).peak_nits == 1000.0);
}

TEST_CASE("KWin: the entry of the connected display goes before that of an old display on the port (A11-04)",
          "[app][display]") {
  // Two screens have known DP-1: the old one, HDR active, peak set to 1500; the one plugged in there, at 400.
  const std::string json = R"([{"name":"outputs","data":[
    {"connectorName":"DP-1","edidIdentifier":"SAM 29187 0 12 2022 0","highDynamicRange":true,
     "maxPeakBrightnessOverride":1500,"sdrBrightness":250},
    {"connectorName":"DP-1","edidIdentifier":"MSI 15066 16843009 30 2023 0","highDynamicRange":false,
     "maxPeakBrightnessOverride":400,"sdrBrightness":180}]}])";
  CHECK(kwin_edid_key("MSI", 0x3ADA) == "MSI 15066");
  CHECK(kwin_edid_key("", 1).empty());
  const auto mine = parse_kwin_output(json, "DP-1", "MSI 15066");
  REQUIRE(mine);
  CHECK(mine->peak_override == 400.0);
  CHECK(mine->reference == 180.0);
  // Without a key, or a key unknown to KWin: the previous rule (HDR active, otherwise the first).
  CHECK(parse_kwin_output(json, "DP-1")->peak_override == 1500.0);
  CHECK(parse_kwin_output(json, "DP-1", "GSM 1")->peak_override == 1500.0);
  // "MSI 1506" is not "MSI 15066".
  CHECK(parse_kwin_output(json, "DP-1", "MSI 1506")->peak_override == 1500.0);
  CHECK_FALSE(parse_kwin_output(json, "DP-2", "MSI 15066"));
}

TEST_CASE("KWin: the brightness slider scales the reference white", "[app][display]") {
  const auto output = [](std::string_view keys) {
    return parse_kwin_output(
        std::format(R"([{{"name":"outputs","data":[{{"connectorName":"DP-1",)"
                    R"("edidIdentifier":"CND 36055 0 1 2025 0","highDynamicRange":true,{}}}]}}])",
                    keys),
        "DP-1", "CND 36055");
  };
  const auto half = output(R"("maxPeakBrightnessOverride":1000,"sdrBrightness":300,"brightness":0.5)");
  REQUIRE(half);
  CHECK(half->this_screen);
  REQUIRE(half->reference);
  CHECK_THAT(*half->reference, WithinAbs(152.5, 1e-9));  // 5 + 295 × 0.5
  // The peak set in KDE is reached: 1331 nits of content are 1000 on the panel.
  CHECK_THAT(contract_of(DisplayFacts{}, half, 1000.0 / 152.5).content_peak_nits(),
             WithinAbs(1000.0 * 203.0 / 152.5, 1e-6));
  // Slider at the top, or absent from an older file: the white as set. At the bottom, 5 nits.
  CHECK(output(R"("sdrBrightness":300,"brightness":1)")->reference == 300.0);
  CHECK(output(R"("sdrBrightness":300)")->reference == 300.0);
  CHECK(output(R"("sdrBrightness":300,"brightness":0)")->reference == 5.0);
  // Another screen's entry on the port says so.
  CHECK_FALSE(parse_kwin_output(R"({"connectorName":"DP-1","edidIdentifier":"SAM 1 2"})", "DP-1", "CND 36055")
                  ->this_screen);
}

TEST_CASE("Display contract: the window changes display, the contract follows the new EDID (A11-01)",
          "[app][display]") {
  DisplayFacts oled = parse_edid(kQdOledEdid);
  oled.connector.clear();  // no connector: KWin is not read, the test does not depend on the machine
  DisplayFacts lcd;
  lcd.peak_nits = 600.0;
  lcd.oled = false;
  ContractWatch watch(nullptr, oled, spdlog::default_logger());
  const auto first = watch.tick();
  REQUIRE(first);
  CHECK(first->oled);
  CHECK(first->panel_peak_nits == oled.peak_nits.value_or(1000.0));
  CHECK_FALSE(watch.tick());  // nothing changed
  watch.set_display(lcd);
  const auto moved = watch.tick();
  REQUIRE(moved);  // before: the same contract, that of the opening screen
  CHECK_FALSE(moved->oled);
  CHECK(moved->panel_peak_nits == 600.0);
  CHECK_FALSE(moved->primaries.has_value());
  // A screen change also asks to read the system peak again, once.
  CHECK(watch.take_peak_change());
  CHECK_FALSE(watch.take_peak_change());
}

namespace {

// A base EDID 1.4 whose 0xFD descriptor says min to max Hz; continuous: byte 0x18, bit 0.
std::vector<std::uint8_t> base_edid(int min_hz, int max_hz, bool continuous, std::size_t blocks = 1) {
  std::vector<std::uint8_t> edid(128 * blocks, 0);
  for (std::size_t i = 1; i < 7; ++i) edid[i] = 0xFF;
  edid[0x12] = 1;
  edid[0x13] = 4;
  edid[0x18] = continuous ? 0x01 : 0x00;
  edid[0x21] = 0x50;  // approximate D65 white, irrelevant here
  const std::size_t at = 54;
  edid[at + 3] = 0xFD;
  edid[at + 5] = static_cast<std::uint8_t>(min_hz);
  edid[at + 6] = static_cast<std::uint8_t>(max_hz);
  edid[at + 10] = 0x01;
  return edid;
}

// A CTA-861 extension that only contains the vendor-specific block `payload`.
void add_cta_vendor(std::vector<std::uint8_t>& edid, std::size_t block,
                    const std::vector<std::uint8_t>& payload) {
  const std::size_t at = 128 * block;
  edid[at] = 0x02;
  edid[at + 1] = 0x03;
  edid[at + 2] = static_cast<std::uint8_t>(4 + 1 + payload.size());
  edid[at + 4] = static_cast<std::uint8_t>((3U << 5U) | payload.size());
  for (std::size_t i = 0; i < payload.size(); ++i) edid[at + 5 + i] = payload[i];
}

}  // namespace

TEST_CASE("VRR: the capability comes from the EDID, never from a fixed range", "[app][display]") {
  SECTION("a fixed 60 Hz display (56 to 76 Hz, non-continuous frequency) is not VRR") {
    const DisplayFacts d = parse_edid(base_edid(56, 76, false));
    CHECK_FALSE(d.vrr_range.has_value());
    CHECK(d.vrr_min_hz == 56);  // the descriptor stays read, for the floor
  }
  SECTION("a narrow range, even continuous, is not VRR") {
    CHECK_FALSE(parse_edid(base_edid(59, 61, true)).vrr_range.has_value());
  }
  SECTION("EDID 1.4 with continuous frequency: the 0xFD descriptor") {
    CHECK(parse_edid(base_edid(48, 144, true)).vrr_range ==
          DisplayFacts::VrrRange{.min_hz = 48, .max_hz = 144});
  }
  SECTION("the maximum beyond 255 Hz (byte 4 offset)") {
    std::vector<std::uint8_t> edid = base_edid(48, 105, true);
    edid[54 + 4] = 0x02;
    CHECK(parse_edid(edid).vrr_range == DisplayFacts::VrrRange{.min_hz = 48, .max_hz = 360});
  }
  SECTION("AMD FreeSync block, without continuous frequency") {
    std::vector<std::uint8_t> edid = base_edid(56, 76, false, 2);
    add_cta_vendor(edid, 1, {0x1A, 0x00, 0x00, 0x01, 0x01, 40, 75});
    CHECK(parse_edid(edid).vrr_range == DisplayFacts::VrrRange{.min_hz = 40, .max_hz = 75});
  }
  SECTION("HDMI 2.1 HF-VSDB: 10-bit VRRmin and VRRmax") {
    std::vector<std::uint8_t> edid = base_edid(24, 60, false, 2);
    // OUI C4-5D-D8, version, TMDS, two flag bytes, ALLM…, then VRRmin 48 and VRRmax 0x120 (288).
    add_cta_vendor(
        edid, 1,
        {0xD8, 0x5D, 0xC4, 0x01, 0x78, 0x00, 0x00, 0x00, static_cast<std::uint8_t>(0x40 | 48), 0x20});
    CHECK(parse_edid(edid).vrr_range == DisplayFacts::VrrRange{.min_hz = 48, .max_hz = 288});
  }
  SECTION("DisplayID 2.0, block 0x2B: goes before the others") {
    std::vector<std::uint8_t> edid = base_edid(48, 144, true, 3);
    add_cta_vendor(edid, 1, {0x1A, 0x00, 0x00, 0x01, 0x01, 40, 75});
    const std::size_t at = 256;
    edid[at] = 0x70;
    edid[at + 1] = 0x20;
    edid[at + 2] = 3 + 6;
    edid[at + 5] = 0x2B;
    edid[at + 7] = 6;
    edid[at + 8 + 2] = 30;    // minimum
    edid[at + 8 + 3] = 0x3F;  // maximum − 1 = 0x13F: 320 Hz
    edid[at + 8 + 4] = 0x01;
    CHECK(parse_edid(edid).vrr_range == DisplayFacts::VrrRange{.min_hz = 30, .max_hz = 320});
  }
}

TEST_CASE("Window's display: two displays of the same model are no longer confused (A11-03)", "[app][edid]") {
  using kirari::app::play::DisplayFacts;
  using kirari::app::play::pick_display;
  DisplayFacts left;
  left.connector = "card1-DP-1";
  left.name = "MAG 272U";
  left.peak_nits = 1000.0;
  left.vrr_armed = true;
  DisplayFacts right = left;
  right.connector = "card1-DP-2";
  right.vrr_armed = false;
  DisplayFacts tv;
  tv.connector = "card1-HDMI-A-1";
  tv.name = "LG TV";
  tv.peak_nits = 800.0;
  const std::vector<DisplayFacts> found{left, right, tv};

  // The model name alone: before, the first (DP-1) won, with its VRR armed, even for the window on DP-2. The
  // common EDID stays, the output is unknown.
  const auto same = pick_display(found, "MAG 272U 27\"");
  REQUIRE(same);
  CHECK(same->peak_nits == 1000.0);
  CHECK(same->connector.empty());
  CHECK_FALSE(same->vrr_armed);
  // The named connector decides.
  CHECK(pick_display(found, "DP-2")->connector == "card1-DP-2");
  CHECK(pick_display(found, "MAG 272U (DP-2)")->vrr_armed == false);
  CHECK(pick_display(found, "DP-1")->connector == "card1-DP-1");
  // "DP-1" is not read inside "DP-10": no recognised name among several screens, unknown rather than the
  // first one's peak and VRR (E22-02).
  CHECK_FALSE(pick_display({left, tv}, "DP-10"));
  CHECK_FALSE(pick_display(found, "Generic PnP Monitor"));
  DisplayFacts other_card = left;
  other_card.connector = "card0-DP-1";
  other_card.name = "LG TV";
  CHECK_FALSE(pick_display({left, other_card}, "DP-1"));  // the same output on two cards, no name matches
  // A single model: its connector and its state, as before.
  CHECK(pick_display(found, "LG TV")->connector == "card1-HDMI-A-1");
  CHECK(pick_display({tv}, "n'importe quoi")->connector == "card1-HDMI-A-1");
  CHECK_FALSE(pick_display({}, "DP-1"));
  // The VRR capability is the output's: two outputs that disagree make it unknown, agreeing ones keep it
  // (D22-08).
  left.vrr = true;
  right.vrr = false;
  CHECK_FALSE(pick_display({left, right}, "MAG 272U 27\"")->vrr.has_value());
  right.vrr = true;
  CHECK(pick_display({left, right}, "MAG 272U 27\"")->vrr == true);
}

// A KVM, an adapter or a virtual screen gives no EDID: the only one that reads is the other screen's.
TEST_CASE("Window's display: a named output whose EDID does not read is unknown, not the other display",
          "[app][edid]") {
  using kirari::app::play::DisplayFacts;
  using kirari::app::play::pick_display;
  DisplayFacts oled;
  oled.connector = "card1-DP-1";
  oled.name = "MAG 272U";
  oled.oled = true;
  oled.peak_nits = 1037.0;
  CHECK_FALSE(pick_display({oled}, "HDMI-A-1"));
  CHECK_FALSE(pick_display({oled}, "Unknown (HDMI-A-1)"));
  CHECK_FALSE(pick_display({oled}, "DP-10"));
  CHECK_FALSE(pick_display({oled}, "eDP-1"));
  CHECK_FALSE(pick_display({oled}, "Virtual-1"));
  CHECK_FALSE(pick_display({oled}, "HEADLESS-2"));
  CHECK(pick_display({oled}, "DP-1")->connector == "card1-DP-1");
  // A name that is not an output: the only screen that reads.
  for (const char* name : {"", "Generic PnP Monitor", "HDP-1000 27\"", "HDMI-0", "DP-0", "LCD-27"}) {
    INFO(name);
    CHECK(pick_display({oled}, name)->connector == "card1-DP-1");
  }
  // Windows says the screen by its instance.
  DisplayFacts plugged = oled;
  plugged.connector = "DISPLAY\\GSM5B08\\5&2A0B3E4C&0&UID4352";
  CHECK_FALSE(pick_display({plugged}, "Generic PnP Monitor", "\\\\?\\DISPLAY#XXX0000#1&2#{x}"));
  CHECK(pick_display({plugged}, "Generic PnP Monitor"));
  plugged.connector = "monitor0";  // SetupAPI gave no instance to compare
  CHECK(pick_display({plugged}, "Generic PnP Monitor", "\\\\?\\DISPLAY#XXX0000#1&2#{x}"));
}

TEST_CASE("Display contract: under Windows the peak follows the system's SDR white, not 203 (A11-06)",
          "[app][edid]") {
  using kirari::app::play::contract_of;
  using kirari::app::play::DisplayFacts;
  using kirari::app::play::sdr_white_nits_of;
  // 800-nit screen, Windows SDR slider at 400 nits: SDL gives a headroom of 2 and a white of 5.0 (400 / 80).
  // Before: 2 × 203 = 406 nits, half the screen's peak.
  const double white = sdr_white_nits_of(5.0F, true);
  CHECK(white == 400.0);
  CHECK(contract_of(DisplayFacts{}, std::nullopt, 2.0, white).panel_peak_nits == 800.0);
  CHECK(contract_of(DisplayFacts{}, std::nullopt, 2.0).panel_peak_nits == 406.0);
  // Outside Windows the property does not have that meaning: unknown, the content reference as before.
  CHECK(sdr_white_nits_of(5.0F, false) == 0.0);
  CHECK(sdr_white_nits_of(0.0F, true) == 0.0);
  // KDE keeps control: its reference and its peak come first.
  const auto kde = contract_of(DisplayFacts{}, kirari::app::play::KwinOutput{.reference = 100.0}, 3.0, 0.0);
  CHECK(kde.panel_peak_nits == 300.0);
}

TEST_CASE("HDR headroom: a slide goes by eighths of a stop", "[display_edid]") {
  CHECK(headroom_step(1.0) == 1.0);
  for (const double set : {2.0, 4.0, 16.0}) CHECK(headroom_step(set) == Catch::Approx(set));
  // Just above SDR white: still above it, otherwise HDR would go off and on during the slide.
  CHECK(headroom_step(1.02) > 1.0);
  std::vector<double> seen;
  for (double headroom = 1.1; headroom < 3.2; headroom += 0.005) {
    const double step = headroom_step(headroom);
    CHECK(step <= headroom + 1e-6);
    CHECK(step > headroom * 0.916);
    if (seen.empty() || seen.back() != step) seen.push_back(step);
  }
  CHECK(seen.size() == 13);
}

TEST_CASE("Content peak without a calibrated peak: each system's rule (A11-12)", "[app][edid]") {
  using kirari::app::play::PeakFacts;
  using kirari::app::play::uncalibrated_peak_nits;
  // Outside Windows: the headroom × 203, nothing without HDR.
  CHECK_FALSE(uncalibrated_peak_nits({.sdl_hdr = false, .headroom = 4.0}));
  CHECK(uncalibrated_peak_nits({.sdl_hdr = true, .headroom = 4.0}) == Catch::Approx(812.0));
  // Windows, HDR seen by SDL: the headroom × the slider's SDR white (800-nit screen, white at 400: headroom
  // 2), bounded from below by the EDID's peak.
  CHECK(
      uncalibrated_peak_nits({.windows = true, .sdl_hdr = true, .headroom = 2.0, .sdr_white_nits = 400.0}) ==
      Catch::Approx(800.0));
  CHECK(uncalibrated_peak_nits({.windows = true,
                                .sdl_hdr = true,
                                .headroom = 2.0,
                                .sdr_white_nits = 200.0,
                                .edid_peak = 1000.0}) == Catch::Approx(1000.0));
  // Windows, HDR SDL does not see (headroom of 1.00 with Vulkan): the EDID, otherwise 600; nothing if Windows
  // does not report HDR active, even with an EDID announcing a peak.
  CHECK(uncalibrated_peak_nits({.windows = true, .system_hdr_active = true, .edid_peak = 1000.0}) ==
        Catch::Approx(1000.0));
  CHECK(uncalibrated_peak_nits({.windows = true, .system_hdr_active = true}) == Catch::Approx(600.0));
  CHECK_FALSE(uncalibrated_peak_nits({.windows = true, .edid_peak = 1000.0}));
}

// KWin publishes a maximum of 200 nits over a white it lowers by software: a headroom of 1.94 on an SDR
// output at half brightness.
TEST_CASE("KDE with HDR off: the headroom of a dimmed SDR screen is not HDR", "[app][edid]") {
  using kirari::app::play::kwin_hdr;
  using kirari::app::play::peak_of;
  CHECK_FALSE(peak_of({.sdl_hdr = true, .headroom = 1.94, .system_hdr_active = false}));
  CHECK_FALSE(peak_of({.sdl_hdr = true, .headroom = 1.94, .system_hdr_active = false, .system_peak = 700.0}));
  // This screen's entry in KWin's file decides, in both directions.
  const auto entry = [](bool hdr, bool this_screen) {
    return std::optional(KwinOutput{.hdr = hdr, .this_screen = this_screen});
  };
  CHECK(kwin_hdr(entry(false, true), true) == std::optional(false));
  CHECK(kwin_hdr(entry(true, true), true) == std::optional(true));
  CHECK(kwin_hdr(entry(true, true), false) == std::optional(true));
  // Without it (another compositor, another screen's entry on the port), SDL decides as before; that entry
  // only tells of an HDR SDL does not see.
  CHECK_FALSE(kwin_hdr(std::nullopt, true).has_value());
  CHECK_FALSE(kwin_hdr(entry(false, false), true).has_value());
  CHECK(kwin_hdr(entry(true, false), false) == std::optional(true));
  CHECK(peak_of({.sdl_hdr = true, .headroom = 4.0})->nits == Catch::Approx(812.0));
}

#ifdef __linux__
namespace {
// A variable of the session, given back at the end.
class SessionVariable {
 public:
  SessionVariable(const char* name, const std::string& value) : name_(name) {
    if (const char* before = std::getenv(name); before != nullptr) before_ = before;
    ::setenv(name, value.c_str(), 1);
  }
  ~SessionVariable() {
    if (before_)
      ::setenv(name_, before_->c_str(), 1);
    else
      ::unsetenv(name_);
  }
  SessionVariable(const SessionVariable&) = delete;
  SessionVariable& operator=(const SessionVariable&) = delete;

 private:
  const char* name_;
  std::optional<std::string> before_;
};
}  // namespace

// The file of a Plasma session where HDR was off stays when the same screen then runs HDR under Hyprland.
TEST_CASE("KWin's file left by another session does not turn HDR off", "[app][edid]") {
  using kirari::app::play::kde_session;
  using kirari::app::play::kwin_config_stamp;
  using kirari::app::play::kwin_hdr;
  using kirari::app::play::read_kwin_output;
  const kirari::test::ScratchDir config("kwin");
  std::ofstream(config / "kwinoutputconfig.json")
      << R"([{"name":"outputs","data":[{"connectorName":"DP-1","edidIdentifier":"MSI 15066 1 30 2023 0",)"
         R"("highDynamicRange":false,"maxPeakBrightnessOverride":400,"sdrBrightness":180}]}])";
  const SessionVariable home("XDG_CONFIG_HOME", config.path().string());
  for (const char* desktop : {"Hyprland", "GNOME", "ubuntu:GNOME", "gamescope", "sway", "KDEish", ""}) {
    INFO(desktop);
    const SessionVariable session("XDG_CURRENT_DESKTOP", desktop);
    const auto left = read_kwin_output("card1-DP-1", "MSI 15066");
    CHECK_FALSE(left);
    CHECK_FALSE(kwin_hdr(left, true));
    CHECK_FALSE(kwin_config_stamp());
    CHECK_FALSE(kde_session());
  }
  for (const char* desktop : {"KDE", "plasma-mobile:KDE"}) {
    INFO(desktop);
    const SessionVariable session("XDG_CURRENT_DESKTOP", desktop);
    const auto current = read_kwin_output("card1-DP-1", "MSI 15066");
    CHECK(kwin_hdr(current, true) == std::optional(false));
    CHECK(kwin_config_stamp());
    CHECK(kde_session());
  }
}

// The screen has just been replaced on the same port, and KWin has not written its entry yet.
TEST_CASE("KWin: the settings of an old display on the port are not the connected one's", "[app][edid]") {
  using kirari::app::play::read_kwin_output;
  using kirari::app::play::system_peak_nits;
  const kirari::test::ScratchDir config("kwin-replaced");
  const SessionVariable home("XDG_CONFIG_HOME", config.path().string());
  const SessionVariable session("XDG_CURRENT_DESKTOP", "KDE");
  std::ofstream(config / "kwinoutputconfig.json")
      << R"([{"name":"outputs","data":[{"connectorName":"DP-1","edidIdentifier":"MSI 15066 1 30 2023 0",)"
         R"("highDynamicRange":true,"maxPeakBrightnessOverride":1500,"sdrBrightness":300},)"
         R"({"connectorName":"DP-2","highDynamicRange":true,"sdrBrightness":300}]}])";
  const auto old = read_kwin_output("card1-DP-1", "GSM 1");
  REQUIRE(old);
  CHECK_FALSE(old->peak_override);
  CHECK_FALSE(old->reference);
  CHECK(old->hdr);  // still tells of an HDR SDL does not see
  CHECK_FALSE(system_peak_nits("card1-DP-1", 4.0, nullptr, "GSM 1"));
  // Its own entry, an unknown EDID, or an entry that names no screen: read as before.
  CHECK(read_kwin_output("card1-DP-1", "MSI 15066")->peak_override == 1500.0);
  CHECK(read_kwin_output("card1-DP-1", "")->peak_override == 1500.0);
  CHECK(read_kwin_output("card1-DP-2", "GSM 1")->reference == 300.0);
}
#endif

TEST_CASE("KDE HDR that SDL does not see: the EDID's peak in content units (D22-02)", "[app][edid]") {
  using kirari::app::play::ContentPeak;
  using kirari::app::play::peak_of;
  using kirari::app::play::uncalibrated_peak_nits;
  // SDR brightness 300 in KDE (k = 300 / 203): a 1000-nit panel shows 1000 / k = 677 nits of content.
  CHECK(uncalibrated_peak_nits({.system_hdr_active = true, .edid_peak = 1000.0, .reference_nits = 300.0}) ==
        Catch::Approx(1000.0 * 203.0 / 300.0));
  // Without an EDID peak, the cautious 600 displayed nits, in the same units.
  CHECK(uncalibrated_peak_nits({.system_hdr_active = true, .reference_nits = 300.0}) ==
        Catch::Approx(600.0 * 203.0 / 300.0));
  // Without KWin's reference, the content reference: unchanged.
  CHECK(uncalibrated_peak_nits({.system_hdr_active = true, .edid_peak = 1000.0}) == Catch::Approx(1000.0));
  // Windows shows PQ as is: a reference never scales its EDID peak.
  CHECK(uncalibrated_peak_nits(
            {.windows = true, .system_hdr_active = true, .edid_peak = 1000.0, .reference_nits = 300.0}) ==
        Catch::Approx(1000.0));
  const auto peak = peak_of({.system_hdr_active = true, .edid_peak = 1000.0, .reference_nits = 300.0});
  REQUIRE(peak);
  CHECK(peak->source == ContentPeak::Source::Edid);
}

namespace {
// A minimal EDID: empty base block, then a CTA block with the static HDR data block (CTA-861 codes for the
// peak, the frame average and the black; 0: not given).
std::vector<std::uint8_t> edid_hdr_static(std::uint8_t max_cv, std::uint8_t fall_cv, std::uint8_t min_cv) {
  std::vector<std::uint8_t> e(256, 0);
  for (std::size_t i = 1; i < 7; ++i) e[i] = 0xFF;
  e[0x12] = 1;
  e[0x13] = 4;
  e[128] = 0x02;
  e[129] = 3;
  constexpr std::size_t at = 132;
  e[at] = (7U << 5U) | 6U;  // 6-byte extended block
  e[at + 1] = 0x06;         // HDR statique
  e[at + 2] = 0x04;         // PQ
  e[at + 3] = 0x01;         // type 1
  e[at + 4] = max_cv;
  e[at + 5] = fall_cv;
  e[at + 6] = min_cv;
  e[130] = static_cast<std::uint8_t>(at + 7);
  return e;
}
}  // namespace

TEST_CASE("Two-block EDID: the black comes from the block that gives the peak (C11-14)", "[app][display]") {
  using kirari::app::play::parse_edid;
  // CTA: peak 591 nits, black code 2; DisplayID 2.0: black 0.0001 nit and full field 200 nits. Before: the
  // CTA peak and the DisplayID black, two screens mixed.
  std::vector<std::uint8_t> edid = edid_hdr_static(114, 80, 2);
  edid.resize(384, 0);
  edid[256] = 0x70;  // DisplayID
  edid[257] = 0x20;  // version 2.0
  edid[258] = 3 + 29;
  std::vector<std::uint8_t> block(3 + 29, 0);
  block[0] = 0x21;
  block[2] = 29;
  block[0x18] = 0x40;  // full field 200 nits as a half float (0x5A40)
  block[0x19] = 0x5A;
  block[0x1C] = 0x8E;  // black 0.0001 nit as a half float (0x068E)
  block[0x1D] = 0x06;
  for (std::size_t i = 0; i < block.size(); ++i) edid[261 + i] = block[i];
  const auto d = parse_edid(edid);
  REQUIRE(d.cta_min_nits);
  REQUIRE(d.displayid_min_nits);
  CHECK(d.peak_nits == d.cta_peak_nits);
  CHECK(d.min_nits == d.cta_min_nits);
  REQUIRE(d.full_frame_nits);
  CHECK(*d.full_frame_nits == Approx(200.0));
}

TEST_CASE("OLED heuristic: a black code 0 without MaxFALL does not make an OLED (C11-03)", "[app][display]") {
  using kirari::app::play::OledSource;
  using kirari::app::play::parse_edid;
  // 600-nit LCD, neither MaxFALL nor black (bytes 0): before, "probably OLED" and the grade's true black.
  const auto lcd = parse_edid(edid_hdr_static(114, 0, 0));
  CHECK(lcd.pq);
  CHECK_FALSE(lcd.oled);
  CHECK(lcd.source == OledSource::Unknown);
  // Peak missing, black 0: unknown too.
  CHECK_FALSE(parse_edid(edid_hdr_static(0, 0, 0)).oled);
  // All three given: the heuristic decides. Average of 400 for 600: LCD; 283 for 600: OLED.
  const auto bright = parse_edid(edid_hdr_static(114, 96, 0));
  CHECK(bright.source == OledSource::Heuristic);
  CHECK_FALSE(bright.oled);
  const auto oled = parse_edid(edid_hdr_static(114, 80, 0));
  CHECK(oled.source == OledSource::Heuristic);
  CHECK(oled.oled);
}

TEST_CASE("Two-source EDID: the log shows the peak and black of each block (A11-11)", "[app][edid]") {
  using kirari::app::play::luminance_sources;
  // Only one block speaks: nothing to add to the log, but its value is kept aside.
  const DisplayFacts cta_only = parse_edid(kQdOledEdid);
  REQUIRE(cta_only.cta_peak_nits);
  CHECK(cta_only.cta_peak_nits == cta_only.peak_nits);
  CHECK_FALSE(cta_only.displayid_peak_nits);
  CHECK(luminance_sources(cta_only).empty());
  const DisplayFacts displayid_only = parse_edid(oled_edid());
  REQUIRE(displayid_only.displayid_min_nits);
  CHECK(displayid_only.displayid_min_nits == displayid_only.min_nits);
  CHECK(luminance_sources(displayid_only).empty());
  // Both speak, CTA then DisplayID: today the CTA peak and the DisplayID black.
  const DisplayFacts both{.peak_nits = 1000.0,
                          .min_nits = 0.0001,
                          .cta_peak_nits = 1000.0,
                          .cta_min_nits = 0.005,
                          .displayid_peak_nits = 950.0,
                          .displayid_min_nits = 0.0001};
  const std::string line = luminance_sources(both);
  CHECK(line.contains("CTA peak 1000 and DisplayID 950"));
  CHECK(line.contains("CTA black 0.00500 and DisplayID 0.00010"));
  CHECK(line.contains("kept peak 1000 and black 0.00010"));
  CHECK(line.contains("DisplayID first would give peak 950 and black 0.00010"));
  CHECK(kirari::app::play::describe_for_log(both).ends_with(line));
}

TEST_CASE(
    "Window's display: \"DP-1\" is not read in \"eDP-1\", two cards told apart by the name "
    "(B11-08)",
    "[app][edid]") {
  using kirari::app::play::DisplayFacts;
  using kirari::app::play::pick_display;
  DisplayFacts external;
  external.connector = "card1-DP-1";
  external.name = "MAG 272U";
  DisplayFacts laptop;
  laptop.connector = "card1-eDP-1";
  laptop.name = "Panel";
  // RTX laptop: the window on the internal screen. Before, "DP-1" was found in "eDP-1" and the first in the
  // list, the external screen, was taken.
  CHECK(pick_display({external, laptop}, "eDP-1")->connector == "card1-eDP-1");
  CHECK(pick_display({external, laptop}, "DP-1")->connector == "card1-DP-1");
  // Two cards, each with its own "DP-1": SDL does not say the card, the EDID name decides between them.
  DisplayFacts igpu;
  igpu.connector = "card0-DP-1";
  igpu.name = "LG TV";
  DisplayFacts dgpu;
  dgpu.connector = "card1-DP-1";
  dgpu.name = "MAG 272U";
  CHECK(pick_display({igpu, dgpu}, "MAG 272U (DP-1)")->connector == "card1-DP-1");
  CHECK(pick_display({igpu, dgpu}, "LG TV (DP-1)")->connector == "card0-DP-1");
}

TEST_CASE("Window's display under Windows: by its device, not by its name (B34-02, B37-08)", "[app][edid]") {
  using kirari::app::play::DisplayFacts;
  using kirari::app::play::monitor_instance_from_interface;
  using kirari::app::play::pick_display;
  // EnumDisplayDevices' interface path and SetupAPI's instance id: the same key.
  CHECK(monitor_instance_from_interface(
            "\\\\?\\DISPLAY#GSM5B08#5&2a0b3e4c&0&UID4352#{e6f07b5f-ee97-4a90-b076-33f57bf4eaa7}") ==
        "DISPLAY\\GSM5B08\\5&2A0B3E4C&0&UID4352");
  CHECK(monitor_instance_from_interface("DISPLAY\\GSM5B08\\5&2A0B3E4C&0&UID4352") ==
        "DISPLAY\\GSM5B08\\5&2A0B3E4C&0&UID4352");
  // Two screens of the same model, generic SDL name: before, the first in the registry, whatever the window's
  // screen (OLED and VRR from the other).
  DisplayFacts first;
  first.connector = "DISPLAY\\GSM5B08\\5&2A0B3E4C&0&UID4352";
  first.name = "LG ULTRAGEAR";
  first.oled = false;
  DisplayFacts second = first;
  second.connector = "DISPLAY\\GSM5B08\\5&2A0B3E4C&0&UID4353";
  second.oled = true;
  const auto picked =
      pick_display({first, second}, "Generic PnP Monitor",
                   "\\\\?\\DISPLAY#GSM5B08#5&2a0b3e4c&0&UID4353#{e6f07b5f-ee97-4a90-b076-33f57bf4eaa7}");
  REQUIRE(picked);
  CHECK(picked->oled);
  CHECK(picked->connector == second.connector);
  // An unknown path (virtual screen): the previous name rule.
  CHECK(pick_display({first, second}, "LG ULTRAGEAR", "\\\\?\\DISPLAY#XXX0000#1#{x}")->connector.empty());
}

TEST_CASE("DisplayID 1.x: its tags are not read like those of 2.0 (B11-11)", "[app][display]") {
  using kirari::app::play::OledSource;
  using kirari::app::play::parse_edid;
  // The same 0x21 "AMOLED" block as oled_edid(), in a section that calls itself DisplayID 1.3.
  std::vector<std::uint8_t> edid = oled_edid();
  edid[129] = 0x13;
  const auto d = parse_edid(edid);
  CHECK_FALSE(d.displayid_oled);
  CHECK(d.source != OledSource::DisplayId);
  CHECK(parse_edid(oled_edid()).source == OledSource::DisplayId);  // 2.0: read as before
}

TEST_CASE("Armed VRR read from DRM: missing property = unknown, never \"not armed\" (B11-01)",
          "[app][display]") {
  using kirari::app::play::vrr_armed_from;
  // Before: VRR_ENABLED, an atomic property, was missing for a descriptor without DRM_CLIENT_CAP_ATOMIC, and
  // read as 0, hence "not armed" in full screen under KDE with VRR engaged.
  CHECK_FALSE(vrr_armed_from(42, std::nullopt).has_value());
  CHECK(vrr_armed_from(42, 1) == true);
  CHECK(vrr_armed_from(42, 0) == false);
  CHECK(vrr_armed_from(0, std::nullopt) == false);  // output without a CRTC: nothing is armed
}

TEST_CASE("Display contract under Windows: the grade's peak (DXGI) goes before headroom × white (B11-10)",
          "[app][edid]") {
  using kirari::app::play::contract_of;
  using kirari::app::play::DisplayFacts;
  using Source = kirari::render::DisplayContract::PeakSource;
  // Windows HDR calibration at 950 nits, SDL says headroom 2 × white 400 = 800: a single source, the grade's.
  using kirari::app::play::ContentPeak;
  const auto c = contract_of(DisplayFacts{}, std::nullopt, 2.0, 400.0,
                             ContentPeak{.nits = 950.0, .source = ContentPeak::Source::Compositor});
  CHECK(c.panel_peak_nits == 950.0);
  CHECK(c.peak_source == Source::Compositor);
  CHECK(contract_of(DisplayFacts{}, std::nullopt, 2.0, 400.0).panel_peak_nits == 800.0);
  // An estimate (600 nits without EDID or headroom) is not called "Windows" in the log.
  const auto guessed = contract_of(DisplayFacts{}, std::nullopt, 1.0, 0.0,
                                   ContentPeak{.nits = 600.0, .source = ContentPeak::Source::Default});
  CHECK(guessed.panel_peak_nits == 600.0);
  CHECK(guessed.peak_source == Source::Default);
  CHECK(describe(guessed).find("peak 600 nits (default") != std::string::npos);
  const auto from_edid = contract_of(DisplayFacts{}, std::nullopt, 1.0, 0.0,
                                     ContentPeak{.nits = 1037.0, .source = ContentPeak::Source::Edid});
  CHECK(from_edid.peak_source == Source::Edid);
}

TEST_CASE("Peak under Windows: HDR Calibration counts even when SDL does not see HDR (C11-01)",
          "[app][edid]") {
  using kirari::app::play::ContentPeak;
  using kirari::app::play::peak_of;
  // HDR active in Windows, SDL returns a headroom of 1.00 (Vulkan), calibrated peak at 800, EDID at 1037.
  // Before: 1037.
  const auto calibrated = peak_of({.windows = true,
                                   .system_hdr_active = true,
                                   .edid_peak = 1037.0,
                                   .system_peak = 800.0,
                                   .system_full_frame = 250.0});
  REQUIRE(calibrated);
  CHECK(calibrated->nits == 800.0);
  CHECK(calibrated->source == ContentPeak::Source::Compositor);
  CHECK(calibrated->full_frame_nits == 250.0);
  // Without a calibrated peak: the EDID, then 600 by default, each with its source.
  const auto edid = peak_of({.windows = true, .system_hdr_active = true, .edid_peak = 1037.0});
  REQUIRE(edid);
  CHECK(edid->nits == 1037.0);
  CHECK(edid->source == ContentPeak::Source::Edid);
  const auto guessed = peak_of({.windows = true, .system_hdr_active = true});
  REQUIRE(guessed);
  CHECK(guessed->nits == 600.0);
  CHECK(guessed->source == ContentPeak::Source::Default);
  // SDL sees HDR: the headroom × the white, or the EDID when it wins.
  CHECK(peak_of({.windows = true, .sdl_hdr = true, .headroom = 2.0, .sdr_white_nits = 400.0})->source ==
        ContentPeak::Source::Headroom);
  // HDR off: nothing, even with a calibrated peak given.
  CHECK_FALSE(peak_of({.windows = true, .system_peak = 800.0}));
  // Linux: KDE's peak with SDL's HDR, otherwise the headroom × 203.
  CHECK(peak_of({.sdl_hdr = true, .headroom = 4.0, .system_peak = 700.0})->source ==
        ContentPeak::Source::Compositor);
  CHECK(peak_of({.sdl_hdr = true, .headroom = 4.0})->nits == Catch::Approx(812.0));
  CHECK_FALSE(peak_of({.sdl_hdr = false, .system_peak = 700.0}));
}

// Mutter publishes PQ's own range as the screen's: 10,000 nits over its white (203 under a brightness
// slider).
TEST_CASE("GNOME HDR: PQ's 10,000 nits are not the screen's peak", "[app][edid]") {
  using kirari::app::play::ContentPeak;
  using kirari::app::play::peak_of;
  const auto edid = peak_of({.sdl_hdr = true, .headroom = 10000.0 / 203.0, .edid_peak = 1037.0});
  REQUIRE(edid);
  CHECK(edid->nits == Catch::Approx(1037.0));
  CHECK(edid->source == ContentPeak::Source::Edid);
  // Without an HDR block in the EDID: the cautious value, not the 4000 nits auto_peak_nits would stop at.
  const auto unknown = peak_of({.sdl_hdr = true, .headroom = 10000.0 / 203.0});
  REQUIRE(unknown);
  CHECK(unknown->nits == Catch::Approx(600.0));
  CHECK(unknown->source == ContentPeak::Source::Default);
  // The slider halved: the headroom doubles, what is published stays PQ's ceiling.
  const auto dimmed =
      peak_of({.sdl_hdr = true, .headroom = 10000.0 / 101.5, .sdr_white_nits = 101.5, .edid_peak = 1037.0});
  REQUIRE(dimmed);
  CHECK(dimmed->nits == Catch::Approx(1037.0));
  // Hyprland publishes the screen's own maximum: unchanged, even where the EDID says another peak. KDE's
  // calibrated peak and Windows keep their rules.
  const auto hyprland = peak_of({.sdl_hdr = true, .headroom = 800.0 / 203.0, .edid_peak = 1037.0});
  REQUIRE(hyprland);
  CHECK(hyprland->nits == Catch::Approx(800.0));
  CHECK(hyprland->source == ContentPeak::Source::Headroom);
  CHECK(peak_of({.sdl_hdr = true, .headroom = 49.26, .edid_peak = 1037.0, .system_peak = 700.0})->nits ==
        700.0);
  CHECK(peak_of({.windows = true, .sdl_hdr = true, .headroom = 10000.0 / 203.0})->nits ==
        Catch::Approx(10000.0));
}

// An HDR10 output without a grade announces the contract's peak: at 10,000 nits libplacebo would leave a
// brighter source to be clipped by the screen.
TEST_CASE("Display contract: PQ's ceiling is replaced as in the peak", "[app][edid]") {
  using kirari::app::play::contract_of;
  using kirari::app::play::DisplayFacts;
  using kirari::app::play::pq_ceiling_peak;
  using Source = kirari::render::DisplayContract::PeakSource;
  constexpr double kHeadroom = 10000.0 / 203.0;
  const DisplayFacts screen{.peak_nits = 1037.0};
  const auto known =
      contract_of(screen, std::nullopt, kHeadroom, 0.0, pq_ceiling_peak(kHeadroom, 203.0, screen.peak_nits));
  CHECK(known.panel_peak_nits == Catch::Approx(1037.0));
  CHECK(known.peak_source == Source::Edid);
  const auto unknown = contract_of(DisplayFacts{}, std::nullopt, kHeadroom, 0.0,
                                   pq_ceiling_peak(kHeadroom, 203.0, std::nullopt));
  CHECK(unknown.panel_peak_nits == Catch::Approx(600.0));
  CHECK(unknown.peak_source == Source::Default);
  // A maximum that describes a screen, or no white said: nothing to replace.
  CHECK_FALSE(pq_ceiling_peak(4.0, 203.0, 1037.0));
  CHECK_FALSE(pq_ceiling_peak(kHeadroom, 0.0, 1037.0));
}

TEST_CASE("Display contract: the limiter curve follows the full field the display reports (C11-04)",
          "[app][edid]") {
  using kirari::app::play::ContentPeak;
  using kirari::app::play::contract_of;
  using kirari::app::play::DisplayFacts;
  using Abl = kirari::render::DisplayContract::AblSource;
  // 800-nit WOLED, full field 150 given by DXGI: MaxFALL 150, not 261 (the stretched QD-OLED table).
  const DisplayFacts woled{
      .peak_nits = 800.0, .frame_average_nits = 400.0, .full_frame_nits = 200.0, .oled = true};
  const auto windows = contract_of(
      woled, std::nullopt, 1.0, 0.0,
      ContentPeak{.nits = 800.0, .source = ContentPeak::Source::Compositor, .full_frame_nits = 150.0});
  CHECK(windows.abl.back() == Catch::Approx(150.0));
  CHECK(windows.abl.front() == Catch::Approx(800.0));
  CHECK(windows.abl_source == Abl::System);
  for (std::size_t i = 1; i < windows.abl.size(); ++i) CHECK(windows.abl[i] <= windows.abl[i - 1]);
  CHECK(describe(windows).find("Windows full field") != std::string::npos);
  // Then DisplayID, then the EDID's MaxFALL.
  const auto displayid = contract_of(woled, std::nullopt, 1.0);
  CHECK(displayid.abl.back() == Catch::Approx(200.0));
  CHECK(displayid.abl_source == Abl::DisplayId);
  const DisplayFacts cta{.peak_nits = 800.0, .frame_average_nits = 400.0, .oled = true};
  CHECK(contract_of(cta, std::nullopt, 1.0).abl.back() == Catch::Approx(400.0));
  CHECK(contract_of(cta, std::nullopt, 1.0).abl_source == Abl::Edid);
  // Nothing given: the QD-OLED table, and the log says so.
  const DisplayFacts bare{.peak_nits = 800.0, .oled = true};
  CHECK(contract_of(bare, std::nullopt, 1.0).abl_source == Abl::Default);
  CHECK(describe(contract_of(bare, std::nullopt, 1.0)).find("default QD-OLED table") != std::string::npos);
}

TEST_CASE("Automatic peak: a 3000-nit TV is used (B37-09)", "[app][edid]") {
  using kirari::app::play::auto_peak_nits;
  CHECK(auto_peak_nits(3000.0) == 3000);
  CHECK(auto_peak_nits(9000.0) == 4000);
  CHECK(auto_peak_nits(150.0) == 200);
  CHECK(auto_peak_nits(std::nullopt) == 1000);
}

TEST_CASE(
    "Window's display under Wayland: the wl_output connector tells apart two displays of the same model "
    "(C34-10)",
    "[app][edid]") {
  using kirari::app::play::DisplayFacts;
  using kirari::app::play::output_at;
  using kirari::app::play::pick_display;
  using kirari::app::play::WaylandOutput;
  using kirari::app::play::with_connector;
  const std::vector<WaylandOutput> outputs{{.name = "DP-1", .x = 0, .y = 0},
                                           {.name = "DP-2", .x = 2560, .y = 0}};
  CHECK(output_at(outputs, 2560, 0) == "DP-2");
  CHECK(output_at(outputs, 100, 0).empty());
  // Two outputs at the same place (mirror): none.
  CHECK(output_at({{.name = "DP-1", .x = 0, .y = 0}, {.name = "HDMI-A-1", .x = 0, .y = 0}}, 0, 0).empty());
  CHECK(with_connector("MAG 272U", "DP-2") == "MAG 272U (DP-2)");
  CHECK(with_connector("MAG 272U", "") == "MAG 272U");

  DisplayFacts left;
  left.connector = "card1-DP-1";
  left.name = "MAG 272U";
  left.vrr_armed = true;
  DisplayFacts right = left;
  right.connector = "card1-DP-2";
  right.vrr_armed = false;
  // SDL's name alone does not decide; followed by the connector read on wl_output, the window on the second
  // screen has its output and its state.
  CHECK(pick_display({left, right}, "MAG 272U").value().connector.empty());
  const auto second = pick_display({left, right}, with_connector("MAG 272U", output_at(outputs, 2560, 0)));
  REQUIRE(second);
  CHECK(second->connector == "card1-DP-2");
  CHECK(second->vrr_armed == false);
}

TEST_CASE("Display's card: the DRM connector names its card, the mismatch is reported (C37-07)",
          "[app][edid]") {
  using kirari::app::play::drm_card_of;
  using kirari::app::play::screen_card_line;
  using kirari::app::play::screen_card_warns;
  using kirari::app::play::ScreenCard;
  CHECK(drm_card_of("card1-DP-2") == "card1");
  CHECK(drm_card_of("card12-eDP-1") == "card12");
  CHECK(drm_card_of("DP-2").empty());
  CHECK(drm_card_of("card-DP-2").empty());
  const ScreenCard igpu{.name = "PCI 8086:a7a0", .renders = false};
  CHECK(screen_card_line(igpu, "NVIDIA GeForce RTX 4070 Laptop GPU").contains("PCI 8086:a7a0"));
  CHECK(screen_card_line(igpu, "NVIDIA GeForce RTX 4070 Laptop GPU").contains("dGPU only"));
  // The gap costs at 4K or at 144 Hz and above; the same card says nothing.
  CHECK(screen_card_warns(igpu, 2160, 60.0));
  CHECK(screen_card_warns(igpu, 1440, 165.0));
  CHECK_FALSE(screen_card_warns(igpu, 1080, 60.0));
  CHECK_FALSE(screen_card_warns({.name = "RTX", .renders = true}, 2160, 240.0));
}

TEST_CASE("a display on another card is said once per pair of cards, in the machine's words", "[app][edid]") {
  using kirari::app::play::screen_card_notice;
  using kirari::app::play::ScreenCard;
  const kirari::test::ScratchDir dir("screen-card");
  const auto notices = dir / "notices.toml";
  const ScreenCard igpu{.name = "Intel(R) UHD Graphics", .renders = false};
  const auto laptop = screen_card_notice(notices, igpu, "NVIDIA GeForce RTX 4070 Laptop GPU", false);
  CHECK(laptop.str().contains("dGPU only"));
  // The next launch, with the same two cards, has nothing new to say.
  CHECK(screen_card_notice(notices, igpu, "NVIDIA GeForce RTX 4070 Laptop GPU", false).empty());
  // A desktop has no such mode: the cable is on the motherboard.
  const auto desktop = screen_card_notice(notices, igpu, "NVIDIA GeForce RTX 5070", true);
  REQUIRE_FALSE(desktop.empty());
  CHECK_FALSE(desktop.str().contains("laptop"));
  CHECK(screen_card_notice(notices, igpu, "NVIDIA GeForce RTX 5070", true).empty());
}

TEST_CASE("a hidden run sees the display it simulates, not its window's", "[app][edid]") {
  using kirari::app::play::content_peak_nits;
  using kirari::app::play::display_refresh_hz;
  const kirari::app::play::DisplaySdl own{.hz = 60.0};
  kirari::app::play::simulate_display(144.0, 800.0);
  CHECK(display_refresh_hz(nullptr, own) == 144.0);
  CHECK(content_peak_nits(nullptr, own) == 800.0);
  kirari::app::play::simulate_display(0.0, 0.0);
  CHECK(display_refresh_hz(nullptr, own) == 60.0);
  CHECK_FALSE(content_peak_nits(nullptr, own));
}

#if defined(__linux__)
TEST_CASE("DRM connector read does not request a probe (D22-01)", "[app][edid]") {
  drm_mode_get_connector connector{};
  connector.count_props = 7;  // left over from an earlier read: cleared
  drm_mode_modeinfo mode{};
  kirari::app::play::prepare_current_connector_read(connector, mode, 42);
  CHECK(connector.connector_id == 42);
  // count_modes == 0 is the kernel's "probe this connector" request.
  CHECK(connector.count_modes >= 1);
  CHECK(connector.modes_ptr == reinterpret_cast<std::uintptr_t>(&mode));
  CHECK(connector.count_props == 0);
  CHECK(connector.count_encoders == 0);
}
#endif
