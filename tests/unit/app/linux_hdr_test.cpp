// The HDR switches of KDE Plasma and GNOME, on what kscreen-doctor and Mutter say.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/screen/kwin_hdr.h"
#include "app/play/screen/mutter_hdr.h"
#include "app/play/screen/playback_hdr.h"

using namespace kirari::app::play;

namespace {

// kscreen-doctor --json, shortened: DP-2 can do HDR, eDP-1 cannot (no "hdr" key), and a mode carries a name.
std::string kscreen_json(bool hdr, bool wcg) {
  const auto word = [](bool on) { return std::string(on ? "true" : "false"); };
  return R"({"features": 255, "outputs": [
    {"connected": true, "enabled": true, "id": 1, "modes": [{"id": "1", "name": "DP-2"}], "name": "eDP-1"},
    {"connected": true, "hdr": )" +
         word(hdr) +
         R"(, "id": 2, "modes": [{"id": "4", "name": "3840x2160@144", "size": {"height": 2160}}],
     "name": "DP-2", "sdr-brightness": 203, "wcg": )" +
         word(wcg) + "}], \"screen\": {\"id\": 0}}";
}

// KWin behind kscreen-doctor; `refuses`: the configuration is refused, which the command does not report.
struct FakeKwin {
  bool hdr = false;
  bool wcg = false;
  bool refuses = false;
  std::vector<std::string> switches;
  HdrSystem system() {
    return kwin_hdr_system([this](const std::vector<std::string>& args) -> std::optional<std::string> {
      if (args == std::vector<std::string>{"--json"}) return kscreen_json(hdr, wcg);
      for (const std::string& arg : args) {
        switches.push_back(arg);
        if (refuses) continue;
        if (arg.starts_with("output.DP-2.hdr.")) hdr = arg.ends_with(".enable");
        if (arg.starts_with("output.DP-2.wcg.")) wcg = arg.ends_with(".enable");
      }
      return std::string();
    });
  }
};

// Two monitors, the second in GNOME's SDR native mode, at another scale.
MutterState two_monitors() {
  return {.serial = 7,
          .monitors = {{.connector = "DP-1", .mode = "2560x1440@60", .color_mode = 0, .color_modes = {0}},
                       {.connector = "DP-2",
                        .mode = "3840x2160@144",
                        .color_mode = 2,
                        .color_modes = {0, 1, 2},
                        .rgb_range = 1}},
          .logical = {{.primary = true, .connectors = {"DP-1"}},
                      {.x = 2560, .scale = 1.5, .connectors = {"DP-2"}}},
          .layout_mode = 1};
}

}  // namespace

TEST_CASE("KDE HDR: the window's screen in kscreen-doctor's JSON", "[playback_hdr]") {
  const auto here = kwin_hdr_screen(kscreen_json(false, false), "DP-2");
  REQUIRE(here);
  CHECK(here->monitor == "kwin:DP-2");
  CHECK(here->supported);
  CHECK_FALSE(here->active);
  CHECK(here->before.empty());
  CHECK(kwin_hdr_screen(kscreen_json(true, true), "DP-2")->active);
  const auto laptop = kwin_hdr_screen(kscreen_json(false, false), "eDP-1");
  REQUIRE(laptop);
  CHECK_FALSE(laptop->supported);
  CHECK_FALSE(kwin_hdr_screen(kscreen_json(false, false), "HDMI-A-1"));
  CHECK_FALSE(kwin_hdr_screen(kscreen_json(false, false), ""));
  CHECK_FALSE(kwin_hdr_screen("", "DP-2"));
}

TEST_CASE("KDE HDR: the wide gamut goes with HDR, and stays if it was on", "[playback_hdr]") {
  for (const bool wide : {false, true}) {
    FakeKwin kwin{.wcg = wide};
    const HdrSystem system = kwin.system();
    const auto here = system.screen(nullptr, "DP-2");
    REQUIRE(here);
    CHECK(system.set(*here, true, std::nullopt) == HdrApi::Desktop);
    CHECK(kwin.hdr);
    CHECK(kwin.wcg);
    CHECK(system.set(*here, false, HdrApi::Desktop) == HdrApi::Desktop);
    CHECK_FALSE(kwin.hdr);
    CHECK(kwin.wcg == wide);
  }
}

TEST_CASE("KDE HDR: a refusal is seen, a screen already back is left alone", "[playback_hdr]") {
  FakeKwin kwin{.refuses = true};
  const HdrSystem system = kwin.system();
  const HdrScreen here{.monitor = "kwin:DP-2"};
  CHECK_FALSE(system.set(here, true, std::nullopt));
  CHECK(kwin.switches == std::vector<std::string>{"output.DP-2.hdr.enable", "output.DP-2.wcg.enable"});
  kwin.switches.clear();
  CHECK(system.set(here, false, std::nullopt));
  CHECK(kwin.switches.empty());
  // The same connector marked by a GNOME session is not KWin's to give back.
  CHECK_FALSE(system.set({.monitor = "mutter:DP-2"}, false, std::nullopt));
}

TEST_CASE("GNOME HDR: only this monitor's color mode changes, and it goes back to its own",
          "[playback_hdr]") {
  MutterState state = two_monitors();
  int refusals = 1;  // the monitors changed since the read: a new serial
  const HdrSystem system = mutter_hdr_system({.read = [&] { return std::optional(state); },
                                              .apply =
                                                  [&](const MutterState& wanted) {
                                                    if (refusals-- > 0) return false;
                                                    state = wanted;
                                                    return true;
                                                  }});
  const auto here = system.screen(nullptr, "DP-2");
  REQUIRE(here);
  CHECK(here->monitor == "mutter:DP-2");
  CHECK(here->supported);
  CHECK_FALSE(here->active);
  CHECK(system.set(*here, true, std::nullopt) == HdrApi::Desktop);
  CHECK(state.monitors[1].color_mode == kMutterBt2100);
  CHECK(state.monitors[0].color_mode == 0U);
  CHECK(system.screen(nullptr, "DP-2")->active);
  CHECK(system.set(*here, false, HdrApi::Desktop) == HdrApi::Desktop);
  CHECK(state.monitors[1].color_mode == 2U);
}

TEST_CASE("GNOME HDR: an SDR monitor, an older GNOME and another desktop's screen", "[playback_hdr]") {
  MutterState state = two_monitors();
  CHECK_FALSE(mutter_hdr_screen(state, "DP-1")->supported);
  CHECK_FALSE(mutter_with_hdr(state, {.monitor = "mutter:DP-1"}, true));
  CHECK_FALSE(mutter_with_hdr(state, {.monitor = "kwin:DP-2"}, true));
  CHECK_FALSE(mutter_hdr_screen(state, "DP-3"));
  state.monitors[1].color_mode.reset();
  state.monitors[1].color_modes.clear();
  CHECK_FALSE(mutter_hdr_screen(state, "DP-2")->supported);
}

// What a crash leaves in the file is enough to give the screen back as it was.
TEST_CASE("GNOME HDR: the default color mode when nothing says the one before", "[playback_hdr]") {
  MutterState state = two_monitors();
  state.monitors[1].color_mode = kMutterBt2100;
  CHECK(mutter_with_hdr(state, {.monitor = "mutter:DP-2"}, false)->monitors[1].color_mode == 0U);
  CHECK(mutter_with_hdr(state, {.monitor = "mutter:DP-2", .before = "2"}, false)->monitors[1].color_mode ==
        2U);
}
