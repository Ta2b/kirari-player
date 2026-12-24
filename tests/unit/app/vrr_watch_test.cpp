#include "app/play/screen/vrr_watch.h"

#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/menu/vrr_advice.h"

namespace kirari::app::play {

TEST_CASE("VRR read back: a change is kept only after two equal reads", "[app][display]") {
  VrrWatch watch(true);
  CHECK_FALSE(watch.observe(true));
  CHECK_FALSE(watch.observe(false));  // an isolated reading changes nothing
  CHECK_FALSE(watch.observe(true));   // it is forgotten
  CHECK_FALSE(watch.observe(false));
  const auto changed = watch.observe(false);
  REQUIRE(changed);
  CHECK_FALSE(*changed);
  CHECK_FALSE(watch.armed());
  CHECK_FALSE(watch.observe(std::nullopt));  // reading missing: ignored
  CHECK_FALSE(watch.observe(false));
}

// The window goes through a screen whose EDID does not read (dock, virtual screen) and comes back.
TEST_CASE("VRR read back: a screen forgotten says its arming again when it comes back", "[app][display]") {
  VrrWatch watch(true);
  CHECK_FALSE(watch.observe(false));  // waiting for its confirmation
  watch.forget();
  CHECK_FALSE(watch.armed());
  CHECK_FALSE(watch.known_armed());
  CHECK_FALSE(watch.observe(true));
  CHECK(watch.observe(true) == std::optional<bool>(true));
  watch.forget();
  CHECK(watch.observe_sure(true) == std::optional<bool>(true));
}

TEST_CASE("VRR read back: present timing prevails over the ioctl and switches at once", "[app][present]") {
  VrrWatch watch(false);
  // The ioctl says armed once: to be confirmed; present timing says armed: kept at the first reading.
  CHECK(watch.observe(std::optional<bool>(true), std::optional<bool>(false)) == std::optional<bool>(true));
  CHECK(watch.armed());
  // Same state: nothing; present timing contradicts the ioctl: present timing wins.
  CHECK_FALSE(watch.observe(std::optional<bool>(true), std::optional<bool>(false)));
  CHECK(watch.observe(std::optional<bool>(false), std::optional<bool>(true)) == std::optional<bool>(false));
  // Without present timing: the ioctl, with its confirmation.
  CHECK_FALSE(watch.observe(std::nullopt, std::optional<bool>(true)));
  CHECK(watch.observe(std::nullopt, std::optional<bool>(true)) == std::optional<bool>(true));
}

TEST_CASE("NVAPI: allowed is not engaged as long as the \"engaged\" bit is not seen (C11-08)",
          "[app][display]") {
  // Bit 0 alone: G-SYNC allowed, perhaps "full screen only" on a window. Before, "armed": the floor and Auto
  // were set for a VRR that was not there. Unknown: the timed presentation says so.
  CHECK_FALSE(nv_vrr_armed(kNvVrrEnabled, false).has_value());
  CHECK(nv_vrr_armed(0, false) == std::optional<bool>(false));
  CHECK(nv_vrr_armed(kNvVrrInMode, true) == std::optional<bool>(false));  // engaged without being allowed: no
  // Bit 4 set says it is engaged; already seen in this process, its absence says "not engaged".
  CHECK(nv_vrr_armed(kNvVrrEnabled | kNvVrrInMode, false) == std::optional<bool>(true));
  CHECK(nv_vrr_armed(kNvVrrEnabled | kNvVrrInMode, true) == std::optional<bool>(true));
  CHECK(nv_vrr_armed(kNvVrrEnabled, true) == std::optional<bool>(false));
  // An unknown reading changes nothing in the tracked state.
  VrrWatch watch(false);
  CHECK_FALSE(watch.observe(nv_vrr_armed(kNvVrrEnabled, false)).has_value());
  CHECK_FALSE(watch.observe(nv_vrr_armed(kNvVrrEnabled, false)).has_value());
  CHECK_FALSE(watch.armed());
}

TEST_CASE("VRR arming the system does not say stays unknown until a read (D55-01)", "[app][display]") {
  // Windows with an AMD or Intel card: no NVAPI, paced as not armed, but not known.
  VrrWatch watch(false, false);
  CHECK_FALSE(watch.known_armed().has_value());
  CHECK_FALSE(watch.observe(std::nullopt));
  CHECK_FALSE(watch.known_armed().has_value());
  // Timed presentation says it: known at once.
  CHECK(watch.observe_sure(true) == true);
  CHECK(watch.known_armed() == true);
  // A first read equal to the assumed state makes it known too.
  VrrWatch fixed(false, false);
  CHECK_FALSE(fixed.observe(false));
  CHECK(fixed.known_armed() == false);
  CHECK(VrrWatch(true).known_armed() == true);
}

TEST_CASE("VRR advice: an unknown arming is never shown as turned off (D55-01)", "[app][display]") {
  // Windows, FreeSync screen in full screen, arming unknown: no "turned off by the system".
  CHECK(vrr_advice(true, std::nullopt, true, true) == VrrAdvice::None);
  CHECK(vrr_advice(true, std::nullopt, true, false) == VrrAdvice::None);
  CHECK(vrr_advice(true, false, true, true) == VrrAdvice::TurnedOff);
  CHECK(vrr_advice(true, true, true, true) == VrrAdvice::None);
  CHECK(vrr_advice(false, std::nullopt, true, true) == VrrAdvice::Unavailable);
  // In a window: KDE never arms VRR there; Windows only when a read says it is not armed (D55-02).
  CHECK(vrr_advice(true, std::nullopt, false, false) == VrrAdvice::FullScreenOnly);
  CHECK(vrr_advice(true, false, false, false) == VrrAdvice::FullScreenOnly);
  CHECK(vrr_advice(true, std::nullopt, false, true) == VrrAdvice::None);
  CHECK(vrr_advice(true, false, false, true) == VrrAdvice::FullScreenOnly);
  CHECK(vrr_advice(true, true, false, false) == VrrAdvice::None);
}

}  // namespace kirari::app::play
