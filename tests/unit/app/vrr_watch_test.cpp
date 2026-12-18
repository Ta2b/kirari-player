#include "app/play/screen/vrr_watch.h"

#include <optional>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {

TEST_CASE("VRR relu : un changement n'est retenu qu'après deux lectures égales", "[app][display]") {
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

TEST_CASE("VRR relu : present timing prime sur l'ioctl et bascule tout de suite", "[app][present]") {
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

TEST_CASE("NVAPI : permis n'est pas engagé tant que le bit « engagé » n'est pas vu (C11-08)",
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

}  // namespace kirari::app::play
