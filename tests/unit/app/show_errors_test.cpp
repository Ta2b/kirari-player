// What the home screen, the assistant and the calibration do with a frame that was not shown.
#include "app/play/ui/show_errors.h"

#include <algorithm>
#include <expected>

#include <catch2/catch_test_macros.hpp>

#include "captured_log.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Only a lost GPU ends a screen that could not show a frame", "[app][ui]") {
  using Shown = std::expected<int, Refusal>;
  ShowErrors errors("wizard");
  CHECK_FALSE(errors.ends(Shown(1)));
  const test::CapturedLog log;
  const auto said = [&] { return std::ranges::count(log.lines, "wizard: pl_swapchain_submit_frame"); };
  const Shown refused = std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pl_swapchain_submit_frame"});
  CHECK_FALSE(errors.ends(refused));
  CHECK_FALSE(errors.ends(refused));
  CHECK(said() == 1);  // once for a series of frames
  CHECK_FALSE(errors.ends(Shown(1)));
  CHECK_FALSE(errors.ends(refused));
  CHECK(said() == 2);
  CHECK(errors.ends(Shown(std::unexpected(Refusal{RefusalCode::DeviceLost, "lost"}))));
}

}  // namespace
}  // namespace kirari::app::play
