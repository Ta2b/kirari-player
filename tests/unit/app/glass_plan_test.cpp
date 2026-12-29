// The panes that blur the picture behind them (glass_plan.h): which ones read it, and what lies under them.
// And the blurred image of the home screen.
#include "app/play/screen/glass_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>
#include <imgui.h>

#include "app/play/ui/home/home_stills.h"

namespace kirari::app::play {
namespace {

// An ImGui frame without a window nor a renderer.
class Frame {
 public:
  Frame() : before_(ImGui::GetCurrentContext()), context_(ImGui::CreateContext()) {
    ImGui::SetCurrentContext(context_);
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {1000.0F, 600.0F};
    io.DeltaTime = 0.016F;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    ImGui::NewFrame();
  }
  ~Frame() {
    ImGui::DestroyContext(context_);
    ImGui::SetCurrentContext(before_);
  }
  Frame(const Frame&) = delete;
  Frame& operator=(const Frame&) = delete;

  static void pane(ImVec2 min, ImVec2 max) {
    add_glass(ImGui::GetBackgroundDrawList(), {.min = min, .max = max, .blur = 10.0F});
  }
  static void box(ImVec2 min, ImVec2 max) {
    ImGui::GetBackgroundDrawList()->AddRectFilled(min, max, IM_COL32_WHITE);
  }
  static const ImDrawData& render() {
    ImGui::Render();
    return *ImGui::GetDrawData();
  }

 private:
  ImGuiContext* before_;
  ImGuiContext* context_;
};

}  // namespace

TEST_CASE("Glass: panes over the video alone all read it, their text over them", "[app][glass]") {
  Frame frame;
  Frame::pane({10, 500}, {990, 590});
  Frame::box({20, 510}, {60, 550});
  Frame::pane({10, 10}, {200, 50});
  const ImDrawData& data = Frame::render();
  CHECK(has_glass(&data));
  const GlassPlan plan = plan_glass(data, true);
  CHECK(plan.live.size() == 2);
  CHECK(plan.under == 0);
  CHECK(plan.plain.empty());
}

TEST_CASE("Glass: what is drawn before the panes lies under them", "[app][glass]") {
  Frame frame;
  Frame::box({0, 0}, {1000, 600});  // a home page
  Frame::pane({10, 500}, {990, 590});
  Frame::box({20, 510}, {60, 550});
  const GlassPlan plan = plan_glass(Frame::render(), true);
  REQUIRE(plan.live.size() == 1);
  CHECK(plan.under == 1);
}

TEST_CASE("Glass: a pane over another one, or over its text, is plain", "[app][glass]") {
  Frame frame;
  Frame::pane({10, 300}, {990, 590});
  Frame::pane({400, 200}, {600, 400});  // a menu that overlaps the bar
  Frame::pane({10, 10}, {200, 50});     // elsewhere: still glass
  const GlassPlan plan = plan_glass(Frame::render(), true);
  CHECK(plan.live.size() == 2);
  CHECK(plan.plain.size() == 1);
}

TEST_CASE("Glass: a picture that cannot be read leaves every pane plain", "[app][glass]") {
  Frame frame;
  Frame::pane({10, 500}, {990, 590});
  Frame::pane({10, 10}, {200, 50});
  const GlassPlan plan = plan_glass(Frame::render(), false);
  CHECK(plan.live.empty());
  CHECK(plan.plain.size() == 2);
}

TEST_CASE("Glass: an interface without a pane has none", "[app][glass]") {
  Frame frame;
  Frame::box({0, 0}, {100, 100});
  CHECK_FALSE(has_glass(&Frame::render()));
  CHECK_FALSE(has_glass(nullptr));
}

TEST_CASE("Home: the blurred image keeps the colours and loses the edges", "[app][home]") {
  // Black on the left, white on the right.
  media::PreviewImage image{.width = 640, .height = 360, .pts_us = 5, .rgba = {}};
  for (int y = 0; y < image.height; ++y)
    for (int x = 0; x < image.width; ++x) {
      const auto value = static_cast<std::uint8_t>(x < image.width / 2 ? 0 : 255);
      image.rgba.insert(image.rgba.end(), {value, value, value, 255});
    }
  const media::PreviewImage blurred = blurred_still(image);
  REQUIRE(blurred.width > 8);
  REQUIRE(blurred.width < image.width);
  REQUIRE(blurred.rgba.size() == static_cast<std::size_t>(blurred.width * blurred.height) * 4U);
  const auto at = [&](int x) {
    return static_cast<int>(
        blurred.rgba[static_cast<std::size_t>(blurred.height / 2 * blurred.width + x) * 4U]);
  };
  CHECK(at(0) < 60);
  CHECK(at(blurred.width - 1) > 195);
  int steepest = 0;
  for (int x = 1; x < blurred.width; ++x) steepest = std::max(steepest, at(x) - at(x - 1));
  CHECK(steepest < 24);
  CHECK(blurred.rgba[3] == 255);
}

}  // namespace kirari::app::play
