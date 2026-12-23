// The anime HDR look (look_catalog.h): the LUTs of its stack, their order and their strengths under the two
// sliders, and the shipped files.
#include <algorithm>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/live/chain.h"
#include "app/play/screen/look_catalog.h"
#include "app/play/settings/settings.h"
#include "captured_log.h"
#include "render/cube_lut.h"

using namespace kirari::app::play;

namespace {

// The LUTs applied, in order: slots at intensity 0 are skipped by the shader.
std::vector<LookLayer> applied(const std::vector<LookLayer>& pile) {
  std::vector<LookLayer> out;
  for (const LookLayer& layer : pile)
    if (layer.mix > 0.0) out.push_back(layer);
  return out;
}

}  // namespace

TEST_CASE("the look is the anime HDR stack, one LUT per slot", "[app][look]") {
  PlaySettings s;
  const std::vector<LookLayer> reference{
      {std::string(kAnimeLookBase), 1.0},      {std::string(kAnimeLookContrast), 1.0},
      {std::string(kAnimeLookContrast), 1.0},  {std::string(kAnimeLookContrast), 1.0},
      {std::string(kAnimeLookHighlight), 1.0}, {std::string(kAnimeLookHighlight), 0.5},
      {std::string(kAnimeLookSkin), 1.0},      {std::string(kAnimeLookContrast), 1.0},
      {std::string(kAnimeLookContrast), 1.0},  {std::string(kAnimeLookContrast), 1.0},
      {std::string(kAnimeLookContrast), 1.0}};
  CHECK(applied(look_slots(s)) == reference);
  CHECK(kirari::render::look_is_pq(look_slots(s).front().key, ""));
  // Always 19 slots, within the grade's 20: with the sliders at 100, all serve; at the minimum, the base and
  // "skin fix" alone.
  CHECK(look_slots(s).size() == 19);
  s.look_contrast = 100;
  s.look_highlight = 100;
  CHECK(applied(look_slots(s)).size() == 19);
  s.look_contrast = 50;
  s.look_highlight = 0;
  CHECK(applied(look_slots(s)).size() == 15);  // base, 4.5 + 1.5 + skin + 6: 1 + 5 + 2 + 1 + 6
  s.look_contrast = -100;
  s.look_highlight = -100;
  const std::vector<LookLayer> bare{{std::string(kAnimeLookBase), 1.0}, {std::string(kAnimeLookSkin), 1.0}};
  CHECK(applied(look_slots(s)) == bare);
  CHECK(look_slots(s).size() == 19);
}

TEST_CASE("anime HDR look: a slider only changes intensities, never the files", "[app][look]") {
  // Moving a slider redoes neither the hook nor its textures, and the LUTs are read only once, when the
  // player opens: from -100 to 100, the stack keeps the same files in the same places.
  const std::vector<LookLayer> first = look_slots(PlaySettings{});
  for (const int contrast : {-100, -30, 0, 45, 100}) {
    for (const int highlight : {-100, 0, 100}) {
      PlaySettings b;
      b.look_contrast = contrast;
      b.look_highlight = highlight;
      CAPTURE(contrast, highlight);
      CHECK(std::ranges::equal(first, look_slots(b), {}, &LookLayer::key, &LookLayer::key));
    }
  }
}

TEST_CASE("anime HDR look: each file of the stack reads", "[app][look]") {
  const std::filesystem::path luts = std::string(KIRARI_APP_SOURCE_DIR) + "/../../data/luts";
  for (const LookLayer& layer : look_slots(PlaySettings{})) {
    const auto lut = load_look(layer.key, luts);
    INFO(layer.key);
    REQUIRE(lut);
    CHECK(lut->size >= kirari::render::kLutMinSize);
  }
}

TEST_CASE("anime HDR look: a refused file is said once, without a doubled prefix", "[app][look]") {
  const test::CapturedLog log;
  const kirari::test::ScratchDir empty("look-missing");
  PlaySettings s;
  s.look_contrast = -100;
  s.look_highlight = -100;
  CHECK_FALSE(load_looks(s, empty.path()).failed.empty());
  CHECK(log.line("look: ").ends_with(".cube not found"));
  for (const std::string& line : log.lines) CHECK_FALSE(line.contains("look: look:"));
}
