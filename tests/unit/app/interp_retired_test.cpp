// The interpolation choices removed from the menu (interp_retired.h): an older play.toml reads back and lands
// on the closest of the menu's three models.
#include "chain/plan/interp_retired.h"

#include <catch2/catch_test_macros.hpp>

#include "app/play/live/chain_setup.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

TEST_CASE("Les quatre modèles et leurs migrations ne demandent jamais un mélange",
          "[app][gmfss][release_models]") {
  CHECK(kInterpLevels.size() == 4);
  const auto rife =
      parse_settings("version = 2\n[interpolation]\nengine = \"rife\"\nrife_model = \"rife_v4.26.onnx\"\n");
  REQUIRE(rife);
  CHECK(rife->motion_engine == MotionEngine::Rife);
  CHECK(rife->rife_model == kRife425File);  // removed: the closest in the menu
  CHECK(gmfss_wanted(*rife) == GmfssUse::Off);
  const auto union_hybrid = parse_settings("[interpolation]\nengine = \"gmfss_union\"\n");
  REQUIRE(union_hybrid);
  CHECK(union_hybrid->motion_engine == MotionEngine::Gmfss);
  PlaySettings alone = *union_hybrid;
  alone.rife_factor = 3;
  CHECK(gmfss_wanted(alone) == GmfssUse::Only);
  const auto written = format_settings(alone);
  CHECK(written.find("gmfss_middle") == std::string::npos);
  CHECK(written.find("gmfss_every_instant") == std::string::npos);
}

TEST_CASE("play.toml d'avant le menu par modèles : chaque ancien choix tombe sur le plus proche",
          "[app][settings][interp_retired]") {
  struct Old {
    const char* toml;
    MotionEngine engine;
    const char* model;
  };
  const Old cases[] = {
      // Balanced (4.26) and Very fast (4.25 lite).
      {"[interpolation]\nengine = \"rife\"\nrife_model = \"rife_v4.26.onnx\"\n", MotionEngine::Rife,
       "rife_v4.25.onnx"},
      {"[interpolation]\nengine = \"rife\"\nrife_model = \"rife_v4.25_lite.onnx\"\n", MotionEngine::Rife,
       "rife_v4.22_lite.onnx"},
      // The same names in a v2 file (the player no longer ships these models).
      {"version = 2\n[interpolation]\nengine = \"rife\"\nrife_model = \"rife_v4.25_lite.onnx\"\n",
       MotionEngine::Rife, "rife_v4.22_lite.onnx"},
      {"version = 2\n[interpolation]\nengine = \"rife\"\nrife_model = \"rife_v4.26.onnx\"\n",
       MotionEngine::Rife, "rife_v4.25.onnx"},
      // High (4.26 and GMFSS in the middle of strong pairs) and GMFSS union alone.
      {"[interpolation]\nengine = \"rife\"\nrife_model = \"rife_v4.26.onnx\"\ngmfss_middle = true\n",
       MotionEngine::Rife, "rife_v4.25.onnx"},
      {"[interpolation]\nengine = \"gmfss_union\"\n", MotionEngine::Gmfss, ""},
      // The menu's three, and the default (empty name), do not move.
      {"[interpolation]\nengine = \"rife\"\nrife_model = \"rife_v4.25.onnx\"\n", MotionEngine::Rife,
       "rife_v4.25.onnx"},
      {"[interpolation]\nengine = \"rife\"\nrife_model = \"rife_v4.22_lite.onnx\"\n", MotionEngine::Rife,
       "rife_v4.22_lite.onnx"},
      {"[interpolation]\nengine = \"rife\"\n", MotionEngine::Rife, ""},
      {"[interpolation]\nengine = \"distil_drba\"\n", MotionEngine::DistilDrba, ""},
  };
  for (const Old& old : cases) {
    CAPTURE(old.toml);
    const auto read = parse_settings(old.toml);
    REQUIRE(read);
    CHECK(read->motion_engine == old.engine);
    CHECK(read->rife_model == old.model);
    // Read then rewritten: the file keeps the menu's choice.
    const auto again = parse_settings(format_settings(*read));
    REQUIRE(again);
    CHECK(*again == *read);
  }
  CHECK(nearest_rife_model("rife_v4.26.onnx") == "rife_v4.25.onnx");
  CHECK(nearest_rife_model("rife_v4.25_lite.onnx") == "rife_v4.22_lite.onnx");
  CHECK(nearest_rife_model("rife_v4.18.onnx") == "rife_v4.18.onnx");
}

}  // namespace kirari::app::play
