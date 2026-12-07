// Les durées réelles des préparations (build_history.h) : relues, la dernière l'emporte, mises à l'échelle
// des pixels pour une autre taille ; le temps restant affiché ne défile pas seconde par seconde.
#include "app/play/ui/build_history.h"

#include <filesystem>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

namespace kirari::app::play {

TEST_CASE("historique des préparations : relu, dernière mesure, autre taille", "[build_progress]") {
  const BuildKey span{.model = "span.onnx", .width = 1280, .height = 720, .backend = "cuda"};
  std::vector<BuildRecord> records{{.key = span, .seconds = 90.0}, {.key = span, .seconds = 60.0}};
  const auto back = parse_build_history(format_build_history(records));
  REQUIRE(back.size() == 1);  // une ligne par clé, la plus récente
  CHECK(back[0].seconds == Catch::Approx(60.0));
  CHECK(recorded_build_seconds(back, span) == Catch::Approx(60.0));
  BuildKey big = span;
  big.width = 1920;
  big.height = 1080;
  CHECK(*recorded_build_seconds(back, big) > 60.0);  // plus de pixels : plus long
  BuildKey small = span;
  small.width = 960;
  small.height = 540;
  CHECK(recorded_build_seconds(back, small) == Catch::Approx(60.0));  // jamais raccourcie
  BuildKey vulkan = span;
  vulkan.backend = "vulkan";
  CHECK_FALSE(recorded_build_seconds(back, vulkan));  // un autre backend : rien de mesuré
  CHECK(parse_build_history("x\t1\t2\n# note\nspan.onnx\t0\t720\ttensorrt\t60\nspan.onnx\t1\t1\tt\tnan\n")
            .empty());
}

TEST_CASE("historique des préparations : écrit à côté des moteurs", "[build_progress]") {
  const auto dir = kirari::test::scratch_root() / "kirari-build-history";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const BuildKey rife{.model = "rife.rifefused", .width = 1920, .height = 1088, .backend = "cuda"};
  CHECK(read_build_history(dir).empty());
  record_build(dir, rife, 142.0);
  CHECK(recorded_build_seconds(read_build_history(dir), rife) == Catch::Approx(142.0));
  std::filesystem::remove_all(dir);
}

TEST_CASE("temps restant affiché : par 5 s, puis par minute", "[build_progress]") {
  CHECK(shown_remaining_seconds(-3.0) == 0);
  CHECK(shown_remaining_seconds(1.2) == 2);
  CHECK(shown_remaining_seconds(9.5) == 10);
  CHECK(shown_remaining_seconds(10.5) == 15);
  CHECK(shown_remaining_seconds(41.0) == 45);
  CHECK(shown_remaining_seconds(119.5) == 120);
  CHECK(shown_remaining_seconds(121.0) == 180);
}

}  // namespace kirari::app::play
