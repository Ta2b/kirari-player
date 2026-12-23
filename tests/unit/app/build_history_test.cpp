// The real durations of preparations (build_history.h): read back, the latest wins, scaled by pixels for
// another size; the displayed remaining time does not tick second by second.
#include "app/play/ui/build_history.h"

#include <filesystem>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/text_file.h"

namespace kirari::app::play {

TEST_CASE("build history: read back, last measurement, other size", "[build_progress]") {
  const BuildKey span{.model = "span.onnx", .width = 1280, .height = 720, .backend = "cuda"};
  std::vector<BuildRecord> records{{.key = span, .seconds = 90.0}, {.key = span, .seconds = 60.0}};
  const auto back = parse_build_history(format_build_history(records));
  REQUIRE(back.size() == 1);  // one line per key, the most recent
  CHECK(back[0].seconds == Catch::Approx(60.0));
  CHECK(recorded_build_seconds(back, span) == Catch::Approx(60.0));
  BuildKey big = span;
  big.width = 1920;
  big.height = 1080;
  CHECK(*recorded_build_seconds(back, big) > 60.0);  // more pixels: longer
  BuildKey small = span;
  small.width = 960;
  small.height = 540;
  CHECK(recorded_build_seconds(back, small) == Catch::Approx(60.0));  // never shortened
  BuildKey vulkan = span;
  vulkan.backend = "vulkan";
  CHECK_FALSE(recorded_build_seconds(back, vulkan));  // another backend: nothing measured
  CHECK(parse_build_history("x\t1\t2\n# note\nspan.onnx\t0\t720\ttensorrt\t60\nspan.onnx\t1\t1\tt\tnan\n")
            .empty());
}

TEST_CASE("build history: written next to the engines", "[build_progress]") {
  const auto dir = kirari::test::scratch_root() / "kirari-build-history";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const BuildKey rife{.model = "rife.rifefused", .width = 1920, .height = 1088, .backend = "cuda"};
  CHECK(read_build_history(dir).empty());
  record_build(dir, rife, 142.0);
  CHECK(recorded_build_seconds(read_build_history(dir), rife) == Catch::Approx(142.0));
  std::filesystem::remove_all(dir);
}

TEST_CASE("build history: a file that cannot be read is not written over", "[build_progress]") {
  const kirari::test::ScratchDir dir("build-history-held");
  const BuildKey rife{.model = "rife.rifefused", .width = 1920, .height = 1088, .backend = "cuda"};
  const BuildKey span{.model = "span.onnx", .width = 1280, .height = 720, .backend = "vulkan"};
  record_build(dir.path(), rife, 142.0);
  // Past the size the player reads: refused, as while an antivirus holds the file.
  const auto file = dir / "build-times.tsv";
  const auto size = std::filesystem::file_size(file);
  std::filesystem::resize_file(file, kirari::core::kMaxTextFileBytes + 1);
  record_build(dir.path(), span, 30.0);
  std::filesystem::resize_file(file, size);
  CHECK(recorded_build_seconds(read_build_history(dir.path()), rife) == Catch::Approx(142.0));
}

TEST_CASE("remaining time shown: in steps of 5 s, then by the minute", "[build_progress]") {
  CHECK(shown_remaining_seconds(-3.0) == 0);
  CHECK(shown_remaining_seconds(1.2) == 2);
  CHECK(shown_remaining_seconds(9.5) == 10);
  CHECK(shown_remaining_seconds(10.5) == 15);
  CHECK(shown_remaining_seconds(41.0) == 45);
  CHECK(shown_remaining_seconds(119.5) == 120);
  CHECK(shown_remaining_seconds(121.0) == 180);
}

}  // namespace kirari::app::play
