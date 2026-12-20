#include "media/bench_clip.h"

#include <filesystem>
#include <stop_token>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "media/demuxer.h"

using namespace kirari::media;

TEST_CASE("the evaluation sequence is written and reopened", "[media][bench_clip]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-bench-clip-test.mkv";
  std::filesystem::remove(file);
  const auto written =
      write_bench_clip(file, BenchClipSpec{.width = 320, .height = 180, .fps = 24, .seconds = 2});
  INFO((written ? std::string() : written.error().detail));
  REQUIRE(written.has_value());
  CHECK(std::filesystem::file_size(file) > 10'000);
  CHECK_FALSE(std::filesystem::exists(std::filesystem::path(file) += ".partial"));  // written then renamed
  {
    // The demuxer closes before the deletion: under Windows, an open file cannot be deleted.
    auto demuxer = Demuxer::open(file);
    REQUIRE(demuxer.has_value());
    bool video = false;
    for (const TrackInfo& track : demuxer->tracks()) video = video || track.kind == TrackKind::Video;
    CHECK(video);
  }
  std::error_code ignored;
  std::filesystem::remove(file, ignored);
}

TEST_CASE("a stopped writing leaves no clip", "[media][bench_clip]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-bench-clip-stopped.mkv";
  std::filesystem::path partial = file;
  partial += ".partial";
  std::filesystem::remove(file);
  std::stop_source stop;
  stop.request_stop();
  const auto written = write_bench_clip(
      file, BenchClipSpec{.width = 320, .height = 180, .fps = 24, .seconds = 2}, stop.get_token());
  REQUIRE_FALSE(written.has_value());
  CHECK(written.error().code == kirari::RefusalCode::Cancelled);
  CHECK_FALSE(std::filesystem::exists(file));
  CHECK_FALSE(std::filesystem::exists(partial));
}
