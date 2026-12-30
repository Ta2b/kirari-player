// "Trim black bars": measured once per video, in the background, and answered on screen only when the setting
// is turned on during playback.
#include "app/play/live/bar_trim.h"

#include <filesystem>
#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "../../support/scratch_dir.h"
#include "media/bench_clip.h"

using kirari::app::play::BarTrim;

TEST_CASE("Black bars: the setting turned on during playback is answered once", "[app][bars]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-bar-trim-test.mkv";
  std::filesystem::remove(file);
  REQUIRE(kirari::media::write_bench_clip(file, {.width = 640, .height = 360, .fps = 24, .seconds = 4}));
  {
    BarTrim bars;
    bars.follow(file, false);
    CHECK_FALSE(bars.take_answer());
    CHECK(bars.area().whole());
    std::optional<bool> answer;
    CHECK(kirari::test::eventually([&] {
      bars.follow(file, true);
      answer = bars.take_answer();
      return answer.has_value();
    }));
    CHECK(answer == false);  // this clip has no bars
    bars.follow(file, true);
    CHECK_FALSE(bars.take_answer());
    // Already measured: the next time is answered at once.
    bars.follow(file, false);
    bars.follow(file, true);
    CHECK(bars.take_answer() == false);
    // On from the start of a video: nothing to say. Unreadable, the picture stays whole.
    const std::filesystem::path missing = kirari::test::scratch_root() / "kirari-no-such-video.mkv";
    bars.follow(missing, true);
    CHECK_FALSE(bars.take_answer());
    CHECK(bars.area().whole());
  }
  std::filesystem::remove(file);
}
