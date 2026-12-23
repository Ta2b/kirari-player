// The edges of the shot pre-analysis: the part of a fade where the light changes, the origin of a video
// stream that starts late, a damaged or abandoned cache, the sliding average of the scenes seen at ingestion.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "kernels/ref/frame_stats.h"
#include "media/live_scenes.h"
#include "media/shot_cache.h"
#include "media/shot_cutter.h"
#include "media/shot_probe.h"
#include "media/shot_timeline.h"

using namespace kirari::media;
using Catch::Approx;

namespace {

constexpr std::int64_t kFrame = 41'667;  // 24 im/s

// A uniform image of average luminance luma (histogram spread over nine bins around it).
ShotFrame flat(std::int64_t index, float luma) {
  ShotFrame f;
  f.pts_us = index * kFrame;
  const float center = luma * kShotBins;
  float total = 0.0F;
  for (int b = 0; b < kShotBins; ++b) {
    const float w = std::max(0.0F, 5.0F - std::abs(static_cast<float>(b) + 0.5F - center));
    f.histogram.at(static_cast<std::size_t>(b)) = w;
    total += w;
  }
  for (float& part : f.histogram) part /= total;
  f.grid.fill(luma);
  f.mean = luma;
  return f;
}

std::vector<Shot> cut(const std::vector<ShotFrame>& frames) {
  ShotCutter cutter;
  std::vector<Shot> shots;
  for (const ShotFrame& f : frames)
    if (auto s = cutter.push(f)) shots.push_back(*s);
  for (const Shot& s : cutter.finish(frames.back().pts_us + kFrame)) shots.push_back(s);
  return shots;
}

}  // namespace

TEST_CASE("shots: a shot ending in a fade stays stable until the fade (B42-03)", "[media][shots]") {
  // One stable second at 0.5, then a second and a half falling to black, without a cut.
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 24; ++i) frames.push_back(flat(i, 0.5F));
  for (int i = 1; i <= 36; ++i)
    frames.push_back(flat(23 + i, 0.5F * (1.0F - (static_cast<float>(i) / 36.0F))));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 1);
  REQUIRE(shots.at(0).fade);
  CHECK(shots.at(0).ramp_to_us > shots.at(0).ramp_from_us);
  ShotTimeline timeline;
  timeline.add(shots.at(0));
  // In the middle of the stable part, the light is the start's: it no longer drifted toward black.
  REQUIRE(timeline.at(12 * kFrame));
  CHECK(timeline.at(12 * kFrame)->stats.mean == Approx(0.5F).margin(0.01));
  // The fade is followed: at the end, the light is the shot's end.
  CHECK(timeline.at(59 * kFrame)->stats.mean < 0.2F);
}

TEST_CASE("shots: a long fade starts where the light changes, at any frame rate", "[media][shots]") {
  // Twenty bright seconds, then a fade to black: at 24 images per second, longer than the edges the start and
  // the end are averaged on; at 60, as short as usual.
  struct Case {
    std::int64_t frame_us;
    std::int64_t fade_us;
  };
  for (const auto& [frame_us, fade_us] : {Case{41'667, 3'000'000}, Case{16'667, 1'500'000}}) {
    CAPTURE(frame_us, fade_us);
    constexpr std::int64_t kStableUs = 20'000'000;
    std::vector<ShotFrame> frames;
    for (std::int64_t pts = 0; pts < kStableUs + fade_us; pts += frame_us) {
      const auto faded =
          static_cast<float>(std::max<std::int64_t>(pts - kStableUs, 0)) / static_cast<float>(fade_us);
      ShotFrame f = flat(0, 0.6F * (1.0F - faded));
      f.pts_us = pts;
      frames.push_back(f);
    }
    const std::vector<Shot> shots = cut(frames);
    REQUIRE(shots.size() == 1);
    REQUIRE(shots.at(0).fade);
    ShotTimeline timeline;
    timeline.add(shots.at(0));
    for (const std::int64_t at : {1'000'000, 10'000'000, 18'400'000, 19'900'000}) {
      CAPTURE(at);
      CHECK(timeline.at(at)->stats.mean == Approx(0.6F).margin(0.005));
    }
    // In the fade, close to the real light.
    CHECK(timeline.at(kStableUs + (fade_us / 2))->stats.mean == Approx(0.3F).margin(0.1));
    CHECK(timeline.at(kStableUs + (fade_us * 9 / 10))->stats.mean < 0.25F);
  }
}

TEST_CASE("shots: a fade covering the whole shot stays interpolated from end to end", "[media][shots]") {
  std::vector<ShotFrame> frames;
  for (int i = 0; i < 72; ++i) frames.push_back(flat(i, 0.6F * (1.0F - static_cast<float>(i) / 72.0F)));
  const std::vector<Shot> shots = cut(frames);
  REQUIRE(shots.size() == 1);
  REQUIRE(shots.at(0).fade);
  ShotTimeline timeline;
  timeline.add(shots.at(0));
  const float begin = timeline.at(0)->stats.mean;
  const float middle = timeline.at(36 * kFrame)->stats.mean;
  const float end = timeline.at(71 * kFrame)->stats.mean;
  CHECK(begin > middle);
  CHECK(middle > end);
}

TEST_CASE("shots: a video stream that starts late leaves no gap at the head (B42-04)", "[media][shots]") {
  ShotTimeline timeline;
  timeline.add(Shot{.start_us = 400'000, .end_us = 5'000'000});
  timeline.add(Shot{.start_us = 5'000'000, .end_us = 9'000'000});
  CHECK(timeline.first_gap_us() == 0);  // unknown origin: the start is missing
  timeline.set_origin_us(400'000);      // the first image seen by an analysis started from the beginning
  CHECK(timeline.first_gap_us() == timeline.end_us());
}

TEST_CASE("shots: a truncated cache with a huge count is refused (B42-06)", "[media][shots]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-shot-cache-edges";
  std::filesystem::remove_all(dir);
  const std::string key = "cccccccccccccccc";
  std::vector<Shot> shots(1);
  shots.at(0) = Shot{.start_us = 0, .end_us = 1'000'000};
  REQUIRE(save_shot_cache(dir, key, shots, true));
  REQUIRE(load_shot_cache(dir, key));
  const std::filesystem::path file = dir / (key + ".shots");
  std::string bytes;
  {
    std::ifstream in(file, std::ios::binary);
    bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  // After the magic (8), the analysis version (4) and the variant (4): the number of shots.
  REQUIRE(bytes.size() > 20);
  const std::uint32_t huge = 199'999;
  std::memcpy(bytes.data() + 16, &huge, sizeof huge);
  std::ofstream(file, std::ios::binary | std::ios::trunc) << bytes;
  CHECK_FALSE(load_shot_cache(dir, key));
  std::filesystem::remove_all(dir);
}

// A cache whose shots overlap or go back is not read; the timeline wants them in order, edge to edge at most.
TEST_CASE("shots: a cache with overlapping shots is redone", "[media][shots]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-shot-cache-order";
  std::filesystem::remove_all(dir);
  std::vector<Shot> shots(2);
  shots.at(0) = Shot{.start_us = 0, .end_us = 1'000'000};
  shots.at(1) = Shot{.start_us = 500'000, .end_us = 1'500'000};
  REQUIRE(save_shot_cache(dir, "1111111111111111", shots, true));  // writing does not judge
  CHECK_FALSE(load_shot_cache(dir, "1111111111111111"));
  shots.at(1) = Shot{.start_us = 1'000'000, .end_us = 1'500'000};  // edge to edge: read back
  REQUIRE(save_shot_cache(dir, "2222222222222222", shots, true));
  const auto kept = load_shot_cache(dir, "2222222222222222");
  REQUIRE(kept);
  CHECK(kept->shots.size() == 2);
  std::filesystem::remove_all(dir);
}

TEST_CASE("shots: the leftovers of an interrupted cache write are removed (B33-07, B36-04)",
          "[media][shots]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-shot-cache-orphans";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto touch = [&](const std::string& name, std::chrono::hours age) {
    const std::filesystem::path path = dir / name;
    std::ofstream(path, std::ios::binary) << "rest";
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now() - age);
    return path;
  };
  const auto old_part = touch("dddddddddddddddd.shots.part", std::chrono::hours(2));
  const auto old_tmp = touch(".dddddddddddddddd.shots.123-4.tmp", std::chrono::hours(2));
  const auto fresh = touch("eeeeeeeeeeeeeeee.shots.part", std::chrono::hours(0));
  std::vector<Shot> shots(1);
  shots.at(0) = Shot{.start_us = 0, .end_us = 1'000'000};
  REQUIRE(save_shot_cache(dir, "ffffffffffffffff", shots, true));
  CHECK_FALSE(std::filesystem::exists(old_part));
  CHECK_FALSE(std::filesystem::exists(old_tmp));
  CHECK(std::filesystem::exists(fresh));  // a write maybe in progress
  // No temporary left by the write itself.
  for (const auto& entry : std::filesystem::directory_iterator(dir))
    CHECK(entry.path().extension() != ".tmp");
  std::filesystem::remove_all(dir);
}

TEST_CASE("shots: the scene seen at ingestion follows a slow drift of the light (B42-12)", "[media][shots]") {
  // A horizontal gradient around v: a spread histogram, like a real image (a uniform flat area would change
  // bin at each step and make a cut).
  const auto gray = [](float v) {
    kirari::kernels::RgbImage image(64, 36);
    for (int y = 0; y < 36; ++y)
      for (int x = 0; x < 64; ++x)
        for (auto& plane : image.planes) plane.at(x, y) = v * (0.5F + (static_cast<float>(x) / 64.0F));
    const auto counts = kirari::kernels::ref::frame_counts(image, kirari::kernels::FrameTransfer::Sdr);
    REQUIRE(counts);
    return kirari::kernels::ref::frame_stats_of(*counts);
  };
  LiveScenes live;
  std::int64_t index = 0;
  for (; index < 600; ++index) live.push(index * kFrame, gray(0.5F));  // 25 s of still shot
  const auto before = live.at((index - 1) * kFrame);
  REQUIRE(before);
  // The light drops slowly, without a cut: from 0.5 to 0.4 in ten seconds.
  for (int step = 1; step <= 240; ++step, ++index)
    live.push(index * kFrame, gray(0.5F - (0.1F * static_cast<float>(step) / 240.0F)));
  const auto after = live.at((index - 1) * kFrame);
  REQUIRE(after);
  CHECK(after->serial == before->serial);  // the same scene
  // The cumulative average would stay around 0.486; the sliding average follows the drop.
  CHECK(after->stats.mean < 0.45F);
}

// A stuck analysis (a read blocked on a silent network share, here the cache that does not hand back control)
// no longer freezes closing: past stop_limit, its thread is handed to abandon. Before, destruction joined the
// thread without a delay, on the window thread.
TEST_CASE("shots: closing does not wait for a suspended analysis (B30-01)", "[media][shots]") {
  auto release = std::make_shared<std::atomic<bool>>(false);
  std::jthread abandoned;
  std::function<bool()> abandoned_stopped;
  ShotProbeOptions options;
  options.preload = [release](ShotTimeline& /*timeline*/) {
    while (!release->load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return true;
  };
  options.abandon = [&](std::jthread thread, std::function<bool()> stopped) {
    abandoned = std::move(thread);
    abandoned_stopped = std::move(stopped);
  };
  options.stop_limit = std::chrono::milliseconds(50);
  auto timeline = std::make_shared<ShotTimeline>();
  auto probe = ShotProbe::start("nonexistent.mkv", timeline, 0, options);
  const auto before = std::chrono::steady_clock::now();
  probe.reset();
  CHECK(std::chrono::steady_clock::now() - before < std::chrono::seconds(2));
  REQUIRE(abandoned.joinable());
  CHECK_FALSE(abandoned_stopped());
  release->store(true);  // reading hands back control: the thread finishes alone, on the state it shares
  abandoned.join();
  CHECK(abandoned_stopped());
}

TEST_CASE("C36-02: two variants of the same episode (two screens) each keep their analysis",
          "[media][shots]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-shot-cache-variants";
  std::filesystem::remove_all(dir);
  const std::string key = "abababababababab";
  std::vector<Shot> hdr(1);
  hdr.at(0) = Shot{.start_us = 0, .end_us = 1'000'000};
  std::vector<Shot> sdr(2);
  sdr.at(0) = Shot{.start_us = 0, .end_us = 500'000};
  sdr.at(1) = Shot{.start_us = 500'000, .end_us = 1'000'000};
  constexpr std::uint32_t kHdrScreen = 0x2bc;  // flash gain of a 1000-nit screen
  constexpr std::uint32_t kSdrScreen = 0x0c8;
  REQUIRE(save_shot_cache(dir, key, hdr, true, kShotCacheKeep, {}, kHdrScreen));
  REQUIRE(save_shot_cache(dir, key, sdr, true, kShotCacheKeep, {}, kSdrScreen));
  // Before: the second overwrote the first, and each screen change redid the pre-analysis.
  const auto on_hdr = load_shot_cache(dir, key, kHdrScreen);
  const auto on_sdr = load_shot_cache(dir, key, kSdrScreen);
  REQUIRE(on_hdr);
  REQUIRE(on_sdr);
  CHECK(on_hdr->shots.size() == 1);
  CHECK(on_sdr->shots.size() == 2);
  CHECK_FALSE(load_shot_cache(dir, key, 0x1234));
  std::filesystem::remove_all(dir);
}
