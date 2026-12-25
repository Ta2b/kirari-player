#include "app/play/live/chain_shots.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/eventually.h"
#include "../../support/scratch_dir.h"
#include "app/play/player/options.h"
#include "app/play/player/pumped_task.h"
#include "chain/plan/gpu_facts.h"
#include "chain/run/live_settings.h"
#include "clip_writer.h"
#include "upscale_rig.h"

extern "C" {
#include <libavutil/error.h>
}

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kirari::app::play {
namespace {

// The end of the analysis, as an export waits for it.
bool settles(ShotWork& work) {
  for (int i = 0; i < 1200 && !shots_settled(work); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  return shots_settled(work);
}

}  // namespace

TEST_CASE("Pre-analysis: no shots to read for an HDR source without native grade, limiter or interpolation",
          "[app][shots]") {
  PlaySettings settings;
  settings.grade = true;
  settings.hdr_native = false;
  settings.flash_guard = false;
  settings.rife_factor = 0;
  ShotWork work;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.source_hdr = true});
  CHECK(work.current.probe == nullptr);
  CHECK(work.current.timeline == nullptr);
}

TEST_CASE("Pre-analysis: nothing without grade, limiter or interpolation", "[app][shots]") {
  PlaySettings settings;
  settings.grade = false;
  settings.flash_guard = false;
  settings.rife_factor = 0;
  ShotWork work;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{});
  CHECK(work.current.probe == nullptr);
  CHECK(work.current.timeline == nullptr);
}

// Interpolation always takes its cuts from the shots (--no-shot-cuts is removed, docs/interpolation.md): a
// player's ShotWork starts the analysis for it alone.
TEST_CASE("Pre-analysis: without grade, it starts when interpolation reads the shot cuts (A42-09)",
          "[app][shots]") {
  PlaySettings settings;
  settings.grade = false;
  settings.flash_guard = false;
  settings.rife_factor = 2;
  ShotWork work;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.source_hdr = true});
  REQUIRE(work.current.probe != nullptr);  // it will fail on this file, without disturbing playback
  CHECK(work.current.timeline != nullptr);
  // Neither grade nor interpolation: it stops.
  settings.rife_factor = 0;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.source_hdr = true});
  CHECK(work.current.probe == nullptr);
}

// The flash limiter applies to every source and every output (docs/flash-limiter.md): the analysis starts.
TEST_CASE("Pre-analysis: the limiter starts it everywhere", "[app][shots]") {
  PlaySettings settings;
  settings.grade = false;
  settings.flash_guard = true;
  ShotWork hdr_source;
  open_shots(hdr_source, "nonexistent.mkv", settings, 0, ShotOutput{.source_hdr = true, .hdr_output = true});
  CHECK(hdr_source.current.probe != nullptr);
}

// In HDR output, the grade drops per-shot exposure and the headroom by scene; it only reads dangerous flashes
// from the shots. Without the limiter or interpolation, the second decode of the whole file does not start.
TEST_CASE("Pre-analysis: with HDR output, only with the flash limiter", "[app][shots]") {
  PlaySettings settings;
  settings.grade = true;
  settings.hdr_native = true;
  settings.flash_guard = false;
  settings.rife_factor = 0;
  ShotWork work;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.hdr_output = true});
  CHECK(work.current.probe == nullptr);
  settings.flash_guard = true;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.hdr_output = true});
  CHECK(work.current.probe != nullptr);
  // In SDR output, the curve follows the shot: the analysis starts without the limiter.
  settings.flash_guard = false;
  ShotWork sdr;
  open_shots(sdr, "nonexistent.mkv", settings, 0, ShotOutput{.hdr_output = false});
  CHECK(sdr.current.probe != nullptr);
}

// At an analysis's resume point (a seek, a resume), the next shot starts without a real cut where the
// followed shot ended. Before, each new shot number was a cut: the light jumped in the middle of a real shot.
TEST_CASE("Grade: a shot cut at the analysis's resume point is not a cut", "[app][shots]") {
  const ShotScene resumed{.start_us = 5'000'000, .end_us = 9'000'000, .cut_before = false, .planned = true};
  CHECK(continues_shot(resumed, 5'000'000));
  CHECK(continues_shot(resumed, 4'960'000));  // the resume frame lands within 0.1 s
  // A real cut, a shot far from the previous one, nothing followed before, a scene seen at ingestion: cuts.
  ShotScene cut = resumed;
  cut.cut_before = true;
  CHECK_FALSE(continues_shot(cut, 5'000'000));
  CHECK_FALSE(continues_shot(resumed, 3'000'000));
  CHECK_FALSE(continues_shot(resumed, -1));
  ShotScene live = resumed;
  live.planned = false;
  CHECK_FALSE(continues_shot(live, 5'000'000));
}

}  // namespace kirari::app::play

namespace kirari::app::play {

// A shot only enters the timeline at its end, its flash gains as they come: the gains of a shot still open
// were ignored for the ingestion's, without lead and without red (F30-03).
TEST_CASE("Flashes: the gains of a shot still open are used", "[app][shots]") {
  media::ShotTimeline timeline;
  const media::FlashDim pre{.pts_us = 0, .gain = 0.3F};
  timeline.add_dims(std::span(&pre, 1));
  const auto chosen = chosen_dim(&timeline, 0, std::nullopt);
  REQUIRE(chosen);
  CHECK(chosen->gain == Catch::Approx(0.3F));
  // With the ingestion's gains too: the lower of the two.
  const media::FlashDim live{.pts_us = 0, .gain = 0.6F};
  CHECK(chosen_dim(&timeline, 0, live)->gain == Catch::Approx(0.3F));
  // No timeline for this video: the ingestion.
  CHECK(chosen_dim(nullptr, 0, live)->gain == Catch::Approx(0.6F));
}

// Two held drawings on a fixed-rate display, shown at the vsyncs 7 ms after and 7 ms before their pts: the
// next one opens a shot, whose light must be ready for it.
TEST_CASE("Shots: the coming frame is found by what the last two show, not by their vsyncs", "[app][shots]") {
  constexpr std::int64_t kSourceUs = 41'708;
  const auto lone = [](std::int64_t source, std::int64_t shift_us) {
    return RingFrame{.pts_us = (source * kSourceUs) + shift_us, .source_us = source * kSourceUs};
  };
  ComingFrame coming;
  coming.note(lone(10, 7'000));
  coming.note(lone(11, -7'000));
  coming.note(lone(11, -7'000));  // asked again at the next round
  CHECK(coming.after(lone(11, -7'000)) == 12 * kSourceUs);
  // Between two interpolated frames, their instants.
  coming.note({.pts_us = 500'000, .t_num = 1, .t_den = 3});
  coming.note({.pts_us = 516'683, .t_num = 2, .t_den = 3});
  CHECK(coming.after({.pts_us = 516'683, .t_num = 2, .t_den = 3}) == 533'366);
}

// With interpolation, a cut leaves its pair without intermediate frames: after the last source of a shot
// comes the first of the next one, a whole source later and not one output frame.
TEST_CASE("Shots: with interpolation, what follows a source is the next one", "[app][shots]") {
  constexpr std::int64_t kSourceUs = 41'708;
  const auto source = [](std::int64_t n) {
    return RingFrame{.pts_us = n * kSourceUs, .source_us = n * kSourceUs};
  };
  const int factor = GENERATE(2, 4);
  CAPTURE(factor);
  ComingFrame coming;
  RingFrame newest;
  for (std::int64_t n = 8; n < 10; ++n) {
    coming.note(source(n));
    for (int i = 1; i < factor; ++i) {
      newest = {.pts_us = (n * kSourceUs) + (i * kSourceUs / factor), .t_num = i, .t_den = factor};
      coming.note(newest);
    }
  }
  // Between two sources, the next output frame.
  CHECK(coming.after(newest) == 10 * kSourceUs);
  newest = source(10);  // the cut is on 11
  coming.note(newest);
  CHECK(coming.after(newest) == 11 * kSourceUs);
  CHECK(coming.shot_after(newest) == 11 * kSourceUs);
  // The grade of the shot that opens waits for it: the last source shown again at another vsync keeps its
  // own.
  RingFrame again = source(10);
  again.pts_us += kSourceUs / 2;
  CHECK_FALSE(shows_past(again, content_us(newest), newest.epoch));
  CHECK(shows_past(source(11), content_us(newest), newest.epoch));
  RingFrame early = source(11);
  early.pts_us = newest.pts_us - 7'000;  // on a vsync before
  CHECK(shows_past(early, content_us(newest), newest.epoch));
  again.epoch = newest.epoch + 1;  // after a seek
  CHECK(shows_past(again, content_us(newest), newest.epoch));
}

// The film taken out of a telecine: its pictures come unevenly out of the file, whose instants date the
// shots.
TEST_CASE("Shots: the coming frame of a telecine is dated by the file", "[app][shots]") {
  constexpr std::int64_t kFilmUs = 41'708;
  ComingFrame coming;
  coming.note({.pts_us = 10 * kFilmUs, .source_us = 10 * kFilmUs, .file_us = 420'000});
  RingFrame newest{.pts_us = 11 * kFilmUs, .source_us = 11 * kFilmUs, .file_us = 453'000};
  coming.note(newest);
  CHECK(coming.shot_after(newest) == 453'000 + kFilmUs);  // the next source has not arrived
  newest.next_file_us = 503'000;
  CHECK(coming.shot_after(newest) == 503'000);
  CHECK(coming.after(newest) == 12 * kFilmUs);
  // Any other source: the instant it is shown at.
  const RingFrame plain{.pts_us = 11 * kFilmUs, .source_us = 11 * kFilmUs};
  CHECK(coming.shot_after(plain) == coming.after(plain));
}

// An anime on twos: the drawing held at the end of a shot is not sent to the screen, and the shot that opens
// is only seen once its first frame has arrived. That frame takes its grade all the same.
TEST_CASE("Shots: the grade changes at the cut, whether the shots end and start on held drawings or not",
          "[app][shots][stage]") {
  const bool interpolated = GENERATE(true, false);
  const bool held_before = GENERATE(true, false);
  const bool held_after = GENERATE(true, false);
  CAPTURE(interpolated, held_before, held_after);
  upscale_test::Rig rig;
  rig.backend.score(SourceId{5}, SourceId{6}, 0.5, 1000);  // the cut: 6 opens the shot
  if (held_before) rig.backend.score(SourceId{4}, SourceId{5}, 0.0, 0);
  if (held_after) rig.backend.score(SourceId{6}, SourceId{7}, 0.0, 0);
  UpscaleSetup setup = rig.setup(interpolated);
  if (interpolated) setup.rife_motion = &rig.motion;
  setup.rife = nullptr;
  setup.skip_held = true;
  rig.start(std::move(setup));
  for (std::uint32_t id = 1; id <= 9; ++id) {
    rig.feed(id, id);
    REQUIRE(upscale_test::drained(rig));
  }
  rig.stage.reset();
  constexpr std::int64_t kCutUs = 6 * upscale_test::kPeriodUs;
  ComingFrame coming;
  std::optional<RingFrame> newest;  // the last frame received when the new shot is seen
  const std::vector<RingFrame> frames = rig.sink.frames();
  for (const RingFrame& frame : frames) {
    coming.note(frame);
    newest = frame;
    if (coming.shot_after(frame) >= kCutUs) break;
  }
  REQUIRE(newest);
  const auto first = std::ranges::find_if(frames, [&](const RingFrame& frame) {
    return takes_change(frame, content_us(*newest), newest->epoch, kCutUs);
  });
  REQUIRE(first != frames.end());
  CHECK(content_us(*first) == kCutUs);
  // Without the start of the shot (a scene seen at ingestion): what follows the last frame received.
  CHECK_FALSE(takes_change(*newest, content_us(*newest), newest->epoch, kNoPts));
}

// The cached shots of a progressive video stay valid; those of a telecine, once dated by an evened film, do
// not, nor those NVDEC measured on the reduced lines of its fields.
TEST_CASE("Pre-analysis: the cache of a video in fields or with hidden edges has its own variant",
          "[app][shots]") {
  const auto variant = [](bool nvdec, const media::TrackInfo& video) {
    ShotWork work;
    if (nvdec) work.probe.cuvid_resize = media::kProbeCuvidSize;
    open_whole_shots(work, "nonexistent.mkv", video);
    return work.current.variant;
  };
  constexpr std::uint32_t kSoftware = (100U << 1U) + (1U << 31U);
  CHECK(variant(false, {}) == kSoftware);
  CHECK(variant(true, {}) == kSoftware + 1U);
  const media::TrackInfo interlaced{.interlaced = true};
  CHECK(variant(false, interlaced) == kSoftware);
  CHECK(variant(true, interlaced) == kSoftware);
  const media::TrackInfo hard{.inverse_telecine = true, .interlaced = true};
  const media::TrackInfo soft{.soft_telecine = true};
  CHECK(variant(false, hard) == kSoftware + (1U << 29U));
  CHECK(variant(true, hard) == variant(false, hard));
  CHECK(variant(true, soft) == variant(false, hard));
  // The edges the file hides were measured with the rest, and NVDEC's reduced images still hold them.
  const media::TrackInfo cropped{.crop = {.top = 140, .bottom = 140}};
  CHECK(variant(false, cropped) == kSoftware + (1U << 28U));
  CHECK(variant(true, cropped) == variant(false, cropped));
}

// Playback was at 1 s when the export started: the analysis it had begun goes on to the whole video, without
// the playhead that held it back.
TEST_CASE("Pre-analysis: NVDEC is only asked of an NVIDIA card under its own driver", "[app][shots]") {
  const auto asks = [](const GpuFacts& gpu, bool wanted = true) {
    return !shot_work({}, {.probe_nvdec = wanted}, gpu).probe.cuvid_resize.empty();
  };
  CHECK(asks({.vendor = GpuVendor::Nvidia}));
  CHECK_FALSE(asks({.vendor = GpuVendor::Nvidia}, false));
  CHECK_FALSE(asks({.vendor = GpuVendor::Nvidia, .mesa_nvk = true}));
  CHECK_FALSE(asks({.vendor = GpuVendor::Amd}));
  CHECK_FALSE(asks({.vendor = GpuVendor::Intel}));
  CHECK_FALSE(asks({}));
}

TEST_CASE("Pre-analysis: an export waits for the whole video", "[app][shots]") {
  constexpr std::int64_t kDurationUs = 4'000'000;
  const auto clip = media::test::write_clip({.name = "export-shots.mkv",
                                             .width = 320,
                                             .height = 180,
                                             .frames = 96,
                                             .frame_rate = {24, 1},
                                             .shot_frames = 24,
                                             .shot_lumas = {60, 120, 60, 180}});
  REQUIRE(clip);
  PlaySettings settings;
  settings.rife_factor = 2;
  ShotWork work;
  work.probe.lead_us = 100'000;
  open_shots(work, *clip, settings, 1'000'000);
  REQUIRE(work.current.probe != nullptr);
  open_whole_shots(work, *clip, {});
  REQUIRE(settles(work));
  const auto shots = known_shots(work, *clip);
  REQUIRE(shots);
  CHECK(shots->front().start_us == 0);
  CHECK(shots->back().end_us == Catch::Approx(kDurationUs).margin(42'000));
  CHECK(shots_share(work).value_or(0.0F) == Catch::Approx(1.0F).margin(0.02));
  CHECK_FALSE(shots_share(ShotWork{}));
  CHECK(known_shots(work, "another.mkv") == nullptr);
  // The chain reads the cuts in them, under --shot-plan its choices too.
  LiveSettings live;
  give_shots(live, shots, false);
  CHECK(live.cuts().cut_between(1'958'333, 2'000'000) == true);
  CHECK(live.cuts().cut_between(2'000'000, 2'041'667) == false);
  CHECK_FALSE(live.shot_plan().at(2'000'000));
  give_shots(live, shots, true);
  CHECK(live.shot_plan().at(2'000'000));
}

// The share had stopped answering during playback; no jump comes from an export to start the analysis again.
TEST_CASE("Pre-analysis: an export takes up an analysis that lost its file", "[app][shots]") {
  const auto clip = media::test::write_clip({.name = "export-lost-shots.mkv",
                                             .width = 320,
                                             .height = 180,
                                             .frames = 96,
                                             .frame_rate = {24, 1},
                                             .shot_frames = 24,
                                             .shot_lumas = {60, 120, 60, 180}});
  REQUIRE(clip);
  PlaySettings settings;
  settings.rife_factor = 2;
  ShotWork work;
  work.probe.read_fault = {.after_packets = 60, .count = 1000, .error = AVERROR(EIO), .io_budget_ms = 50};
  open_shots(work, *clip, settings, 0);
  REQUIRE(settles(work));
  REQUIRE(work.current.probe->failure());
  REQUIRE(work.current.timeline->end_us() < 3'000'000);
  open_whole_shots(work, *clip, {});
  CHECK_FALSE(shots_settled(work));
  REQUIRE(settles(work));
  CHECK_FALSE(work.current.probe->failure());
  const auto shots = known_shots(work, *clip);
  REQUIRE(shots);
  CHECK(shots->front().start_us == 0);
  CHECK(shots->back().end_us == Catch::Approx(4'000'000).margin(42'000));
  CHECK(shots_share(work).value_or(0.0F) == Catch::Approx(1.0F).margin(0.02));
}

#ifndef _WIN32  // a named pipe holds the read until the test opens its other end
// A share that fell silent while the cache was read, the shots no longer wanted, then wanted again: the
// analysis left to itself still writes what it reads.
TEST_CASE("Pre-analysis: started again, it shares nothing of the cache with the one left behind",
          "[app][shots]") {
  const auto clip = media::test::write_clip({.name = "shots-stuck-cache.mkv", .frames = 24});
  REQUIRE(clip);
  const kirari::test::ScratchDir dir("shots-stuck-cache");
  PlaySettings on;
  on.rife_factor = 2;
  PlaySettings off;
  off.grade = false;
  off.flash_guard = false;
  off.rife_factor = 0;
  ShotWork work;
  work.cache_dir = dir.path();
  work.probe.stop_limit = std::chrono::milliseconds(50);
  // The name the cache gives this video, taken by a pipe that nobody writes to.
  open_shots(work, *clip, on, 0);
  REQUIRE(settles(work));
  work = ShotWork{.cache_dir = work.cache_dir, .probe = work.probe};
  REQUIRE(settle_abandoned_threads(std::chrono::seconds(5)));
  REQUIRE_FALSE(std::filesystem::is_empty(dir.path()));
  const std::filesystem::path cached = std::filesystem::directory_iterator(dir.path())->path();
  std::filesystem::remove(cached);
  REQUIRE(mkfifo(cached.c_str(), 0600) == 0);

  open_shots(work, *clip, on, 0);
  const std::shared_ptr<ShotJob::Cache> left = work.current.cache;
  open_shots(work, *clip, off, 0);
  CHECK(abandoned_running() == 1);
  open_shots(work, *clip, on, 0);
  CHECK_FALSE(left->read);
  CHECK(work.current.cache != left);

  open_shots(work, *clip, off, 0);
  CHECK(kirari::test::eventually([&] {
    if (const int end = open(cached.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC); end >= 0) close(end);
    return abandoned_running() == 0;
  }));
}
#endif

// A file the analysis cannot read does not hold the export: it goes on with RIFE's own measurement, as
// playback does.
TEST_CASE("Pre-analysis: a refused analysis does not hold the export", "[app][shots]") {
  ShotWork work;
  open_whole_shots(work, "nonexistent.mkv", {});
  CHECK(settles(work));
  CHECK(known_shots(work, "nonexistent.mkv") == nullptr);
}

}  // namespace kirari::app::play
