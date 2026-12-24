// The gpu stage (upscale_stage.h) on the rig without a GPU (stage_rig.h): one output per frame without
// interpolation, RIFE's intermediate frames and their pts, scene cuts and held drawings without RIFE, the
// factor changed live, the seek, the late clock, DistilDRBA waiting for the next one, the slot protocol,
// start-up refusals, and stopping on a refused frame.
#include "chain/run/upscale_stage.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/player/links.h"
#include "app/play/player/options.h"
#include "chain/run/live_settings.h"
#include "core/clock.h"
#include "doubles.h"
#include "media/shot_cutter.h"
#include "stage_rig.h"
#include "upscale_rig.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;
using namespace upscale_test;

// The expected lane of a log job ("ingest 3": measure); empty for the others (alloc).
std::string lane_of(std::string_view entry) {
  if (entry.starts_with("ingest") || entry.starts_with("scores_") || entry == "rife_input" ||
      entry == "rife_pair")
    return "measure";
  if (entry == "engine span" || entry.starts_with("write")) return "upscale";
  if (entry.starts_with("engine rife") || entry.starts_with("rife_") || entry.starts_with("warp_blend") ||
      entry.starts_with("flow_max"))
    return "interpolate";
  return "";
}

// Each log job on its lane; how many on each.
std::map<std::string, int> check_lanes(const std::vector<std::string>& laned) {
  std::map<std::string, int> per_lane;
  for (const std::string& line : laned) {
    const std::size_t space = line.find(' ');
    const std::string want = lane_of(std::string_view(line).substr(space + 1));
    if (want.empty()) continue;
    INFO(line);
    CHECK(line.substr(0, space) == want);
    ++per_lane[want];
  }
  return per_lane;
}

}  // namespace

TEST_CASE("gpu stage: without interpolation, one output per frame, slots and semaphores in order",
          "[app][stage]") {
  Rig rig;
  rig.start(rig.setup(false));
  rig.feed(1, 6);
  REQUIRE(rig.collect(6));
  rig.stage.reset();

  const std::vector<RingFrame> frames = rig.sink.frames();
  CHECK(shape_of(frames) == std::vector<std::string>{"1", "2", "3", "4", "5", "6"});
  CHECK(pts_of(frames) == std::vector<std::int64_t>{40'000, 80'000, 120'000, 160'000, 200'000, 240'000});
  for (std::size_t i = 0; i < frames.size(); ++i) {
    CHECK(frames[i].slot == i % 4);  // slots returned in order are taken back in order
    CHECK(frames[i].generation == 1);
    CHECK(frames[i].ready_value % 2 == 1);
  }
  // Each write waits for the value returned by main (ready + 1) and signals the next one, odd.
  const std::vector<test::RingWritten> written = rig.backend.written();
  REQUIRE(written.size() == 6);
  CHECK(written[0].wait_value == 0);
  CHECK(written[0].signal_value == 1);
  CHECK(written[4].slot == 0);
  CHECK(written[4].wait_value == 2);
  CHECK(written[4].signal_value == 3);
  CHECK(rig.backend.count("engine span") == 6);
  CHECK(rig.backend.count("engine rife") == 0);
  CHECK(rig.credits.load() == 6);
  CHECK(rig.reported().empty());
}

// The dates of the pair, not the announced rate, say how far apart its outputs are (RingFrame::spacing_us).
TEST_CASE("gpu stage: each output carries the spacing of its own pair", "[app][stage]") {
  const bool interpolated = GENERATE(false, true);
  CAPTURE(interpolated);
  Rig rig;
  rig.backend.score(SourceId{4}, SourceId{5}, 0.5, 1000);  // scene cut
  rig.start(rig.setup(interpolated));
  // 25 fps, a slow pair of 200 ms, one of 500 ms (too long to interpolate), then 25 fps again.
  const std::vector<std::int64_t> pts{40'000, 80'000, 280'000, 780'000, 820'000, 860'000};
  for (std::uint32_t id = 1; id <= pts.size(); ++id)
    REQUIRE(rig.push(test::host_frame(id, kWidth, kHeight, pts[id - 1], 0)));
  REQUIRE(rig.collect(interpolated ? 9 : 6));
  rig.stage.reset();
  std::vector<std::int64_t> spacings;
  for (const RingFrame& frame : rig.sink.frames()) spacings.push_back(frame.spacing_us);
  if (interpolated) {
    // Nothing before the first; the cut, left without its middle on purpose, keeps the ×2 spacing.
    CHECK(shape_of(rig.sink.frames()) ==
          std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4", "5", "5-6", "6"});
    CHECK(spacings ==
          std::vector<std::int64_t>{0, 20'000, 20'000, 100'000, 100'000, 500'000, 20'000, 20'000, 20'000});
  } else {
    CHECK(spacings == std::vector<std::int64_t>{0, 40'000, 200'000, 500'000, 40'000, 40'000});
  }
}

TEST_CASE("×1: the upscaled frame leaves through enqueue_ring, only once", "[app][stage]") {
  Rig rig;
  rig.start(rig.setup(false));
  rig.feed(1, 6);
  REQUIRE(rig.collect(6));
  rig.stage.reset();
  // One frame: one enqueue_ring, which does SPAN and the write of its slot; nothing else writes.
  CHECK(rig.backend.count("enqueue_ring") == 6);
  CHECK(rig.backend.count("engine span") == 6);
  CHECK(rig.backend.written().size() == 6);
  const std::vector<std::string> log = rig.backend.log();
  for (std::size_t i = 0; i + 1 < log.size(); ++i) {
    if (log[i] != "enqueue_ring") continue;
    INFO("input " << i);
    CHECK(log[i + 1] == "engine span");
    REQUIRE(i + 2 < log.size());
    CHECK(log[i + 2].starts_with("write "));
  }
  CHECK(rig.reported().empty());
}

TEST_CASE("gpu stage: RIFE ×2, one intermediate frame per pair; cut and held drawing without RIFE",
          "[app][stage]") {
  Rig rig;
  rig.backend.score(SourceId{3}, SourceId{4}, 0.5, 1000);  // scene cut
  rig.backend.score(SourceId{5}, SourceId{6}, 0.0, 0);     // held drawing
  rig.start(rig.setup(true));
  rig.feed(1, 6);
  REQUIRE(rig.collect(9));
  rig.stage.reset();

  const std::vector<RingFrame> frames = rig.sink.frames();
  CHECK(shape_of(frames) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4", "4-5", "5", "6"});
  CHECK(pts_of(frames) == std::vector<std::int64_t>{40'000, 60'000, 80'000, 100'000, 120'000, 160'000,
                                                    180'000, 200'000, 240'000});
  // The cut (4) and the held drawing (6) are marked: their gap is not a miss.
  std::vector<std::int64_t> marked;
  for (const RingFrame& f : frames) {
    if (f.uninterpolated) marked.push_back(f.pts_us);
  }
  CHECK(marked == std::vector<std::int64_t>{160'000, 240'000});
  CHECK(rig.backend.count("engine rife") == 3);
  CHECK(rig.backend.count("rife_input") == 3);
  CHECK(rig.backend.count("rife_crop") == 3);
  // SPAN on each source except the held drawing, which reuses the previous one's upscale.
  CHECK(rig.backend.count("engine span") == 5 + 3);  // + the three intermediate frames
  const RifeCounts counts = rig.live->counts();
  CHECK(counts.pairs == 5);
  CHECK(counts.interpolated == 3);
  CHECK(counts.cuts == 1);
  CHECK(counts.held == 1);
  CHECK(counts.late == 0);
  CHECK(rig.reported().empty());
}

// Source 4 opens a shot. Playback shows the film evenly, 15 ms before the instants the file gives its
// pictures, which date the shots: on its own instants, the cut would fall between 4 and 5.
TEST_CASE("gpu stage: a telecined source finds its cuts at the file's instants", "[app][stage]") {
  constexpr std::int64_t kFileLeadUs = 15'000;
  const auto drba = GENERATE(false, true);
  CAPTURE(drba);
  Rig rig;
  // RIFE's measurement alone sees no cut there; with the shots', either would do.
  rig.backend.score(SourceId{3}, SourceId{4}, 0.10, 1000);
  rig.backend.score(SourceId{4}, SourceId{5}, 0.10, 1000);
  media::Shot first;
  first.end_us = 4 * kPeriodUs + kFileLeadUs;
  first.cut_before = false;
  media::Shot second;
  second.start_us = first.end_us;
  second.end_us = 1'000'000;
  rig.live->cuts().set_shots(std::vector<media::Shot>{first, second});
  UpscaleSetup s = rig.setup(true);
  if (drba) {
    s.rife = nullptr;
    s.distil_drba = &rig.drba;
  }
  rig.start(std::move(s));
  const auto telecined = [](std::uint32_t id) {
    DecodedFrame frame = test::host_frame(id, kWidth, kHeight, id * kPeriodUs, 0);
    frame.file_us = frame.pts_us + kFileLeadUs;
    return frame;
  };
  for (std::uint32_t id = 1; id <= 6; ++id) REQUIRE(rig.push(telecined(id)));
  rig.stage->post(StreamEnd{.epoch = 0});
  REQUIRE(rig.collect(10));
  rig.stage.reset();

  const std::vector<RingFrame> frames = rig.sink.frames();
  CHECK(shape_of(frames) ==
        std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4", "4-5", "5", "5-6", "6"});
  CHECK(rig.live->counts().cuts == 1);
  for (const RingFrame& f : frames) {
    CAPTURE(f.pts_us, f.left.value, f.right.value);
    CHECK(shot_us(f) == f.pts_us + kFileLeadUs);
  }
}

TEST_CASE("gpu stage: during playback, the source of a held drawing is neither written nor presented",
          "[app][stage]") {
  Rig rig;
  rig.backend.score(SourceId{5}, SourceId{6}, 0.0, 0);  // held drawing
  UpscaleSetup s = rig.setup(true);
  s.skip_held = true;
  rig.start(std::move(s));
  rig.feed(1, 6);
  REQUIRE(rig.collect(9));
  rig.feed(7, 7);
  REQUIRE(rig.collect(11));
  rig.stage.reset();
  const auto frames = rig.sink.frames();
  CHECK(shape_of(frames) ==
        std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4", "4-5", "5", "6-7", "7"});
  CHECK(frames[9].uninterpolated);  // source 6 is missing on purpose
}

TEST_CASE("gpu stage: RIFE ×3, two instants per pair, the input filled once then the instant alone",
          "[app][stage]") {
  Rig rig;
  rig.start(rig.setup(true, Factor{.num = 3, .den = 1}));
  rig.feed(1, 3);
  REQUIRE(rig.collect(7));
  rig.stage.reset();

  const std::vector<RingFrame> frames = rig.sink.frames();
  CHECK(shape_of(frames) == std::vector<std::string>{"1", "1-2", "1-2", "2", "2-3", "2-3", "3"});
  const std::vector<std::int64_t> pts = pts_of(frames);
  CHECK(pts[1] == 53'333);  // 40 ms + 1/3 and 2/3 of a period, rounded
  CHECK(pts[2] == 66'667);
  CHECK(pts[3] == 80'000);
  CHECK(rig.backend.count("engine rife") == 4);
  CHECK(rig.backend.count("rife_input") == 2);  // the pair's frames once
  CHECK(rig.backend.count("rife_time") == 2);   // then the instant alone
}

TEST_CASE("gpu stage: each frame carries its instant in the pair, 0 for a source", "[app][stage]") {
  Rig rig;
  rig.start(rig.setup(true, Factor{.num = 3, .den = 1}));
  rig.feed(1, 3);
  REQUIRE(rig.collect(7));
  rig.stage.reset();
  std::vector<double> instants;
  for (const RingFrame& f : rig.sink.frames())
    instants.push_back(static_cast<double>(f.t_num) / static_cast<double>(f.t_den));
  CHECK(instants == std::vector<double>{0.0, 1.0 / 3.0, 2.0 / 3.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 0.0});
}

TEST_CASE("gpu stage: RIFE motion, one pass in the middle as long as the motion is weak", "[app][stage]") {
  Rig rig;
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "1-2", "1-2", "2", "2-3", "2-3", "3", "3-4", "3-4", "4"});
  CHECK(rig.backend.count("engine rife_motion") == 3);  // one per pair, in the middle
  CHECK(rig.backend.count("flow_max_start") == 3);
  // Each pair waits for its own measurement (F10-02).
  CHECK(rig.backend.count("flow_max_take") == 3);
  CHECK(rig.backend.pending_flow_tickets() == 0);
  CHECK(rig.backend.count("warp_blend") == 6);
}

TEST_CASE(
    "gpu stage: RIFE motion with poses, after a held drawing, b appears in the middle without pass or warp",
    "[app][stage]") {
  const bool skip_held = GENERATE(true, false);
  Rig rig;
  rig.backend.score(SourceId{1}, SourceId{2}, 0.0, 0);  // held drawing
  rig.live->set_keep_poses(true);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.skip_held = skip_held;
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(skip_held ? 4 : 6));
  rig.stage.reset();
  const auto frames = rig.sink.frames();
  if (skip_held) {
    // The pair (2, 3) follows the held drawing: b at 1/2, a single write; source 3 is not rewritten, the gap
    // is marked on the next one.
    CHECK(shape_of(frames) == std::vector<std::string>{"1", "3", "3-4", "4"});
    CHECK(frames[1].pts_us == 100'000);
    CHECK(frames[1].uninterpolated);  // source 2 (held) is missing on purpose
    CHECK(frames[2].uninterpolated);  // source 3, already on screen, too
    CHECK(rig.backend.count("engine rife_motion") == 1);
    CHECK(rig.backend.count("warp_blend") + rig.backend.count("warp_blend_poses") == 1);
  } else {
    CHECK(shape_of(frames) == std::vector<std::string>{"1", "2", "2-3", "3", "3-4", "4"});
    CHECK(rig.backend.count("engine rife_motion") == 2);
  }
}

TEST_CASE("gpu stage: RIFE motion, motion that picks up counts at once, then without a middle",
          "[app][stage]") {
  Rig rig;
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.feed(1, 3);  // (1,2) and (2,3) calm
  REQUIRE(rig.collect(7));
  rig.backend.motion_max(40.0F);
  rig.feed(4, 5);
  REQUIRE(rig.collect(7 + 6));
  rig.stage.reset();
  // (3,4) decides on its own middle, strong: three passes (F10-02). It makes (4,5) run at each instant
  // without a middle (two passes).
  CHECK(rig.backend.count("engine rife_motion") == 1 + 1 + 3 + 2);
  CHECK(rig.backend.count("flow_max_now") == 0);
}

TEST_CASE("gpu stage: RIFE motion with poses, a strong motion has RIFE at each instant (audit F10)",
          "[app][stage]") {
  Rig rig;
  rig.live->set_keep_poses(true);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.feed(1, 3);  // (1,2) and (2,3) calm: the middle alone, extrapolated
  REQUIRE(rig.collect(7));
  CHECK(rig.backend.count("engine rife_motion") == 2);
  rig.backend.motion_max(40.0F);
  rig.feed(4, 5);
  REQUIRE(rig.collect(7 + 6));
  rig.stage.reset();
  // (3,4) and (4,5), each on its own strong measurement: the middle (the next pair's poses) and RIFE at 1/3
  // and 2/3 (F10-02).
  CHECK(rig.backend.count("engine rife_motion") == 2 + 3 + 3);
  CHECK(rig.backend.count("flow_max_now") == 0);
}

TEST_CASE("gpu stage: RIFE motion with poses, a single intermediate frame measured too (×1.5)",
          "[app][stage]") {
  // In Fast on a loaded GPU, or at ×1.5, the pair has only one instant, rarely at 1/2: without a measurement
  // of the middle, strong motion kept the extrapolated middle (hatching, doubled outlines).
  Rig rig;
  rig.live->set_keep_poses(true);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 2});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.feed(1, 5);  // calm: the middle alone, one pass per pair
  REQUIRE(rig.collect(7));
  CHECK(rig.backend.count("engine rife_motion") == 4);
  // One measurement per pair. The first pair's is read back at once and kept.
  CHECK(rig.backend.count("flow_max_start") == 4);
  rig.backend.motion_max(40.0F);
  rig.feed(6, 11);
  REQUIRE(rig.collect(16));
  rig.stage.reset();
  // Six more pairs, each measured and decided on its own measurement (F10-02): RIFE also at the instant
  // outside the middle, from the first one.
  CHECK(rig.backend.count("flow_max_start") == 10);
  CHECK(rig.backend.count("engine rife_motion") == 4 + (6 * 2));
  CHECK(rig.backend.count("flow_max_now") == 0);
}

TEST_CASE("gpu stage: measurements, SPAN and RIFE each on its lane, SPAN before the warp too",
          "[app][stage]") {
  SECTION("RIFE image ×3") {
    Rig rig;
    rig.start(rig.setup(true, Factor{.num = 3, .den = 1}));
    rig.feed(1, 3);
    REQUIRE(rig.collect(7));
    rig.stage.reset();
    const std::map<std::string, int> per_lane = check_lanes(rig.backend.laned());
    CHECK(per_lane.size() == 3);
    CHECK(rig.backend.count("engine rife") == 4);
  }
  SECTION("RIFE motion, warp after SPAN: SPAN queued in the middle of the pair's work") {
    Rig rig;
    UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
    s.rife = nullptr;
    s.rife_motion = &rig.motion;
    s.warp_after_span = true;
    rig.start(std::move(s));
    rig.feed(1, 4);
    REQUIRE(rig.collect(10));
    rig.stage.reset();
    const std::map<std::string, int> per_lane = check_lanes(rig.backend.laned());
    CHECK(per_lane.size() == 3);
    CHECK(rig.backend.count("engine span") == 4);  // one pass per source frame
    CHECK(rig.backend.count("warp_blend") == 6);   // on RIFE's lane, taken up after SPAN
  }
  SECTION("a single lane: everything on the Upscale one") {
    Rig rig;
    UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
    s.one_lane = true;
    rig.start(std::move(s));
    rig.feed(1, 3);
    REQUIRE(rig.collect(7));
    rig.stage.reset();
    std::size_t work = 0;
    for (const std::string& line : rig.backend.laned()) {
      const std::size_t space = line.find(' ');
      if (lane_of(std::string_view(line).substr(space + 1)).empty()) continue;
      INFO(line);
      CHECK(line.substr(0, space) == "upscale");
      ++work;
    }
    CHECK(work > 0);
    CHECK(rig.backend.count("engine rife") == 4);
  }
}

TEST_CASE("gpu stage: the warp writes the intermediate frame into the slot when the backend allows it",
          "[app][stage]") {
  const bool spanned = GENERATE(true, false);
  INFO((spanned ? "warp after SPAN" : "without SPAN"));
  struct Run {
    std::vector<RingFrame> frames;
    std::vector<test::RingWritten> written;
    std::size_t blends = 0;
    std::size_t ring_blends = 0;
    std::size_t ring_writes = 0;  // through write_ring
    std::size_t allocs = 0;
  };
  const auto run = [&](bool direct) {
    Rig rig;
    rig.backend.offer_ring_targets(direct);
    UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
    s.rife = nullptr;
    s.rife_motion = &rig.motion;
    s.warp_after_span = spanned;
    if (!spanned) {
      s.engine = nullptr;
      s.slots = test::StageRig::slots(4, kWidth, kHeight);
    }
    rig.start(std::move(s));
    rig.feed(1, 4);
    REQUIRE(rig.collect(10));
    rig.stage.reset();
    Run out{.frames = rig.sink.frames(),
            .written = rig.backend.written(),
            .blends = rig.backend.count("warp_blend"),
            .ring_blends = rig.backend.count("warp_blend_ring"),
            .allocs = rig.backend.count("alloc")};
    for (const std::string& entry : rig.backend.log())
      out.ring_writes += entry.starts_with("write ") ? 1U : 0U;
    return out;
  };
  const Run plain = run(false);
  const Run direct = run(true);
  CHECK(shape_of(direct.frames) == shape_of(plain.frames));
  CHECK(plain.blends == 6);
  CHECK(plain.ring_writes == 10);
  CHECK(direct.blends == 0);
  CHECK(direct.ring_blends == 6);
  CHECK(direct.ring_writes == 4);            // the source frames alone
  CHECK(direct.allocs == plain.allocs - 1);  // one lane: one intermediate frame buffer fewer
  // Each slot written once, by the warp or by write_ring, under the semaphore protocol: the output waits for
  // the release of the previous frame of the same slot (release_of), 0 at the first round. Which slot comes
  // back when depends on the main thread: the value is deduced in each pass.
  REQUIRE(direct.written.size() == direct.frames.size());
  for (std::size_t i = 0; i < direct.frames.size(); ++i) {
    INFO("output " << i);
    CHECK(direct.written[i].slot == direct.frames[i].slot);
    CHECK(direct.written[i].signal_value == direct.frames[i].ready_value);
    std::uint64_t freed = 0;
    for (std::size_t j = 0; j < i; ++j) {
      if (direct.frames[j].slot == direct.frames[i].slot)
        freed = release_of(direct.frames[j]).semaphore_value;
    }
    CHECK(direct.written[i].wait_value == freed);
  }
}

TEST_CASE(
    "gpu stage: with several lanes, RIFE input and intermediate frame in two buffers taken in "
    "turn",
    "[app][stage]") {
  const int lanes = GENERATE(1, 3);
  Rig rig;
  rig.backend.offer_lanes(lanes);
  rig.start(rig.setup(true, Factor{.num = 3, .den = 1}));
  rig.feed(1, 4);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  const std::vector<std::uintptr_t> inputs = rig.backend.targets("rife_input");
  const std::vector<std::uintptr_t> crops = rig.backend.targets("rife_crop");
  REQUIRE(inputs.size() == 3);  // one per pair, at the first instant
  REQUIRE(crops.size() == 6);   // one per instant
  INFO(lanes << " lane(s)");
  for (std::size_t i = 1; i < inputs.size(); ++i) CHECK((inputs[i] != inputs[i - 1]) == (lanes > 1));
  for (std::size_t i = 1; i < crops.size(); ++i) CHECK((crops[i] != crops[i - 1]) == (lanes > 1));
  CHECK(std::set(inputs.begin(), inputs.end()).size() == (lanes > 1 ? 2U : 1U));
  CHECK(rig.backend.count("rife_time") == 3);  // the second instant of each pair
}

TEST_CASE("gpu stage: the RIFE mesh is written once per buffer, the following pairs without it",
          "[app][stage]") {
  const int lanes = GENERATE(1, 3);
  Rig rig;
  rig.backend.offer_lanes(lanes);
  rig.backend.offer_rife_pair(true);
  rig.start(rig.setup(true, Factor{.num = 3, .den = 1}));
  rig.feed(1, 5);
  REQUIRE(rig.collect(13));
  rig.stage.reset();
  INFO(lanes << " lane(s)");
  const std::vector<std::uintptr_t> full = rig.backend.targets("rife_input");
  const std::vector<std::uintptr_t> pairs = rig.backend.targets("rife_pair");
  const std::size_t copies = lanes > 1 ? 2 : 1;
  CHECK(full.size() == copies);  // once per input buffer
  CHECK(pairs.size() == 4 - copies);
  CHECK(std::set(full.begin(), full.end()).size() == copies);
  for (const std::uintptr_t target : pairs) CHECK(std::ranges::find(full, target) != full.end());
  CHECK(rig.backend.count("rife_time") == 4);  // the second instant of each pair
}

TEST_CASE("gpu stage: RIFE reads the frames of a pair where they are for a motion, not for an image",
          "[app][stage]") {
  const bool motion = GENERATE(true, false);
  Rig rig;
  rig.backend.offer_rife_pair(true);
  rig.backend.offer_rife_frames(true);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  if (motion) {
    s.rife = nullptr;
    s.rife_motion = &rig.motion;
  }
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  INFO((motion ? "motion" : "image"));
  CHECK(rig.backend.count("rife_frames") == (motion ? 3 : 0));  // one per pair
  CHECK(rig.backend.count("rife_input") == (motion ? 0 : 1));
  CHECK(rig.backend.count("rife_pair") == (motion ? 0 : 2));
  CHECK(rig.backend.count("rife_time") == (motion ? 0 : 3));  // the same motion serves the second instant
  if (motion)
    CHECK(rig.backend.rife_pairs() ==
          std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1, 2}, {2, 3}, {3, 4}});
}

TEST_CASE("gpu stage: strong RIFE motion, no middle pass after the first pair, forgotten at the cut",
          "[app][stage]") {
  Rig rig;
  rig.backend.motion_max(40.0F);  // beyond the one-pass threshold (3.75 px at 180 lines)
  rig.backend.score(SourceId{4}, SourceId{5}, 0.5, 1000);  // scene cut
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.start(std::move(s));
  rig.feed(1, 4);  // 1, then three interpolated pairs
  REQUIRE(rig.collect(1 + 3 * 3));
  rig.feed(5, 7);  // 5 alone (cut), then two interpolated pairs
  REQUIRE(rig.collect(1 + 3 * 3 + 1 + 2 * 3));
  rig.stage.reset();
  // (1,2): middle then 1/3 and 2/3, three passes; (2,3) and (3,4): two passes, without a middle. After the
  // cut, (5,6) starts again from the middle (three passes), then (6,7) in two.
  CHECK(rig.backend.count("engine rife_motion") == 3 + 2 + 2 + 3 + 2);
  // One measurement per pair: read back right after the middle, or at the next pair without it.
  CHECK(rig.backend.count("flow_max_start") == 5);
  CHECK(rig.backend.count("flow_max_take") == 4);
  CHECK(rig.backend.pending_flow_tickets() == 1);  // that of (6,7), without a pair after it
  CHECK(rig.backend.count("warp_blend") == 2 * 5);
}

TEST_CASE("gpu stage: measurements ahead when the next frame is already waiting, scores_now without them",
          "[app][stage]") {
  SECTION("backend with scores_start: the pair is measured behind the previous frame") {
    Rig rig;
    rig.start(rig.setup(true, Factor{.num = 2, .den = 1}, 2));
    // Two slots so that frames pile up behind the head: the next one waits.
    rig.feed(1, 4);
    REQUIRE(rig.collect(7));
    rig.stage.reset();
    CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4"});
    CHECK(rig.backend.count("scores_take") > 0);
    CHECK(rig.backend.count("ingest 2") == 1);  // ingested once, ahead or in its turn
  }
  SECTION("backend without scores_start: scores_now at each pair") {
    Rig rig;
    rig.backend.offer_ahead(false);
    rig.start(rig.setup(true));
    rig.feed(1, 4);
    REQUIRE(rig.collect(7));
    rig.stage.reset();
    CHECK(rig.backend.count("scores_take") == 0);
    CHECK(rig.backend.count("scores_now 1 2") == 1);
    CHECK(rig.backend.count("scores_now 2 3") == 1);
    CHECK(rig.backend.count("scores_now 3 4") == 1);
  }
}

TEST_CASE("gpu stage: factor changed live, the grid restarts from the next frame", "[app][stage]") {
  Rig rig;
  rig.start(rig.setup(true));
  rig.feed(1, 2);
  REQUIRE(rig.collect(3));
  rig.live->set_rife_factor(Factor{.num = 1, .den = 1});  // no more interpolation: the frame alone
  rig.feed(3, 4);
  REQUIRE(rig.collect(5));
  rig.live->set_rife_factor(Factor{.num = 3, .den = 1});  // ×3: origin, then two instants per pair
  rig.feed(5, 6);
  REQUIRE(rig.collect(9));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "1-2", "2", "3", "4", "5", "5-6", "5-6", "6"});
  CHECK(rig.backend.count("engine rife") == 3);
}

TEST_CASE("gpu stage: seek, the past epoch's frames are thrown away, the new one restarts alone",
          "[app][stage]") {
  Rig rig;
  rig.start(rig.setup(true));
  rig.feed(1, 2);
  REQUIRE(rig.collect(3, false));  // the three slots stay taken: source 3 will wait
  rig.feed(3, 3);
  REQUIRE(rig.collect(4, false));  // its intermediate frame takes the last slot, it waits for its own
  REQUIRE(rig.stage->post(Flush{.epoch = 1}));
  rig.feed(4, 5, 1);
  rig.release_all();
  REQUIRE(rig.collect(7));
  rig.stage.reset();

  const std::vector<RingFrame> frames = rig.sink.frames();
  CHECK(shape_of(frames) == std::vector<std::string>{"1", "1-2", "2", "2-3", "4", "4-5", "5"});
  CHECK(frames[3].epoch == 0);  // the intermediate frame already written: main discards it, it returns its
                                // slot
  CHECK(frames[4].epoch == 1);
  CHECK(rig.credits.load() == 5);  // the discarded source 3 also gives back its place
  CHECK(rig.backend.count("scores_now 3 4") + rig.backend.count("scores_start 3 4") == 0);  // another epoch
  CHECK(rig.reported().empty());
}

TEST_CASE("gpu stage: late on the master clock, the pair comes out without interpolation", "[app][stage]") {
  Rig rig;
  test::FakeClock clock;
  clock.value =
      ClockSnapshot{.media_us = 10'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  UpscaleSetup s = rig.setup(true);
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  // One by one: alone in the queue, a frame is never skipped, even when past.
  for (std::uint32_t id = 1; id <= 4; ++id) {
    rig.feed(id, id);
    REQUIRE(rig.collect(id));
  }
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2", "3", "4"});
  // For lack of time: real misses, not pairs left on purpose.
  CHECK(std::ranges::none_of(rig.sink.frames(), &RingFrame::uninterpolated));
  CHECK(rig.backend.count("engine rife") == 0);
  CHECK(rig.live->counts().late == 3);
  CHECK(rig.live->counts().pairs == 0);  // not measured: nothing to interpolate
}

TEST_CASE("gpu stage: a late pair reads the measurement launched ahead for it", "[app][stage]") {
  // A single slot paces the stage: 3 and 4 wait behind the pair (1, 2), so (3, 4) is measured during (2, 3).
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = 0, .host_us = host_now_us(), .rate = 1e-6, .epoch = 0, .valid = true};
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));
  rig.feed(2, 2);
  REQUIRE(logged(rig, "rife_input"));
  rig.feed(3, 4);
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (rig.backend.count("scores_start 3 4") == 0 && std::chrono::steady_clock::now() < deadline) {
    rig.release_all();
    std::this_thread::sleep_for(1ms);
  }
  // An output period later, 3.5 is past, 4 is not.
  clock.jump(4 * kPeriodUs - 15'000);
  REQUIRE(rig.collect(6));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4"});
  CHECK(rig.live->counts().late == 1);
  CHECK(rig.backend.count("scores_start 3 4") == 1);
  CHECK(rig.backend.count("scores_now 3 4") == 0);  // the host does not wait for a second one
  CHECK(rig.live->counts().pairs == 2);             // nothing to interpolate in the late one
}

TEST_CASE("gpu stage: GPU overwhelmed, the frames' measured delay skips the whole pair", "[app][stage]") {
  Rig rig;
  test::FakeClock clock;
  // At 41 ms, one output period further (13.3 ms at ×3) only passes the first instant of pair (1, 2); the
  // measured delay, 1 s at 2.7% speed, leads to 68 ms: both are. The threshold only grows with the test's
  // time: the result does not depend on it.
  clock.value =
      ClockSnapshot{.media_us = 41'000, .host_us = host_now_us(), .rate = 0.027, .epoch = 0, .valid = true};
  rig.live->latency().observe(FrameLatency::kMaxSampleUs);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  // One by one: alone in the queue, a frame is never skipped.
  rig.feed(1, 1);
  REQUIRE(rig.collect(1));
  rig.feed(2, 2);
  REQUIRE(rig.collect(2));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2"});
  CHECK(rig.backend.count("engine rife") == 0);
  CHECK(rig.live->counts().late == 1);
}

TEST_CASE("gpu stage: an already past frame, with a more recent one behind it, is skipped without computing",
          "[app][stage]") {
  Rig rig;
  test::FakeClock clock;
  clock.value =
      ClockSnapshot{.media_us = 10'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  UpscaleSetup s = rig.setup(false, Factor{.num = 1, .den = 1}, 1);
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));  // the only slot is held: 2 to 5 pile up behind
  rig.feed(2, 5);
  REQUIRE(rig.collect(2));
  (void)rig.collect(3, true, 300ms);
  rig.stage.reset();

  // Alone in the queue when it is decided, a frame is made; with a more recent one behind it, skipped.
  // Depending on how the four arrive, at most one is made before 5, the last in the queue: the one that was
  // waiting for the slot is decided, the others skipped.
  const std::vector<std::string> shape = shape_of(rig.sink.frames());
  const std::uint64_t skipped = rig.live->skipped();
  REQUIRE(shape.size() >= 2);
  CHECK(shape.front() == "1");
  CHECK(shape.back() == "5");
  CHECK(shape.size() <= 3);
  CHECK(skipped >= 2);
  CHECK(shape.size() + skipped == 5);
  CHECK(rig.backend.count("engine span") == shape.size());
  CHECK(rig.credits.load() == 5);
  CHECK(rig.reported().empty());
}

// A source skipped for lateness is not a seek: Fast mode keeps measuring its cost, and "Turn off
// interpolation if the card cannot keep up" keeps counting (motion_cut.h). The skipped source owes its pair.
TEST_CASE("gpu stage: a source skipped for lateness is not a restart (F10-01)", "[app][stage]") {
  Rig rig;
  test::FakeClock clock;
  clock.value =
      ClockSnapshot{.media_us = 10'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, 20'000, host_now_us());
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));  // the only slot is held: 2 to 5 pile up behind
  rig.feed(2, 5);
  (void)rig.collect(3, true, 300ms);
  rig.stage.reset();
  REQUIRE(rig.live->skipped() >= 1);
  CHECK(rig.live->motion_tally().restarts == 1);  // the start, nothing else
  CHECK(rig.live->motion_tally().owed >= rig.live->skipped());
}

TEST_CASE("gpu stage: clock stopped or without a clock, nothing is skipped", "[app][stage]") {
  Rig rig;
  test::FakeClock clock;
  clock.value =
      ClockSnapshot{.media_us = 10'000'000, .host_us = host_now_us(), .rate = 0.0, .epoch = 0, .valid = true};
  UpscaleSetup s = rig.setup(false, Factor{.num = 1, .den = 1}, 1);
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));
  rig.feed(2, 5);
  REQUIRE(rig.collect(5));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2", "3", "4", "5"});
  CHECK(rig.live->skipped() == 0);
}

TEST_CASE("gpu stage: a late instant is skipped, the pair's next ones are done", "[app][stage]") {
  Rig rig;
  test::FakeClock clock;
  // The clock stays at 41 ms (near-zero speed): ready one output period later (13.3 ms at ×3), instants
  // before 54.3 ms are late, i.e. the first of pair (1, 2) alone.
  clock.value =
      ClockSnapshot{.media_us = 41'000, .host_us = host_now_us(), .rate = 1e-6, .epoch = 0, .valid = true};
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.clock = &clock;
  rig.start(std::move(s), &clock);
  rig.feed(1, 3);
  REQUIRE(rig.collect(6));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "2-3", "3"});
  CHECK(pts_of(rig.sink.frames())[1] == 66'667);  // 53,333 skipped
  CHECK(rig.backend.count("engine rife") == 1 + 2);
  CHECK(rig.live->counts().late == 1);
  CHECK(rig.live->counts().interpolated == 2);
}

TEST_CASE("gpu stage: a refused frame stops the video, the following ones return their place",
          "[app][stage]") {
  Rig rig;
  rig.backend.refuse_ingest(SourceId{3});
  rig.start(rig.setup(false));
  rig.feed(1, 5);
  REQUIRE(rig.collect(2));
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (rig.credits.load() < 5 && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2"});
  CHECK(rig.credits.load() == 5);
  const std::vector<Refusal> reported = rig.reported();
  REQUIRE(reported.size() == 1);
  CHECK(reported[0].key == kFatalStageKey);
  CHECK(reported[0].detail.contains("frame 3 refused"));
}

}  // namespace kirari::app::play
