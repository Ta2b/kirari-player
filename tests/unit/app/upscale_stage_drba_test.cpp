// DistilDRBA in the gpu stage (upscale_stage.h) on the rig without a GPU (upscale_rig.h): the expected next
// frame, the held sides returned without a pass, and the motion variant (SPAN per source, warp after).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "media/shot_cutter.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace std::chrono_literals;
using namespace upscale_test;

TEST_CASE("gpu stage: DistilDRBA waits for the next frame, the last one is not shown", "[app][stage]") {
  Rig rig;
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(5));
  REQUIRE_FALSE(rig.collect(6, true, 200ms));
  CHECK(rig.stage->idle());  // the last frame waits for its next one: nothing else will come out
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3"});
  CHECK(rig.backend.count("engine drba") == 2);
  CHECK(rig.backend.count("rife_input") == 3);  // (2, 3), read by both passes, written once
  CHECK(rig.backend.count("ingest 4") == 1);    // ingested ahead, behind source 3
  CHECK(rig.credits.load() == 3);
}

TEST_CASE("gpu stage: DistilDRBA ×3 reuses the trio already ingested from the previous pair",
          "[app][stage]") {
  for (const bool fused : {false, true}) {
    for (const bool motion : {false, true}) {
      Rig rig;
      rig.backend.offer_rife_frames(fused);
      UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
      s.rife = nullptr;
      s.drba_fused = fused;
      s.distil_drba = motion ? &rig.drba_motion : &rig.drba;
      if (motion) {
        s.drba_motion = true;
        s.warp_after_span = true;
      }
      rig.start(std::move(s));
      rig.feed(1, 5);
      REQUIRE(rig.collect(10));
      rig.stage.reset();

      CHECK(shape_of(rig.sink.frames()) ==
            std::vector<std::string>{"1", "1-2", "1-2", "2", "2-3", "2-3", "3", "3-4", "3-4", "4"});
      // Each pair once: the next pass finds again what it shares with the previous one.
      CHECK(rig.backend.rife_pairs() ==
            std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}});
      // An image is made from the frames of the input.
      CHECK(rig.backend.count(fused && motion ? "rife_frames" : "rife_input") == 5);
      // The instant of pair01 at each pass but the first; at the first instants of (2,3) and (3,4), only the
      // whole model also reads pair12's.
      CHECK(rig.backend.count("rife_time") == (fused ? 5 : 7));
      // Trios (1,1,2), (1,2,3) twice, (2,3,4) twice, (3,4,5): the same again, or one frame further.
      const auto& engine = motion ? rig.drba_motion : rig.drba;
      CHECK(engine.times_only() == 2);
      CHECK(engine.follows() == 3);
    }
  }
}

TEST_CASE("gpu stage: DistilDRBA renders b without a pass when (b, after) is a held drawing",
          "[app][stage]") {
  Rig rig;
  rig.backend.score(SourceId{4}, SourceId{5}, 0.0, 0);  // held drawing
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  rig.start(std::move(s));
  rig.feed(1, 6);
  REQUIRE(rig.collect(8));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4", "5"});
  // 3-4 at ½ is centred on 4, whose next pair (4, 5) is held: frame 4 as is.
  CHECK(rig.backend.count("engine drba") == 2);
  CHECK(rig.drba.follows() == 1);  // (2,3,4) after (1,2,3)
}

TEST_CASE("gpu stage: DistilDRBA ×2, only the new frame announced as to encode, except across a cut",
          "[app][stage]") {
  Rig rig;
  rig.backend.score(SourceId{3}, SourceId{4}, 0.5, 1000);  // scene cut
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  rig.start(std::move(s));
  rig.feed(1, 5);
  REQUIRE(rig.collect(6));
  rig.feed(6, 7);
  REQUIRE(rig.collect(10));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4", "4-5", "5", "5-6", "6"});
  // (1,2,3), (2,3,3) without 4, then (4,5,6) and (5,6,7).
  CHECK(rig.backend.count("engine drba") == 4);
  CHECK(rig.drba.times_only() == 0);
  CHECK(rig.drba.follows() == 2);
}

// A refused read-back of (b, after) erased the ticket before failing, and the next produce found nothing left
// to read back: the error was lost.
TEST_CASE("gpu stage: DistilDRBA, a refused measurement of (b, after) goes up", "[app][stage]") {
  Rig rig;
  rig.backend.refuse_scores_take(true);
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  s.skip_held = true;  // in playback: drba_fate reads (b, after) again before produce
  rig.start(std::move(s));
  rig.feed(1, 6);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (rig.reported().empty() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  rig.stage.reset();
  REQUIRE_FALSE(rig.reported().empty());
  CHECK(rig.reported()[0].code == RefusalCode::VendorCallFailed);
}

TEST_CASE("gpu stage: DistilDRBA does not read the frame after a cut that only the shots know",
          "[app][stage]") {
  // The cut between 3 and 4 is known from the pre-analysis, and its score (0.10) passes the shots' floor
  // without reaching the raw threshold. (a, b) already saw it; (b, after) judged it on the raw score and read
  // 4.
  for (const bool known : {true, false}) {
    Rig rig;
    rig.backend.score(SourceId{3}, SourceId{4}, 0.10, 255);
    if (known) {
      media::Shot first;
      first.end_us = 140'000;
      first.cut_before = false;
      media::Shot second;
      second.start_us = 140'000;
      second.end_us = 400'000;
      const std::vector<media::Shot> shots{first, second};
      rig.live->cuts().set_shots(shots);
    }
    UpscaleSetup s = rig.setup(true);
    s.rife = nullptr;
    s.distil_drba = &rig.drba;
    rig.start(std::move(s));
    rig.feed(1, 5);
    REQUIRE(rig.collect(5));
    rig.stage.reset();

    const std::vector<std::string> shape = shape_of(rig.sink.frames());
    REQUIRE(shape.size() >= 5);
    CHECK(shape[3] == "2-3");
    // The frame between 2 and 3, centred on 3: (2, 3) then (3, after). After a known cut, 3 stands in for
    // after.
    const auto pairs = rig.backend.rife_pairs();
    const bool read_next = std::ranges::count(pairs, std::pair<std::uint32_t, std::uint32_t>{3, 4}) > 0;
    CHECK(read_next == !known);
  }
}

TEST_CASE("gpu stage: DistilDRBA does not ingest a next frame of another size", "[app][stage]") {
  // The source shrinks at frame 3. Frame 2 leaves without reading 3, and it is 3 that reports SourceResized,
  // the refusal that reopens the chain; before, ingesting 3 as the "next frame" failed on 2.
  Rig rig;
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  rig.start(std::move(s));
  rig.feed(1, 2);
  REQUIRE(rig.push(test::host_frame(3, kWidth / 2, kHeight / 2, 3 * kPeriodUs, 0)));
  // DistilDRBA waits for the next frame before processing 3.
  REQUIRE(rig.push(test::host_frame(4, kWidth / 2, kHeight / 2, 4 * kPeriodUs, 0)));
  std::vector<Refusal> reported;
  for (int tries = 0; tries < 500 && reported.empty(); ++tries) {
    rig.release_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    reported = rig.reported();
  }
  // What the chain reopens on: the size and the instant of the refused frame, without its pixels.
  REQUIRE(rig.stage->resized());
  const std::pair resized_size{rig.stage->resized()->width, rig.stage->resized()->height};
  const std::int64_t resized_pts = rig.stage->resized()->pts_us;
  CHECK(rig.stage->resized()->data == nullptr);
  rig.stage.reset();
  REQUIRE(reported.size() == 1);
  CHECK(reported.front().code == RefusalCode::SourceResized);
  CHECK(resized_size == std::pair{kWidth / 2, kHeight / 2});
  CHECK(resized_pts == 3 * kPeriodUs);
  CHECK(rig.backend.count("ingest 3") == 0);
  const std::vector<std::string> shape = shape_of(rig.sink.frames());
  REQUIRE_FALSE(shape.empty());
  CHECK(shape.back() == "2");
}

TEST_CASE("gpu stage: during playback, DistilDRBA writes b once when (b, after) is held, without the source",
          "[app][stage]") {
  Rig rig;
  rig.backend.score(SourceId{4}, SourceId{5}, 0.0, 0);  // held drawing
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  s.skip_held = true;
  rig.start(std::move(s));
  rig.feed(1, 6);
  REQUIRE(rig.collect(6));
  rig.stage.reset();

  const std::vector<RingFrame> frames = rig.sink.frames();
  CHECK(shape_of(frames) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4"});
  CHECK(frames[5].pts_us == 140'000);
  CHECK(frames[3].t_num != 0);
  CHECK(frames[5].t_num == 0);  // source 4 itself, not an instant toward it
  CHECK(rig.backend.count("engine drba") == 2);
}

TEST_CASE("gpu stage: DistilDRBA motion, one SPAN per source and the warp after", "[app][stage]") {
  Rig rig;
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba_motion;
  s.drba_motion = true;
  s.warp_after_span = true;
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(5));
  rig.stage.reset();

  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2", "2-3", "3"});
  CHECK(rig.backend.count("engine drba_motion") == 2);
  // SPAN on the three shown sources only: the created frames are warped from them.
  CHECK(rig.backend.count("engine span") == 3);
  CHECK(rig.backend.count("warp_blend") + rig.backend.count("warp_blend_ring") == 2);
}

TEST_CASE("gpu stage: DistilDRBA debands before SPAN like RIFE, the display does not deband again (A09-07)",
          "[app][stage]") {
  for (const bool wanted : {false, true}) {
    Rig rig;
    rig.backend.offer_deband_on_ingest(true);
    UpscaleSetup s = rig.setup(true);
    s.rife = nullptr;
    s.distil_drba = &rig.drba_motion;
    s.drba_motion = true;
    s.warp_after_span = true;
    rig.live->set_deband_source(wanted);
    rig.start(std::move(s));
    rig.feed(1, 4);
    REQUIRE(rig.collect(5));
    rig.stage.reset();
    const std::vector<RingFrame> frames = rig.sink.frames();
    REQUIRE(frames.size() == 5);
    // The sources, ingested ahead or not, and the frames created between them.
    for (const RingFrame& frame : frames) CHECK(frame.debanded == wanted);
  }
}

TEST_CASE("gpu stage: named startup refusals", "[app][stage]") {
  Rig rig;
  const auto refused = [&](UpscaleSetup s) {
    auto started = UpscaleStage::start(rig.init(), std::move(s));
    REQUIRE_FALSE(started);
    return started.error().code;
  };
  UpscaleSetup work = rig.setup(false);
  work.work_width = kWidth * 2;
  work.work_height = kHeight;
  CHECK(refused(std::move(work)) == RefusalCode::ShapeInvalid);
  UpscaleSetup slots = rig.setup(false);
  slots.slots = test::StageRig::slots(2, kWidth, kHeight);  // the working size, not SPAN's
  CHECK(refused(std::move(slots)) == RefusalCode::ShapeInvalid);
  UpscaleSetup two = rig.setup(true);
  two.distil_drba = &rig.drba;
  CHECK(refused(std::move(two)) == RefusalCode::FieldOutOfRange);
  UpscaleSetup planes = rig.setup(true);
  planes.rife_planes = 5;
  CHECK(refused(std::move(planes)) == RefusalCode::InputMismatch);
  UpscaleSetup fixed = rig.setup(true);
  fixed.live = nullptr;
  fixed.rife_factor = Factor{.num = 1, .den = 1};  // without live settings, the factor must interpolate
  CHECK(refused(std::move(fixed)) == RefusalCode::FieldOutOfRange);
  UpscaleSetup none = rig.setup(false);
  none.backend = nullptr;
  CHECK(refused(std::move(none)) == RefusalCode::FieldMissing);
}

// A source that changes size (a 1440×1080 commercial in a 1920×1080 recording) is not ingested as
// DistilDRBA's next frame: the pair ends, then the frame reopens the chain (SourceResized).
TEST_CASE("gpu stage: DistilDRBA does not ingest a next frame of another size, the chain reopens",
          "[app][stage]") {
  Rig rig;
  UpscaleSetup s = rig.setup(true);
  s.rife = nullptr;
  s.distil_drba = &rig.drba;
  rig.start(std::move(s));
  rig.feed(1, 2);
  for (std::uint32_t id = 3; id <= 4; ++id)  // the rest of the stream at the new size
    REQUIRE(
        rig.push(test::host_frame(id, kWidth * 3 / 4, kHeight, static_cast<std::int64_t>(id) * kPeriodUs)));
  REQUIRE(rig.collect(3));  // 1, 1-2, 2: the pair (2, 3) is not computed
  for (int i = 0; i < 200 && rig.reported().empty(); ++i) std::this_thread::sleep_for(10ms);
  const std::vector<Refusal> refused = rig.reported();
  REQUIRE(refused.size() == 1);
  CHECK(refused[0].code == RefusalCode::SourceResized);
  rig.stage.reset();
  CHECK(rig.backend.count("ingest 3") == 0);
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "1-2", "2"});
}

}  // namespace kirari::app::play
