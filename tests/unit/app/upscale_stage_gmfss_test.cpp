// GMFSS Fortuna Union alone in the gpu stage (upscale_gmfss.cpp), on the fake backend.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "doubles.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;

namespace {

const std::vector<std::string> kPairOutputs{"feature0_1", "motion0_1",  "source0_2", "motion0_2", "source0_3",
                                            "motion0_3",  "feature1_1", "motion1_1", "source1_2", "motion1_2",
                                            "source1_3",  "motion1_3",  "half0",     "half1"};

// The fusion reads the splats of the backend, or does them itself from the outputs of the pair.
struct GmfssEngines {
  test::FakeEngine pair{"gmfss_pair", {"frames"}, kPairOutputs};
  test::FakeEngine fusion;
  explicit GmfssEngines(bool splats_itself = false)
      : fusion("gmfss_fusion",
               splats_itself ? kPairOutputs
                             : std::vector<std::string>{"half0", "half1", "time", "warped0_1", "warped0_2",
                                                        "warped0_3", "warped1_1", "warped1_2", "warped1_3"},
               {"out"}) {
    if (splats_itself) fusion.offer_instants();
  }
  GmfssSetup setup(GmfssUse use) { return {.use = use, .pair = &pair, .fusion = &fusion}; }
};

// A clock stopped at the pts the test chooses, read as if it had just been taken.
struct HeldClock final : MasterClock {
  mutable std::mutex mutex;
  std::int64_t media_us = 0;
  ClockSnapshot snapshot() const override {
    const std::scoped_lock lock(mutex);
    return ClockSnapshot{
        .media_us = media_us, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  }
  void hold(std::int64_t us) {
    const std::scoped_lock lock(mutex);
    media_us = us;
  }
};

}  // namespace

TEST_CASE("gpu stage: GMFSS alone, the fusion at each instant, the pair once", "[app][stage][gmfss]") {
  const bool splats_itself = GENERATE(false, true);
  CAPTURE(splats_itself);
  Rig rig;
  GmfssEngines gmfss(splats_itself);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(10));
  rig.stage.reset();
  CHECK(rig.reported().empty());
  CHECK(rig.backend.count("engine gmfss_pair") == 3);
  CHECK(rig.backend.count("engine gmfss_fusion") == 6);
  // Each pair only once, on its two frames, whether it is done ahead (the next frame already behind this one)
  // or on arrival.
  const std::vector<std::pair<std::uint32_t, std::uint32_t>> fed = rig.backend.gmfss_pairs();
  REQUIRE(fed.size() == 3);
  for (std::size_t i = 0; i < fed.size(); ++i)
    CHECK(fed[i] == std::pair{static_cast<std::uint32_t>(i + 1), static_cast<std::uint32_t>(i + 2)});
  const std::vector<std::string> laned = rig.backend.laned();
  CHECK(std::ranges::count(laned, std::string("pair gmfss_frames")) == 3);
  CHECK(rig.backend.count("engine rife") == 0);
  const std::vector<float> instants = splats_itself ? gmfss.fusion.instants() : rig.backend.splat_ts();
  REQUIRE(instants.size() == 6);
  for (std::size_t i = 0; i < instants.size(); ++i)
    CHECK(instants[i] == (i % 2 == 0 ? 1.0F / 3.0F : 2.0F / 3.0F));
  CHECK(rig.backend.count("soft_splat_fill") == (splats_itself ? 0 : 6));
}

TEST_CASE("gpu stage: GMFSS alone does not anticipate behind the clock and resumes on demand",
          "[app][stage][gmfss]") {
  const bool relock = GENERATE(false, true);
  // At the second value, the right source (160 ms) stays in the future, but the middle (140 ms) would be late
  // given the output period (20 ms). The clock must not anticipate this pair.
  const std::int64_t expired_media = GENERATE(5 * kPeriodUs, 3 * kPeriodUs + kPeriodUs / 8);
  CAPTURE(relock, expired_media);
  Rig rig;
  GmfssEngines gmfss;
  struct ClockOnFusion final : MasterClock {
    ClockOnFusion(const test::FakeBackend& gpu, bool relocks, std::int64_t expired_at)
        : backend(gpu), relock(relocks), expired_media(expired_at) {}
    const test::FakeBackend& backend;
    bool relock;
    std::int64_t expired_media;
    mutable bool advanced = false;
    mutable std::optional<std::size_t> pairs_at_relock;
    ClockSnapshot snapshot() const override {
      const bool expired =
          backend.count("engine gmfss_fusion") >= 2 && (!relock || !std::exchange(advanced, true));
      if (relock && advanced && !expired && !pairs_at_relock)
        pairs_at_relock = backend.count("engine gmfss_pair");
      return {.media_us = expired ? expired_media : 0,
              .host_us = host_now_us(),
              .rate = 1.0,
              .epoch = 0,
              .valid = true};
    }
  } clock{rig.backend, relock, expired_media};
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.clock = &clock;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));  // The held slot guarantees that 4 already waits behind 3.
  rig.feed(2, 2);
  REQUIRE(logged(rig, "engine gmfss_fusion"));
  rig.feed(3, 4);
  rig.release_all();
  REQUIRE(rig.collect(relock ? 7 : 6));
  rig.stage.reset();

  const std::vector<std::string> expected =
      relock ? std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "3-4", "4"}
             : std::vector<std::string>{"1", "1-2", "2", "2-3", "3", "4"};
  CHECK(shape_of(rig.sink.frames()) == expected);
  CHECK(rig.backend.count("engine gmfss_pair") == (relock ? 3 : 2));
  CHECK(rig.backend.count("engine gmfss_fusion") == (relock ? 3 : 2));
  if (relock) {
    // At realignment, the third pair has not been computed: it is taken up again on demand.
    REQUIRE(clock.pairs_at_relock);
    CHECK(*clock.pairs_at_relock == 2);
  }
  CHECK(rig.backend.count("engine rife") == 0);
  CHECK(rig.reported().empty());
}

TEST_CASE("gpu stage: GMFSS alone in Instant waits for the verdict before starting the fusion",
          "[app][stage][gmfss][free]") {
  using namespace std::chrono_literals;
  const bool expires = GENERATE(false, true);
  Rig rig;
  HeldClock clock;
  GmfssEngines gmfss;
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.clock = &clock;
  s.late_fate = true;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.live->set_free(true, kPeriodUs / 2, host_now_us());
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));
  rig.feed(2, 2);
  REQUIRE(logged(rig, "scores_now 1 2"));
  if (expires) clock.hold(10 * kPeriodUs);
  rig.release_all();
  if (!expires) REQUIRE(rig.collect(3));
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (!rig.stage->idle() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
  REQUIRE(rig.stage->idle());
  rig.stage.reset();

  const std::vector<std::string> expected =
      expires ? std::vector<std::string>{"1", "2"} : std::vector<std::string>{"1", "1-2", "2"};
  CHECK(shape_of(rig.sink.frames()) == expected);
  CHECK(rig.backend.count("engine gmfss_pair") == (expires ? 0 : 1));
  CHECK(rig.backend.count("engine gmfss_fusion") == (expires ? 0 : 1));
  CHECK(rig.reported().empty());
}

TEST_CASE("gpu stage: GMFSS in Instant resumes on demand after a grid without intermediates",
          "[app][stage][gmfss][free]") {
  Rig rig;
  HeldClock clock;
  GmfssEngines gmfss;
  auto s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.rife = nullptr;
  s.clock = &clock;
  s.late_fate = true;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.live->set_free(true, kPeriodUs / 2, host_now_us());
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1));
  clock.hold(3 * kPeriodUs / 2);
  rig.feed(2, 2);
  REQUIRE(rig.collect(2));  // The source can be written, but the grid has no interpolated instant.
  CHECK(rig.backend.count("engine gmfss_pair") == 0);
  CHECK(rig.backend.count("engine gmfss_fusion") == 0);
  clock.hold(0);
  rig.feed(3, 3);
  REQUIRE(rig.collect(4));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "2", "2-3", "3"});
  CHECK(rig.backend.gmfss_pairs() == std::vector<std::pair<std::uint32_t, std::uint32_t>>{{2, 3}});
  CHECK(rig.backend.count("engine gmfss_fusion") == 1);
  CHECK(rig.backend.count("engine rife") == 0);
  CHECK(rig.reported().empty());
}

TEST_CASE("gpu stage: GMFSS reuses B's three banks without copying their features", "[app][stage][gmfss]") {
  const bool seek = GENERATE(false, true);
  const bool splats_itself = GENERATE(false, true);
  CAPTURE(seek, splats_itself);
  Rig rig;
  GmfssEngines gmfss(splats_itself);
  gmfss.pair.offer_gmfss_reuse();
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1});
  s.rife = nullptr;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  rig.start(std::move(s));
  rig.feed(1, 5);
  REQUIRE(rig.collect(9));
  if (seek) {
    REQUIRE(rig.stage->post(Flush{.epoch = 1}));
    rig.feed(1, 3, 1);
    REQUIRE(rig.collect(14));
  }
  rig.stage.reset();
  CHECK(rig.reported().empty());

  for (int level = 1; level <= 3; ++level) {
    const char* prefix = level == 1 ? "feature" : "source";
    const auto a = rig.backend.targets(std::format("GMFSS pair {}0_{}", prefix, level));
    const auto b = rig.backend.targets(std::format("GMFSS pair {}1_{}", prefix, level));
    REQUIRE(a.size() == (seek ? 6 : 4));
    REQUIRE(a.size() == b.size());
    const auto read = [&](int side) {
      return rig.backend.targets(splats_itself ? std::format("GMFSS fusion {}{}_{}", prefix, side, level)
                                               : std::format("splat GMFSS source {}", 4 * side + level));
    };
    CHECK(read(0) == a);
    CHECK(read(1) == b);
    for (std::size_t pair = 1; pair < a.size(); ++pair) {
      if (seek && pair == 4) {
        CHECK(a[pair] != b[pair - 1]);  // another epoch, same frame id
        CHECK(a[pair] != a[pair - 1]);
      } else {
        CHECK(a[pair] == b[pair - 1]);
      }
      CHECK(b[pair] != a[pair - 1]);
      CHECK(b[pair] != b[pair - 1]);
    }
  }
}

// --- Held drawings ---

namespace {

UpscaleSetup alone(Rig& rig, GmfssEngines& gmfss, Factor factor = {.num = 2, .den = 1}) {
  UpscaleSetup s = rig.setup(true, factor);
  s.rife = nullptr;
  s.gmfss = gmfss.setup(GmfssUse::Only);
  return s;
}

}  // namespace

TEST_CASE("gpu stage: GMFSS keeps the poses from the previous pair, still in the other set",
          "[app][stage][gmfss]") {
  const bool splats_itself = GENERATE(false, true);
  const bool keep = GENERATE(false, true);
  CAPTURE(splats_itself, keep);
  Rig rig;
  GmfssEngines gmfss(splats_itself);
  rig.live->set_keep_poses(keep);
  rig.start(alone(rig, gmfss, {.num = 3, .den = 1}));
  rig.feed(1, 5);
  REQUIRE(rig.collect(13));
  rig.stage.reset();
  CHECK(rig.reported().empty());
  CHECK(rig.backend.count("engine gmfss_pair") == 4);
  CHECK(rig.backend.count("engine gmfss_fusion") == 8);
  // Nothing before the first pair: it plays as the plain warp.
  CHECK(rig.backend.count("gmfss_pose_ratios") == (keep ? 3 : 0));
  CHECK(rig.backend.count("gmfss_pose_ratios held") == 0);
  CHECK(rig.backend.posed_ts().size() == (keep ? 6 : 0));
  if (!keep) return;
  const auto pairs = rig.backend.targets("GMFSS pair motion1_1");
  const auto before = rig.backend.targets("GMFSS ratios before");
  const auto now = rig.backend.targets("GMFSS ratios from b");
  REQUIRE(pairs.size() == 4);
  REQUIRE(before.size() == 3);
  for (std::size_t k = 0; k < before.size(); ++k) {
    CHECK(before[k] == pairs[k]);
    CHECK(now[k] == pairs[k + 1]);
  }
  // The ratios are taken before the next pair writes over what they read.
  const std::vector<std::string> log = rig.backend.log();
  std::size_t written = 0;
  std::size_t rated = 0;
  for (const std::string& entry : log) {
    if (entry == "engine gmfss_pair") ++written;
    if (entry == "gmfss_pose_ratios") {
      ++rated;
      CHECK(written <= rated + 1);
    }
  }
  if (!splats_itself) return;
  // The fusion reads the scaled motions, never those of the pair.
  const auto read = rig.backend.targets("GMFSS fusion motion1_1");
  const auto posed = rig.backend.targets("GMFSS posed side 1");
  REQUIRE(read.size() == 8);
  CHECK(read[0] == pairs[0]);
  CHECK(read[1] == pairs[0]);
  for (std::size_t k = 2; k < read.size(); ++k) CHECK(read[k] == posed.front());
}

TEST_CASE("gpu stage: GMFSS with poses, after a held drawing, b appears in the middle without a pass",
          "[app][stage][gmfss]") {
  const bool skip_held = GENERATE(true, false);
  CAPTURE(skip_held);
  Rig rig;
  GmfssEngines gmfss;
  rig.backend.score(SourceId{1}, SourceId{2}, 0.0, 0);  // 2 holds 1's drawing
  rig.live->set_keep_poses(true);
  UpscaleSetup s = alone(rig, gmfss);
  s.skip_held = skip_held;
  rig.start(std::move(s));
  rig.feed(1, 4);
  REQUIRE(rig.collect(skip_held ? 4 : 6));
  rig.stage.reset();
  CHECK(rig.reported().empty());
  CHECK(rig.backend.count("engine gmfss_fusion") == (skip_held ? 1 : 2));
  // Written again instead of skipped: no displacement before, the pose holds a then changes to b.
  CHECK(rig.backend.count("gmfss_pose_ratios held") == (skip_held ? 0 : 1));
  // Skipped, the pair (2, 3) leaves no motion: the next one plays as the plain warp.
  CHECK(rig.backend.count("gmfss_pose_ratios") == (skip_held ? 0 : 1));
}

TEST_CASE("gpu stage: GMFSS forgets the poses across a cut", "[app][stage][gmfss]") {
  Rig rig;
  GmfssEngines gmfss;
  rig.backend.score(SourceId{2}, SourceId{3}, 0.9, 1000);
  rig.live->set_keep_poses(true);
  rig.start(alone(rig, gmfss));
  rig.feed(1, 5);
  REQUIRE(rig.collect(8));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) ==
        std::vector<std::string>{"1", "1-2", "2", "3", "3-4", "4", "4-5", "5"});
  // (3, 4) follows the cut, even if the pair across it was computed ahead; (4, 5) follows (3, 4).
  CHECK(rig.backend.count("gmfss_pose_ratios") == 1);
  CHECK(rig.backend.count("gmfss_pose_ratios held") == 0);
}

TEST_CASE("gpu stage: Smooth under GMFSS, one pair from the drawing to the next one serves the hold",
          "[app][stage][gmfss][smooth]") {
  const std::uint32_t n = GENERATE(2U, 3U, 6U);  // sources that show drawing 1
  const bool splats_itself = GENERATE(false, true);
  CAPTURE(n, splats_itself);
  Rig rig;
  GmfssEngines gmfss(splats_itself);
  for (std::uint32_t k = 1; k < n; ++k) rig.backend.score(SourceId{k}, SourceId{k + 1}, 0.0, 0);
  for (std::uint32_t k = 3; k <= n; ++k) rig.backend.score(SourceId{2}, SourceId{k}, 0.0, 0);
  UpscaleSetup s = alone(rig, gmfss);
  s.smooth_drawings = true;
  rig.start(std::move(s));
  const std::uint32_t b = n + 1;
  rig.feed(1, b + 1);
  REQUIRE(rig.stage->post(StreamEnd{.epoch = 0}));
  REQUIRE(rig.collect(2 * n + 3));
  rig.stage.reset();
  CHECK(rig.reported().empty());
  const std::vector<RingFrame> frames = rig.sink.frames();
  std::vector<std::string> shape{"1"};
  for (std::uint32_t k = 1; k < n; ++k) {
    const std::string middle = std::format("{}-{}", k, b);
    shape.insert(shape.end(), {middle, middle});  // no copy comes out as is
  }
  shape.insert(shape.end(), {std::format("{}-{}", n, b), std::to_string(b), std::format("{}-{}", b, b + 1),
                             std::to_string(b + 1)});
  CHECK(shape_of(frames) == shape);
  const auto pairs = rig.backend.gmfss_pairs();
  CHECK(std::ranges::count(pairs, std::pair{1U, b}) == 1);
  CHECK(pairs.back() == std::pair{b, b + 1});
  CHECK(std::ranges::none_of(pairs, [&](const auto& p) { return p.first > 1 && p.first < b; }));
  // Even steps from the drawing to the next one: k / 2n, then the pair that follows.
  const std::vector<float> instants = splats_itself ? gmfss.fusion.instants() : rig.backend.splat_ts();
  REQUIRE(instants.size() == 2 * n);
  for (std::size_t k = 0; k + 1 < instants.size(); ++k)
    CHECK(std::abs(static_cast<double>(instants[k]) - static_cast<double>(k + 1) / (2.0 * n)) < 1e-6);
  CHECK(instants.back() == 0.5F);
  CHECK(rig.backend.posed_ts().empty());
}

TEST_CASE("gpu stage: GMFSS refused without its graphs, or alone next to RIFE", "[app][stage][gmfss]") {
  Rig rig;
  GmfssEngines gmfss;
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1});
  s.gmfss = gmfss.setup(GmfssUse::Only);  // RIFE frame stays
  auto both = UpscaleStage::start(rig.init(nullptr), std::move(s));
  REQUIRE_FALSE(both);
  CHECK(both.error().code == RefusalCode::FieldOutOfRange);
  UpscaleSetup missing = rig.setup(true, Factor{.num = 2, .den = 1});
  missing.rife = nullptr;
  missing.gmfss = {.use = GmfssUse::Only};
  auto none = UpscaleStage::start(rig.init(nullptr), std::move(missing));
  REQUIRE_FALSE(none);
  CHECK(none.error().code == RefusalCode::FieldMissing);
}

}  // namespace kirari::app::play
