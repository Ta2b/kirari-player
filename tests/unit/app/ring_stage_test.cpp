// The ring's thread (ring_stage.h) without a GPU: a subclass that notes what outputs() sees and can hold back
// an output. What is tested: everything waiting in the box is taken before producing (the next frame is seen
// by next()), and a frame that asks for more outputs than a pair holds stops the stage and says so.
#include "chain/run/ring_stage.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <format>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/player/links.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

// main's box: keeps the RingFrames received.
class KeptRing final : public RingSink {
 public:
  bool try_push(const RingFrame& frame) override {
    const std::scoped_lock lock(mutex_);
    frames_.push_back(frame);
    return true;
  }
  std::size_t size() const {
    const std::scoped_lock lock(mutex_);
    return frames_.size();
  }
  std::vector<RingFrame> all() const {
    const std::scoped_lock lock(mutex_);
    return frames_;
  }

 private:
  mutable std::mutex mutex_;
  std::vector<RingFrame> frames_;
};

// One output per frame (or `outputs` outputs); the first output of frame `held` waits for release().
// outputs() notes, per frame, whether the next one was already there.
class ProbeStage final : public RingStage {
 public:
  ProbeStage(VideoStageInit init, std::uint32_t slots, std::uint32_t held, std::uint32_t outputs,
             std::size_t extra_frames = 0)
      : RingStage(std::move(init), slots, 0, extra_frames), held_(held), outputs_(outputs) {
    REQUIRE(start("ring-probe"));
  }
  ~ProbeStage() override {
    release();
    stop();
  }
  ProbeStage(const ProbeStage&) = delete;
  ProbeStage& operator=(const ProbeStage&) = delete;

  void release() {
    {
      const std::scoped_lock lock(mutex_);
      held_ = 0;
    }
    released_.notify_all();
  }
  bool holding() const { return holding_.load(); }
  void wait_for_next(bool on) { waits_.store(on ? 1 : 0); }
  void wait_for_ahead(std::size_t frames) { waits_.store(frames); }
  void same_output(int output) { same_.store(output); }
  void late_output(int output) { late_.store(output); }
  void pass_frame(std::uint32_t id) { passed_.store(id); }
  int skipped() const { return skipped_.load(); }
  void lose_device(bool on) { lost_.store(on); }
  int health_checks() const { return health_checks_.load(); }
  // For each frame passed through outputs(), in order: true if next() followed it.
  std::vector<bool> saw_next() const {
    const std::scoped_lock lock(mutex_);
    return saw_next_;
  }
  // For each frame passed through outputs(): how many following frames of its epoch next(k) gave.
  std::vector<std::size_t> saw_ahead() const {
    const std::scoped_lock lock(mutex_);
    return saw_ahead_;
  }

 private:
  std::size_t frames_ahead() const override { return waits_.load(); }
  Fate fate(const DecodedFrame& /*frame*/, std::uint32_t output) override {
    if (late_.load() == static_cast<int>(output)) return Fate::Late;
    return same_.load() == static_cast<int>(output) ? Fate::Same : Fate::Write;
  }
  void skip(const DecodedFrame& /*frame*/, std::uint32_t /*output*/) override { ++skipped_; }
  bool passed(const DecodedFrame& frame, const DecodedFrame& /*next*/) override {
    return frame.id.value == passed_.load();
  }
  std::expected<void, Refusal> health() override {
    ++health_checks_;
    if (lost_.load()) return std::unexpected(Refusal{RefusalCode::DeviceLost, "context lost (probe)"});
    return {};
  }
  std::expected<std::uint32_t, Refusal> outputs(const DecodedFrame& /*frame*/) override {
    const std::scoped_lock lock(mutex_);
    saw_next_.push_back(next() != nullptr);
    std::size_t ahead = 0;
    while (next(ahead + 1) != nullptr) ++ahead;
    saw_ahead_.push_back(ahead);
    return outputs_;
  }
  std::expected<Output, Refusal> produce(const DecodedFrame& frame, std::uint32_t /*output*/,
                                         std::uint32_t /*slot*/, std::uint64_t /*wait_value*/,
                                         std::uint64_t /*signal_value*/) override {
    std::unique_lock lock(mutex_);
    if (frame.id.value == held_) {
      holding_.store(true);
      released_.wait(lock, [this] { return held_ == 0; });
      holding_.store(false);
    }
    return Output{.pts_us = frame.pts_us, .left = frame.id, .right = frame.id};
  }

  mutable std::mutex mutex_;
  std::condition_variable released_;
  std::uint32_t held_;
  std::uint32_t outputs_;
  std::atomic<bool> holding_{false};
  std::atomic<int> same_{-1};
  std::atomic<int> late_{-1};
  std::atomic<int> skipped_{0};
  std::atomic<std::uint32_t> passed_{0};
  std::atomic<std::size_t> waits_{0};
  std::atomic<bool> lost_{false};
  std::atomic<int> health_checks_{0};
  std::vector<bool> saw_next_;
  std::vector<std::size_t> saw_ahead_;
};

struct Bench {
  KeptRing ring;
  std::atomic<int> credits{0};
  std::mutex refusals_mutex;
  std::vector<Refusal> refusals;

  VideoStageInit init() {
    return VideoStageInit{.ring = &ring,
                          .credit = [this] { ++credits; },
                          .report = ThreadReport([this](const Refusal& refusal) {
                            const std::scoped_lock lock(refusals_mutex);
                            refusals.push_back(refusal);
                          })};
  }
  std::vector<Refusal> reported() {
    const std::scoped_lock lock(refusals_mutex);
    return refusals;
  }
};

DecodedFrame frame(std::uint32_t id, std::uint32_t epoch = 0) {
  return DecodedFrame{.id = SourceId{id},
                      .width = 64,
                      .height = 48,
                      .pts_us = static_cast<std::int64_t>(id) * 40'000,
                      .epoch = epoch};
}

template <class Done>
bool wait_for(Done done) {
  for (int i = 0; i < 5000; ++i) {
    if (done()) return true;
    std::this_thread::sleep_for(1ms);
  }
  return done();
}

}  // namespace

TEST_CASE("Ring: what waits in the mailbox is taken before producing, the next one is seen (P7)",
          "[app][ring]") {
  Bench bench;
  ProbeStage stage(bench.init(), 8, /*held=*/1, /*outputs=*/1);
  REQUIRE(stage.frames().try_push(frame(1)));
  REQUIRE(wait_for([&] { return stage.holding(); }));
  // The stage is in frame 1's output: 2 and 3 wait together in the box.
  REQUIRE(stage.frames().try_push(frame(2)));
  REQUIRE(stage.frames().try_push(frame(3)));
  stage.release();
  REQUIRE(wait_for([&] { return bench.ring.size() == 3; }));
  // 1 was alone; 2 sees 3, taken from the box with it; 3 is the last.
  CHECK(stage.saw_next() == std::vector<bool>{false, true, false});
  CHECK(bench.credits.load() == 3);
  CHECK(bench.reported().empty());
}

TEST_CASE("Ring: a frame carries its instant in the file and that of the one behind it", "[app][ring]") {
  Bench bench;
  ProbeStage stage(bench.init(), 8, /*held=*/0, /*outputs=*/1);
  stage.wait_for_next(true);
  const auto telecined = [](std::uint32_t id) {
    DecodedFrame f = frame(id);
    f.file_us = f.pts_us + (id % 2 == 0 ? 12'000 : -9'000);
    return f;
  };
  for (std::uint32_t id = 1; id <= 3; ++id) REQUIRE(stage.frames().try_push(telecined(id)));
  REQUIRE(stage.post(StreamEnd{.epoch = 0}));
  REQUIRE(wait_for([&] { return bench.ring.size() == 3; }));
  const std::vector<RingFrame> frames = bench.ring.all();
  for (std::uint32_t id = 1; id <= 3; ++id) {
    CAPTURE(id);
    CHECK(shot_us(frames[id - 1]) == telecined(id).file_us);
    CHECK(frames[id - 1].next_file_us == (id < 3 ? telecined(id + 1).file_us : kNoPts));
  }
}

TEST_CASE("Ring: a stage waiting for the next one produces the last frame at the end of the stream",
          "[app][ring]") {
  Bench bench;
  ProbeStage stage(bench.init(), 8, /*held=*/0, /*outputs=*/1);
  stage.wait_for_next(true);
  REQUIRE(stage.frames().try_push(frame(1)));
  REQUIRE(stage.frames().try_push(frame(2)));
  // 1 sees 2; 2 waits for a next one that does not come.
  REQUIRE(wait_for([&] { return bench.ring.size() == 1; }));
  REQUIRE(stage.post(StreamEnd{.epoch = 0}));
  REQUIRE(wait_for([&] { return bench.ring.size() == 2; }));
  CHECK(stage.saw_next() == std::vector<bool>{true, false});
  CHECK(bench.reported().empty());
}

// Smooth looks for the end of a held drawing up to five frames behind the head: the stage holds that many
// more in flight (extra_frames), and the head waits for them to be there, or for the end of the stream.
TEST_CASE("Ring: a stage that reads four frames ahead waits for them, then drains the stream at its end",
          "[app][ring]") {
  Bench bench;
  ProbeStage stage(bench.init(), 8, /*held=*/0, /*outputs=*/1, /*extra_frames=*/3);
  stage.wait_for_ahead(4);
  for (std::uint32_t id = 1; id <= 4; ++id) REQUIRE(stage.frames().try_push(frame(id)));
  // Four frames in flight, none produced: frame 1 waits for a fourth behind it.
  std::this_thread::sleep_for(20ms);
  CHECK(bench.ring.size() == 0);
  CHECK(stage.idle());
  // Seven frames in flight at most (kMaxFrames + 3).
  for (std::uint32_t id = 5; id <= 7; ++id) REQUIRE(stage.frames().try_push(frame(id)));
  REQUIRE(wait_for([&] { return bench.ring.size() == 3; }));
  // 1, 2 and 3 each see at least the four they wait for (5, 6 and 7 arrive one by one: frame 1 can leave as
  // soon as 5 arrives, especially under TSan); 4 waits.
  const std::vector<std::size_t> before_end = stage.saw_ahead();
  REQUIRE(before_end.size() == 3);
  for (const std::size_t ahead : before_end) CHECK(ahead >= 4);
  CHECK(before_end.back() == 4);
  REQUIRE(stage.post(StreamEnd{.epoch = 0}));
  REQUIRE(wait_for([&] { return bench.ring.size() == 7; }));
  // At the end of the stream, the queue empties without waiting: 3, 2, 1 then 0 behind the head.
  const std::vector<std::size_t> all = stage.saw_ahead();
  REQUIRE(all.size() == 7);
  CHECK(std::vector<std::size_t>(all.begin() + 3, all.end()) == std::vector<std::size_t>{3, 2, 1, 0});
  CHECK(bench.reported().empty());
}

TEST_CASE("Ring: the end of the stream leaves the stage busy until the frames it held come out",
          "[app][ring]") {
  // The thread is kept away from its mailbox: the export asks before the end is read there.
  std::promise<void> release;
  std::atomic<bool> away{false};
  Bench bench;
  VideoStageInit init = bench.init();
  init.credit = [&, wait = release.get_future().share()] {
    if (away.exchange(true)) return;
    wait.wait_for(10s);
  };
  ProbeStage stage(std::move(init), 8, /*held=*/0, /*outputs=*/1, /*extra_frames=*/1);
  stage.wait_for_next(true);
  REQUIRE(stage.frames().try_push(frame(1)));
  REQUIRE(stage.frames().try_push(frame(2)));
  REQUIRE(wait_for([&] { return away.load(); }));
  CHECK(stage.idle());  // frame 2 waits for the next one
  REQUIRE(stage.post(StreamEnd{.epoch = 0}));
  const bool idle = stage.idle();
  const std::size_t out = bench.ring.size();
  release.set_value();
  CHECK_FALSE(idle);
  CHECK(out == 1);
  REQUIRE(wait_for([&] { return stage.idle(); }));
  CHECK(bench.ring.size() == 2);
}

TEST_CASE("Ring: the end of a past epoch says nothing of the current one", "[app][ring]") {
  Bench bench;
  ProbeStage stage(bench.init(), 8, /*held=*/0, /*outputs=*/1, /*extra_frames=*/1);
  stage.wait_for_next(true);
  REQUIRE(stage.post(Flush{.epoch = 1}));
  REQUIRE(stage.post(StreamEnd{.epoch = 0}));
  REQUIRE(stage.frames().try_push(frame(1, 1)));
  REQUIRE(stage.frames().try_push(frame(2, 1)));
  REQUIRE(wait_for([&] { return bench.ring.size() == 1; }));
  REQUIRE(wait_for([&] { return stage.idle(); }));  // frame 2 waits for the next one
  CHECK(bench.ring.size() == 1);
  // The end of this one, then a jump: the new epoch waits again.
  REQUIRE(stage.post(StreamEnd{.epoch = 1}));
  REQUIRE(wait_for([&] { return bench.ring.size() == 2; }));
  REQUIRE(stage.post(Flush{.epoch = 2}));
  REQUIRE(stage.frames().try_push(frame(3, 2)));
  REQUIRE(wait_for([&] { return stage.idle(); }));
  CHECK(bench.ring.size() == 2);
}

TEST_CASE("Ring: a frame from another epoch behind the head stops waiting for the next ones", "[app][ring]") {
  Bench bench;
  ProbeStage stage(bench.init(), 8, /*held=*/0, /*outputs=*/1, /*extra_frames=*/3);
  stage.wait_for_ahead(4);
  REQUIRE(stage.frames().try_push(frame(1)));
  REQUIRE(stage.frames().try_push(frame(2)));
  REQUIRE(stage.frames().try_push(frame(3, /*epoch=*/1)));
  // 1 and 2 end their epoch: produced without waiting; 3 waits for its own.
  REQUIRE(wait_for([&] { return bench.ring.size() == 2; }));
  CHECK(stage.saw_ahead() == std::vector<std::size_t>{1, 0});
  CHECK(bench.reported().empty());
}

TEST_CASE("Ring: more outputs than a pair holds stops the stage, saying so (P14)", "[app][ring]") {
  STATIC_REQUIRE(RingStage::kMaxOutputs == core::kMaxInstantsPerPair);
  Bench bench;
  ProbeStage stage(bench.init(), 16, /*held=*/0, RingStage::kMaxOutputs + 1);
  REQUIRE(stage.frames().try_push(frame(1)));
  REQUIRE(wait_for([&] { return !bench.reported().empty(); }));
  const std::vector<Refusal> refusals = bench.reported();
  CHECK(refusals.front().key == kFatalStageKey);  // fatal, its code kept
  CHECK(refusals.front().code != RefusalCode::ThreadFailed);
  CHECK(refusals.front().detail.find(std::format("{} outputs for one frame, {} at most",
                                                 RingStage::kMaxOutputs + 1, RingStage::kMaxOutputs)) !=
        std::string::npos);
  CHECK(bench.ring.size() == 0);
}

TEST_CASE("Ring: more outputs for one frame than slots, all produced as the slots come back", "[app][ring]") {
  Bench bench;
  constexpr std::uint32_t kSlots = kMaxRingSlots;
  STATIC_REQUIRE(RingStage::kMaxOutputs > kSlots);
  ProbeStage stage(bench.init(), kSlots, /*held=*/0, RingStage::kMaxOutputs);
  REQUIRE(stage.frames().try_push(frame(1)));
  REQUIRE(wait_for([&] { return bench.ring.size() == kSlots; }));
  for (std::uint32_t shown = 0; shown + kSlots < RingStage::kMaxOutputs; ++shown) {
    const RingFrame back = bench.ring.all()[shown];
    REQUIRE(stage.post(SlotFree{.slot = back.slot, .semaphore_value = back.ready_value + 1}));
    REQUIRE(wait_for([&] { return bench.ring.size() == shown + kSlots + 1; }));
  }
  CHECK(bench.ring.size() == RingStage::kMaxOutputs);
  CHECK(bench.reported().empty());
}

TEST_CASE("Ring: a Same output takes neither a slot nor a RingFrame, the next one carries the wanted gap",
          "[app][ring]") {
  Bench bench;
  ProbeStage stage(bench.init(), 8, /*held=*/0, /*outputs=*/3);
  stage.same_output(1);
  REQUIRE(stage.frames().try_push(frame(1)));
  REQUIRE(wait_for([&] { return bench.ring.size() == 2; }));
  CHECK(stage.skipped() == 1);
  CHECK(bench.reported().empty());
  const std::vector<RingFrame> kept = bench.ring.all();
  REQUIRE(kept.size() == 2);
  CHECK_FALSE(kept[0].uninterpolated);
  CHECK(kept[1].uninterpolated);
}

TEST_CASE("Ring: a Late output after a Same: the next comes after a real miss", "[app][ring]") {
  Bench bench;
  ProbeStage stage(bench.init(), 8, /*held=*/0, /*outputs=*/4);
  stage.same_output(1);
  stage.late_output(2);
  REQUIRE(stage.frames().try_push(frame(1)));
  REQUIRE(wait_for([&] { return bench.ring.size() == 2; }));
  const std::vector<RingFrame> kept = bench.ring.all();
  REQUIRE(kept.size() == 2);
  CHECK_FALSE(kept[0].uninterpolated);
  CHECK_FALSE(kept[1].uninterpolated);
}

TEST_CASE("Ring: after a Same output, a jump or a skipped frame is not a wanted gap", "[app][ring]") {
  for (const bool jump : {true, false}) {
    CAPTURE(jump);
    Bench bench;
    ProbeStage stage(bench.init(), 8, /*held=*/0, /*outputs=*/1);
    stage.same_output(0);
    REQUIRE(stage.frames().try_push(frame(1)));
    REQUIRE(wait_for([&] { return stage.skipped() == 1; }));
    stage.wait_for_next(true);
    stage.same_output(-1);
    const std::uint32_t epoch = jump ? 1 : 0;
    if (jump) {
      REQUIRE(stage.post(Flush{.epoch = epoch}));
    } else {
      stage.pass_frame(2);
    }
    REQUIRE(stage.frames().try_push(frame(2, epoch)));
    REQUIRE(stage.frames().try_push(frame(3, epoch)));
    REQUIRE(stage.post(StreamEnd{.epoch = epoch}));
    REQUIRE(wait_for([&] { return bench.ring.size() == (jump ? 2U : 1U); }));
    CHECK_FALSE(bench.ring.all().front().uninterpolated);
  }
}

TEST_CASE("Ring: a frame waiting for a slot makes the device be checked, a lost context seen in 0.3 s (11.5)",
          "[app][ring][stage]") {
  Bench bench;
  ProbeStage stage(bench.init(), 1, /*held=*/0, /*outputs=*/1);
  REQUIRE(stage.frames().try_push(frame(1)));
  REQUIRE(wait_for([&] { return bench.ring.size() == 1; }));
  CHECK(stage.health_checks() == 0);  // nothing waits: no check
  // Frame 2 waits for the only slot, which does not come back: the stage queries the device.
  REQUIRE(stage.frames().try_push(frame(2)));
  REQUIRE(wait_for([&] { return stage.health_checks() >= 2; }));
  CHECK(bench.reported().empty());
  stage.lose_device(true);
  const auto lost_at = std::chrono::steady_clock::now();
  REQUIRE(wait_for([&] { return !bench.reported().empty(); }));
  // A few probes (0.3 s on a desktop); the bound applies to every machine, loaded CI included, without a
  // branch on the environment: it says the loss shows quickly, not after a long timeout.
  CHECK(std::chrono::steady_clock::now() - lost_at <= 1500ms);
  const std::vector<Refusal> refusals = bench.reported();
  // The lost device stays DeviceLost ("restart the player", restart), fatal by its key.
  CHECK(refusals.front().code == RefusalCode::DeviceLost);
  CHECK(refusals.front().key == kFatalStageKey);
  CHECK(refusals.front().detail.find("context lost (probe)") != std::string::npos);
  CHECK(bench.ring.size() == 1);
}

}  // namespace kirari::app::play
