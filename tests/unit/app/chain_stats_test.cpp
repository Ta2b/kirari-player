// The OSD reading (ChainStats) and the lifetime of the backend whose kernels it reads.
#include "app/play/live/chain_stats.h"

#include <atomic>
#include <chrono>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

// Fake kernels: only video memory answers, and counts its reads.
class CountingKernels final : public gpu::KernelOps {
 public:
  std::atomic<int> reads{0};
  std::atomic<bool> reading{false};   // a reading in progress
  std::chrono::milliseconds slow{0};  // duration of a reading (cudaMemGetInfo waiting for the context lock)
  std::optional<DeviceMemory> device_memory() override {
    reading = true;
    std::this_thread::sleep_for(slow);
    ++reads;
    reading = false;
    return DeviceMemory{.used = 1, .total = 2};
  }
  std::expected<void, Refusal> ingest(const DecodedFrame&, const gpu::IngestSpec&,
                                      const gpu::Tensor&) override {
    return refuse(RefusalCode::FormatUnsupported, "fake");
  }
  std::expected<void, Refusal> resample(const gpu::Tensor&, kernels::Filter, const gpu::Tensor&) override {
    return refuse(RefusalCode::FormatUnsupported, "fake");
  }
  std::expected<void, Refusal> rife_crop(const gpu::Tensor&, const gpu::Tensor&) override {
    return refuse(RefusalCode::FormatUnsupported, "fake");
  }
  std::expected<void, Refusal> warp_blend(const gpu::Tensor&, const gpu::Tensor&, const gpu::Motion&, float,
                                          const gpu::Tensor&) override {
    return refuse(RefusalCode::FormatUnsupported, "fake");
  }
  std::expected<void, Refusal> write_ring(const gpu::Tensor&, const RingSlotDesc&,
                                          const gpu::RingWrite&) override {
    return refuse(RefusalCode::FormatUnsupported, "fake");
  }
};

TEST_CASE(
    "ChainStats: after stop(), no sample reads the kernels anymore, even if the OSD asks again (A08-02)",
    "[app][stats]") {
  const LiveSettings live;
  CountingKernels kernels;
  ChainStats stats(live, kernels, false, 24.0);
  static_cast<void>(stats.memory());  // the thread is born at the first call
  for (int i = 0; i < 200 && kernels.reads.load() == 0; ++i) std::this_thread::sleep_for(5ms);
  REQUIRE(kernels.reads.load() > 0);
  stats.stop();
  const int seen = kernels.reads.load();
  static_cast<void>(stats.memory());   // the OSD still open: the thread is not reborn
  std::this_thread::sleep_for(700ms);  // more than one reading round (500 ms)
  CHECK(kernels.reads.load() == seen);
}

TEST_CASE("ChainStats: no interpolation line once it is turned off, its engine still loaded",
          "[app][stats]") {
  LiveSettings live;
  CountingKernels kernels;
  const ChainStats stats(live, kernels, true, 24.0);
  live.set_rife_factor({.num = 2, .den = 1});
  REQUIRE_FALSE(stats.rife().empty());
  CHECK(stats.rife()[0].fields[0] == OsdField{"Factor", "×2"});
  live.set_rife_factor({.num = 1, .den = 1});
  CHECK(stats.rife().empty());
  live.set_rife_factor({.num = 0, .den = 1});
  CHECK(stats.rife().empty());
}

// A slow reading in flight when the chain stops. stop() must wait for it: the backend is destroyed right
// after, and the reading would read released kernels.
TEST_CASE("ChainStats: stop() waits for the sample in flight before releasing the kernels (A30-07)",
          "[app][stats]") {
  const LiveSettings live;
  CountingKernels kernels;
  kernels.slow = 300ms;
  ChainStats stats(live, kernels, false, 24.0);
  static_cast<void>(stats.memory());
  for (int i = 0; i < 200 && !kernels.reading.load(); ++i) std::this_thread::sleep_for(2ms);
  REQUIRE(kernels.reading.load());
  stats.stop();
  CHECK_FALSE(kernels.reading.load());
  CHECK(kernels.reads.load() >= 1);
}

TEST_CASE("ChainStats: stop() without a started sample starts nothing", "[app][stats]") {
  const LiveSettings live;
  CountingKernels kernels;
  ChainStats stats(live, kernels, false, 24.0);  // one read at opening
  stats.stop();                                  // one at closing, for the log
  const int seen = kernels.reads.load();
  CHECK(seen == 2);
  static_cast<void>(stats.memory());
  std::this_thread::sleep_for(50ms);
  CHECK(kernels.reads.load() == seen);  // no reading thread
}

// A pair of 4 frames, each with `each_us` of compute, seen written by main.
void feed_pair(LiveSettings& live, std::uint32_t pair, std::int64_t each_us, bool heavy, std::int64_t& now) {
  live.auto_expect(pair, 4, 0, heavy);
  for (int image = 0; image < 4; ++image) {
    const std::int64_t submitted = now;
    now += each_us;
    live.auto_written(pair, submitted, now);
  }
}

// The expected Fast gap that the OSD and the count of misses without a planned gap read: that of a calm pair.
// A heavy pair plans its own, longer one, and carries it on its frames (RingFrame::planned_gap_us): without
// that, on a 165 Hz screen, each of its frames counted one miss and Fast fell back.
TEST_CASE("ChainStats: Fast at 165 Hz, the output period is that of a calm pair", "[app][stats][free]") {
  LiveSettings live;
  live.set_free(true, 6'061, 0);
  live.set_vsync(6'061, 3'000);
  std::int64_t now = 20'000'000;
  for (std::uint32_t pair = 1; pair <= 8; ++pair) feed_pair(live, pair, 4'000, false, now);
  for (std::uint32_t pair = 9; pair <= 16; ++pair) feed_pair(live, pair, 9'000, true, now);
  CountingKernels kernels;
  ChainStats stats(live, kernels, true, 23.976);
  CHECK(stats.output_period_us() == 6'061);  // 4.4 ms, rounded up to the vsync above
  const auto [heavy_step, gap] = live.free_step(now, true);
  CHECK(heavy_step == 9'900);  // 9 ms × 1.10: two vsyncs on the grid
  CHECK(gap == 6'061);
  CHECK(heavy_step > stats.output_period_us() + stats.output_period_us() / 4);
  stats.stop();
}

// The log's Fast reading, every 5 s of a whole film: written only when it says something new.
TEST_CASE("ChainStats: a steady Fast reading is not written again, a changed one is", "[app][stats][free]") {
  const core::FreeInfo written{.fps = 140.0, .load_pct = 70, .step_us = 6'061, .pressure = 1.0, .lost = 4};
  core::FreeInfo now = written;
  CHECK_FALSE(free_status_news(written, now));
  now.fps = 24.0;  // a held drawing: the planned rate and the GPU limit fall, the card is the same
  now.load_pct = 5;
  now.lost = 9;
  CHECK_FALSE(free_status_news(written, now));
  now.step_us = 7'000;
  CHECK_FALSE(free_status_news(written, now));
  now.step_us = 9'000;  // a heavier scene, or the pressure of lost frames
  CHECK(free_status_news(written, now));
  CHECK(free_status_news(now, written));
}

TEST_CASE("ChainStats: lost frames that add up are written, further and further apart",
          "[app][stats][free]") {
  core::FreeInfo written{.step_us = 6'061};
  int lines = 0;
  for (std::uint32_t lost = 0; lost <= 10'000; ++lost) {
    const core::FreeInfo now{.step_us = 6'061, .lost = lost};
    if (!free_status_news(written, now)) continue;
    written = now;
    ++lines;
  }
  CHECK(lines >= 10);
  CHECK(lines <= 20);
  CHECK(free_status_news(written, core::FreeInfo{.step_us = 6'061}));  // counted from zero again
}

TEST_CASE("ChainStats: the first known service gap is written", "[app][stats][free]") {
  CHECK_FALSE(free_status_news(core::FreeInfo{}, core::FreeInfo{}));
  CHECK(free_status_news(core::FreeInfo{}, core::FreeInfo{.step_us = 6'061}));
}

}  // namespace
}  // namespace kirari::app::play
