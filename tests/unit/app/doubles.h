// Doubles of the modules the vertical slice connects: the screen (present + render), the other threads'
// boxes, the master clock and the gpu thread.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "app/play/player/links.h"
#include "app/play/player/pipeline.h"
#include "chain/run/ring_stage.h"
#include "chain/run/video_stage.h"
#include "core/clock.h"
#include "core/frame.h"
#include "core/inbox.h"
#include "core/messages.h"
#include "core/ring.h"

namespace kirari::app::play::test {

// What the session sent to the other threads, in order.
struct FakeStages final : Stages {
  std::vector<std::string> log;  // "flush 1", "seek 5000000", "play 1 0", "pause"…
  std::vector<SlotFree> freed;
  std::vector<subs::RenderRequest> requests;
  std::vector<double> speeds;  // accepted speeds, in order
  bool refuse_speed = false;   // audio box full: set_speed refuses
  int refuse_flushes = 0;      // the next n Flush are refused (box full), the Seek goes through
  int refuse_clock = 0;        // the next n Play or Pause are refused (audio box full)
  int refuse_audio = 0;        // the next n sound settings are refused (audio box full)
  int refuse_subtitles = 0;    // the next n subtitle requests are refused (subs box full)
  bool quit_called = false;

  bool flush(std::uint32_t epoch) override;
  bool seek(const cmd::Seek& seek) override;
  bool read_on() override {
    log.emplace_back("read on");
    return true;
  }
  bool play(std::uint32_t epoch, std::int64_t media_us) override;
  bool pause() override;
  bool slot_free(const SlotFree& free) override;
  bool request_subtitles(const subs::RenderRequest& request) override;
  void find_next_line(std::int64_t pts_us, std::int64_t delay_us) override {
    log.push_back(std::format("next line {} {}", pts_us, delay_us));
  }
  bool audio(const Command& command) override;
  bool set_speed(double speed) override {
    if (refuse_speed) return false;
    speeds.push_back(speed);
    return true;
  }
  bool audio_lost(std::uint32_t epoch, std::int64_t media_us) override {
    log.push_back(std::format("audio lost {} {}", epoch, media_us));
    return true;
  }
  bool follow_jumps = false;  // follow_jump
  bool follow_jump(std::uint32_t epoch, std::int64_t shown_end_us, std::int64_t next_us) override {
    log.push_back(std::format("jump {} {} {}", epoch, shown_end_us, next_us));
    return follow_jumps;
  }
  bool exhausted = false;  // sound_exhausted
  bool sound_exhausted() const override { return exhausted; }
  void quit() override { quit_called = true; }
};

struct Shown {
  std::optional<RingFrame> frame;
  std::optional<std::int64_t> subtitles_pts;
  bool subtitles_drawn = false;  // they hold at least one rectangle
  std::vector<std::string> osd;
  bool ui = false;               // an interface was to be drawn
  std::optional<PairTint> tint;  // pair debugging (pair_marks.h)
  bool redraws = false;          // ShowRequest::redraws_expected: the kept composition
  double sample_aspect = 1.0;
};

// Screen without a window: each presentation moves forward by a fixed period.
struct FakeScreen final : Screen {
  OutputSize output{1920, 1080};
  std::int64_t period_us = 16'667;
  std::int64_t now_us = 0;
  std::int64_t queue_wait_us = 0;  // time spent in swap_buffers, returned at each presentation
  std::int64_t acquire_us = 0;     // acquisition wait (FIFO queue full), returned at each presentation
  bool is_fullscreen = false;
  bool hidden = false;  // window hidden or minimized: ScreenTiming::presented false
  std::vector<Shown> shown;
  std::vector<RingFrame> retired;
  std::vector<std::uint32_t> unwritten;  // slots whose write is not finished (ready false)

  OutputSize size() const override { return output; }
  int texture_side = 0;
  int max_texture_side() const override { return texture_side; }
  std::expected<ScreenTiming, Refusal> show(const ShowRequest& request) override;
  SlotFree retire(const RingFrame& frame) override;
  bool ready(const RingFrame& frame) const override {
    return std::ranges::find(unwritten, frame.slot) == unwritten.end();
  }
  void write(std::uint32_t slot) { std::erase(unwritten, slot); }
  // Write watcher (Screen::watch): the watched slots, the time their write was seen.
  bool waking = false;
  std::vector<std::uint32_t> watched;
  std::vector<std::pair<std::uint32_t, std::int64_t>> written_us;
  void watch(const RingFrame& frame) override { watched.push_back(frame.slot); }
  std::optional<std::int64_t> written_at(const RingFrame& frame) override {
    const auto it = std::ranges::find(written_us, frame.slot, &std::pair<std::uint32_t, std::int64_t>::first);
    if (it == written_us.end()) return std::nullopt;
    const std::int64_t at = it->second;
    written_us.erase(it);
    return at;
  }
  bool wakes_on_write() const override { return waking; }
  std::optional<Refusal> lost;  // Screen::device_lost
  std::optional<Refusal> device_lost() const override { return lost; }
  std::optional<core::VblankGrid> grid;  // Screen::vblank_grid
  std::optional<core::VblankGrid> vblank_grid() const override { return grid; }
  void set_fullscreen(bool on) override { is_fullscreen = on; }
  bool fullscreen() const override { return is_fullscreen; }
};

struct FakeClock final : MasterClock {
  ClockSnapshot value;
  ClockSnapshot snapshot() const override { return value; }
};

// Ring frame for a given pts, slot and value ready as gpu would set them.
RingFrame ring_frame(std::uint32_t slot, std::int64_t pts_us, std::uint32_t epoch = 0,
                     std::uint64_t ready_value = 1);

// Substitute gpu thread: each decoded frame takes a free slot and goes as is to the main thread, without
// compute; flow control and slots are RingStage's.
class PassthroughStage final : public RingStage {
 public:
  static std::expected<std::unique_ptr<VideoStage>, Refusal> start(VideoStageInit init, std::uint32_t slots);
  ~PassthroughStage() override { stop(); }

 private:
  PassthroughStage(VideoStageInit init, std::uint32_t slots) : RingStage(std::move(init), slots, 0) {}
  std::expected<Output, Refusal> produce(const DecodedFrame& frame, std::uint32_t, std::uint32_t,
                                         std::uint64_t, std::uint64_t) override {
    return Output{.pts_us = frame.pts_us, .left = frame.id, .right = frame.id};
  }
};

}  // namespace kirari::app::play::test
