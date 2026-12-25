// gpu thread of the vertical slice: one decoded frame → one or more outputs (RIFE: the intermediate frames,
// then it) → one ring slot and one RingFrame to the main thread each. Flow control and the slot protocol
// (core/ring.h) are here; what happens to the frames (interpolation, upscaling, plain copy) is a subclass's
// business.
//
// Flow control: at most kMaxFrames frames in flight (in the inbox or waiting for a slot), plus those a
// subclass reads ahead beyond the next one (extra_frames); try_push refuses beyond that, and each frame that
// goes out returns a Credit to the source thread.
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <expected>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>

#include "chain/run/source_frames.h"
#include "chain/run/video_stage.h"
#include "core/cadence.h"
#include "core/frame.h"
#include "core/inbox.h"
#include "core/messages.h"
#include "core/ring.h"

namespace kirari::app::play {

class RingStage : public VideoStage, public FrameSink {
 public:
  static constexpr std::size_t kMaxFrames = 4;
  // One pair of the cadence accumulator at most (×10): beyond it, outputs() is refused.
  static constexpr auto kMaxOutputs = static_cast<std::uint32_t>(core::kMaxInstantsPerPair);

  RingStage(const RingStage&) = delete;
  RingStage& operator=(const RingStage&) = delete;
  ~RingStage() override;

  FrameSink& frames() override { return *this; }
  bool try_push(DecodedFrame&& frame) override;
  bool post(const SlotFree& free) override { return inbox_.try_push(SlotFree{free}); }
  bool post(const Flush& flush) override;
  bool post(const Command& command) override { return inbox_.try_push(Command{command}); }
  bool post(const StreamEnd& end) override;
  // The RingFrames go into main's inbox before the frame leaves in_flight_.
  bool idle() const override {
    const std::size_t frames = in_flight_.load();
    return frames == 0 || (frames <= frames_ahead() && !ended());
  }
  const std::optional<DecodedFrame>& resized() const override { return resized_; }

 protected:
  // slots: number of ring slots; generation: the ring's. extra_frames: frames in flight beyond kMaxFrames,
  // for a subclass that reads more than one frame ahead (frames_ahead).
  RingStage(VideoStageInit init, std::uint32_t slots, std::uint32_t generation, std::size_t extra_frames = 0);
  // Starts the thread; to call at the end of the subclass constructor.
  std::expected<void, Refusal> start(std::string_view name);
  // Stops the thread and waits for it: each subclass destructor calls it first, because the thread calls
  // produce() while it runs.
  void stop();
  // What an output shows: its instant and the sources around it.
  struct Output {
    std::int64_t pts_us = 0;
    SourceId left;
    SourceId right;
    core::Ratio t{.num = 0, .den = 1};  // RingFrame::t_num / t_den: 0 for a source shown as is
    bool uninterpolated = false;        // RingFrame::uninterpolated
    bool debanded = false;              // RingFrame::debanded
    std::uint32_t graded = 0;           // RingFrame::graded
    bool repeated = false;              // RingFrame::repeated: copy of a frame already computed
    // A source shown again at another instant of its pair, whose t stays 0: that instant, which renews its
    // AV1 grain (RingFrame::grain_salt); 0 otherwise, t does.
    core::Ratio again{.num = 0, .den = 1};
    // The source shown as is when it is not the frame (the one before it).
    std::optional<SourceAt> shown;
    std::int64_t file_us = kNoPts;   // RingFrame::file_us of an interpolated frame
    std::optional<Between> between;  // RingFrame::between
    bool before_pair = false;        // shown before the pair: it does not count in it (RingFrame::pair)
  };
  // Number of outputs of frame (1 to kMaxOutputs), decided once when it reaches the head; 1 by default. A
  // refusal stops the video like a refusal of produce, and so does more than kMaxOutputs.
  virtual std::expected<std::uint32_t, Refusal> outputs(const DecodedFrame& /*frame*/) { return 1U; }
  // The frames the head frame waits for behind it before outputs: 1 for DistilDRBA, which reads the frame
  // after the pair (one frame of delay), more for Smooth, which looks for the end of a held drawing; 0 by
  // default. next(k) gives them during outputs and produce: the k-th after the head, from the same epoch, or
  // nullptr (epoch that ends before it, end of stream). Without them, the head frame is produced when a frame
  // from another epoch waits behind it, or at StreamEnd.
  virtual std::size_t frames_ahead() const { return 0; }
  // True: frame, at the head and not produced yet, is already past (next, the following one of the same
  // epoch, is due); it is skipped without computation, and the subclass forgets what assumed it. A chain
  // slower than the source thus shows fewer frames instead of holding back the source, and with it the sound
  // and the clock. By default: never (export).
  virtual bool passed(const DecodedFrame& /*frame*/, const DecodedFrame& /*next*/) { return false; }
  const DecodedFrame* next(std::size_t k = 1) const {
    if (k == 0 || pending_.size() <= k) return nullptr;
    for (std::size_t i = 1; i <= k; ++i) {
      if (pending_[i].epoch != pending_[0].epoch) return nullptr;
    }
    return &pending_[k];
  }
  // The fate of an output: Write writes it into a slot, Same leaves it as the display already shows it (no
  // slot, no RingFrame); the next output that is written then carries uninterpolated, because the gap before
  // it is not a miss. Late (Fast mode at constant step): the instant would be past when the frame appeared;
  // neither computed nor written, it really is missing (late() instead of produce).
  enum class Fate : std::uint8_t { Write, Same, Late };
  virtual Fate fate(const DecodedFrame& /*frame*/, std::uint32_t /*output*/) { return Fate::Write; }
  // Called instead of produce for a Same output: the subclass keeps its counts up to date.
  virtual void skip(const DecodedFrame& /*frame*/, std::uint32_t /*output*/) {}
  // Called instead of produce for a Late output; a refusal stops the video like a refusal of produce.
  virtual std::expected<void, Refusal> late(const DecodedFrame& /*frame*/, std::uint32_t /*output*/) {
    return {};
  }
  // A frame has waited for a slot for more than kHealthAfterUs: is the device still there? A refusal
  // (DeviceLost) stops the video like a refusal of produce, instead of waiting for a SlotFree that will not
  // come. By default: nothing to check.
  static constexpr std::int64_t kHealthAfterUs = 200'000;
  virtual std::expected<void, Refusal> health() { return {}; }
  // Fast mode: the planned pts gap of output output since the previous instant (RingFrame::planned_gap_us); 0
  // by default, unknown.
  virtual std::int64_t planned_gap_us(std::uint32_t /*output*/) const { return 0; }
  // Outside Fast mode: the pts gap between two outputs of the head frame's pair (RingFrame::spacing_us); 0 by
  // default, unknown.
  virtual std::int64_t spacing_us() const { return 0; }
  // Writes output output (0 ≤ output < outputs(frame)) into the slot: wait for wait_value on the GPU, signal
  // signal_value (odd).
  virtual std::expected<Output, Refusal> produce(const DecodedFrame& frame, std::uint32_t output,
                                                 std::uint32_t slot, std::uint64_t wait_value,
                                                 std::uint64_t signal_value) = 0;
  // The waits for a free slot before a write (the display does not return them fast enough): count, total and
  // longest, for the final log. Read by the gpu thread only.
  struct SlotWaits {
    std::uint64_t count = 0;
    std::int64_t total_us = 0;
    std::int64_t longest_us = 0;
  };
  const SlotWaits& slot_waits() const { return slot_waits_; }

 private:
  // A slot was freed for the head frame: its wait, if there was one, counts (slot_waits).
  void slot_found();
  using StageInbox = Inbox<DecodedFrame, SlotFree, Command, Flush, StreamEnd>;
  void run(const std::stop_token& stop, const ThreadReport& report);
  void emit(const ThreadReport& report);
  std::uint32_t next_free_slot() const;
  RingFrame ring_frame(const Output& produced, const DecodedFrame& frame, std::uint32_t slot,
                       std::uint64_t ready, std::int64_t submitted_us) const;
  void fail(const ThreadReport& report, const Refusal& refusal);

  // True: the head frame still waits for frames behind it (frames_ahead).
  bool waits_ahead() const;
  // No more frames to come in the current epoch. Known as soon as it is posted and not when the thread reads
  // it: idle(), asked right after the end, would leave out the frames that were waiting for the next one.
  bool ended() const { return end_epoch_.load() == std::int64_t{posted_epoch_.load()}; }

  VideoStageInit init_;
  std::uint32_t generation_;
  std::size_t max_frames_;
  StageInbox inbox_;
  std::atomic<std::size_t> in_flight_{0};
  std::atomic<std::uint32_t> posted_epoch_{0};  // that of the last Flush posted
  std::atomic<std::int64_t> end_epoch_{-1};     // that of the last StreamEnd posted; −1: none
  // Owned by the gpu thread.
  std::deque<DecodedFrame> pending_;
  std::uint32_t front_outputs_ = 0;      // outputs of the head frame; 0: not decided yet
  std::uint32_t front_done_ = 0;         // outputs already written or left as they are (Same)
  bool gap_ = false;                     // a Same output comes before: the next written one carries
                                         // uninterpolated
  std::vector<std::uint64_t> released_;  // last value returned per slot (0 on the first round)
  std::vector<bool> free_;
  std::uint32_t next_slot_ = 0;  // the next slot tried: slots are taken in turn
  std::uint32_t epoch_ = 0;
  bool failed_ = false;
  std::optional<DecodedFrame> resized_;  // resized(): set once, before its refusal is posted
  std::int64_t slot_wait_since_us_ = 0;  // the head frame has waited for a slot since this instant; 0: no
  SlotWaits slot_waits_;
  std::jthread thread_;
};

}  // namespace kirari::app::play
