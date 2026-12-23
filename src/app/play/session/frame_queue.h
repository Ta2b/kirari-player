// Ring frames that reached the main thread, not yet shown, and the choice of the one to show at the next
// vsync according to the master clock.
//
// At each round, the frame shown is the last one that is due; those it overtakes are late, never shown, and
// their slots are returned at once. Two rules say what is due, chosen by Session::pick: the clock has reached
// the frame's pts (pick), or the vblank where the frame falls has come (pick_by, with core/vsync_index.h, on
// a screen whose vblanks are numbered). The speed locked on the screen (core/vsync_lock.h) and the VRR floor
// (core/vrr_floor.h) are the session's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "core/frame.h"
#include "core/ring.h"

namespace kirari::app::play {

class FrameQueue {
 public:
  // A reserved vector rather than a deque, which would allocate and free a block every few frames on the
  // presenting thread. Each frame holds a ring slot: never more than kMaxRingSlots (16) of one epoch, and
  // past epochs are returned at a seek; the margin covers a seek while gpu delivers.
  static constexpr std::size_t kReserved = 64;
  FrameQueue() { frames_.reserve(kReserved); }

  // gpu delivers in pts order, epoch by epoch.
  void push(const RingFrame& frame) { frames_.push_back(frame); }

  // Removes and returns the frames of an epoch < epoch (seek, Plan change).
  std::vector<RingFrame> take_stale(std::uint32_t epoch);

  // Removes and returns all frames (stop).
  std::vector<RingFrame> take_all();

  // First frame of the epoch, if it has arrived.
  const RingFrame* first_of(std::uint32_t epoch) const;

  // Frame stepping: the source frame (t = 0) of the epoch that follows shown, at most one and a quarter
  // periods further (content_us), if it and all those before it are written (ready); nullptr otherwise, or if
  // a frame without pts precedes it. From an interpolated frame, only its right source: the grid of Fast mode
  // often leaves it out, and the first source queued is then the drawing after the next.
  template <class Ready>
  const RingFrame* source_after(std::uint32_t epoch, const RingFrame& shown, std::int64_t period_us,
                                const Ready& ready) const {
    const std::int64_t after_us = content_us(shown);
    const std::int64_t until_us = after_us + period_us + period_us / 4;
    for (const RingFrame& f : frames_) {
      if (f.epoch != epoch) continue;
      if (f.pts_us == kNoPts || content_us(f) > until_us || !ready(f)) return nullptr;
      if (content_us(f) > after_us && f.t_num == 0)
        return shown.t_num == 0 || f.right == shown.right ? &f : nullptr;
    }
    return nullptr;
  }

  // The frame to show when the clock reads media_now_us at the vsync: the last one whose pts ≤ media_now_us +
  // lead_us. Those before it go into late. A frame without pts (kNoPts) is shown as soon as it is at the
  // head. Nothing if the head has not been reached. ready: only the head frames it says are written count;
  // the first one that is not stops the choice, and it stays queued with those after it.
  template <class Ready>
  std::optional<RingFrame> pick(std::int64_t media_now_us, std::int64_t lead_us, std::vector<RingFrame>& late,
                                const Ready& ready) {
    return pick_by([&](const RingFrame& frame) { return frame.pts_us <= media_now_us + lead_us; }, late,
                   ready);
  }
  // The same choice, with the deadline given by due (by vblank number) instead of the pts threshold.
  // Templates and not std::function: the lambda of the vblank choice captures four, one allocation per round.
  template <class Due, class Ready>
  std::optional<RingFrame> pick_by(const Due& due, std::vector<RingFrame>& late, const Ready& ready) {
    std::size_t taken = 0;
    std::optional<RingFrame> chosen;
    while (taken < frames_.size()) {
      const RingFrame& head = frames_[taken];
      const bool untimed = head.pts_us == kNoPts;
      if (!(untimed || due(head)) || !ready(head)) break;
      if (chosen) late.push_back(*chosen);
      chosen = head;
      ++taken;
      if (untimed) break;  // without a timestamp: shown alone, in its turn
    }
    frames_.erase(frames_.begin(), frames_.begin() + static_cast<std::ptrdiff_t>(taken));
    return chosen;
  }

  // Removes the head frame (shown without a clock, at the start of an epoch).
  std::optional<RingFrame> pop_front();

  bool empty() const { return frames_.empty(); }
  std::size_t size() const { return frames_.size(); }

 private:
  std::vector<RingFrame> frames_;
};

}  // namespace kirari::app::play
