// Pair debugging (Statistics menu, "Held and cut pairs"): each pair (a, b) that the gpu stage judges held
// (identical drawing, no RIFE) or cut (scene cut) is recorded here with its pts interval, then tinted on
// screen while a frame of this interval is shown (usually b alone: a fraction of a second), and written to
// kirari.log with its measurements. Nothing is written or tinted while the setting is off: normal playback
// sees nothing. The setting only lives for the session.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>

#include "core/ring.h"
#include "core/types.h"

namespace kirari::gpu {
struct PairScores;
}  // namespace kirari::gpu

namespace kirari::app::play {

enum class PairVerdict : std::uint8_t { Held, Cut };

struct PairMark {
  std::uint32_t epoch = 0;
  std::int64_t from_us = 0;  // pts of a
  std::int64_t to_us = 0;    // pts of b
  PairVerdict verdict = PairVerdict::Held;
  SourceId right;  // b
};

// The last recorded pairs, written by gpu and read by main at each presentation (short lock).
class PairMarks {
 public:
  // Enough for gpu's lead over the display (ring and frames in flight) at ×1 as at ×8.
  static constexpr std::size_t kKept = 64;
  void add(const PairMark& mark);
  // The verdict of the pair that ends at or after pts_us and starts before: the shown frame is part of it.
  std::optional<PairVerdict> at(std::uint32_t epoch, std::int64_t pts_us) const;
  // The verdict of the pair a shown frame comes from. A source shown as is ends its pair, whatever its pts:
  // Fast mode moves it to a vsync, up to half a period past its own.
  std::optional<PairVerdict> of(const RingFrame& frame) const;
  void clear();

 private:
  // The last recorded pair that matches; mutex_ held by the caller.
  template <class Match>
  std::optional<PairVerdict> last(const Match& match) const {
    // From the most recent to the oldest: a redone pair (same interval) answers with its last verdict.
    for (std::size_t k = 1; k <= count_; ++k) {
      const PairMark& mark = marks_[(next_ + kKept - k) % kKept];
      if (match(mark)) return mark.verdict;
    }
    return std::nullopt;
  }
  mutable std::mutex mutex_;
  std::array<PairMark, kKept> marks_{};
  std::size_t count_ = 0;
  std::size_t next_ = 0;
};

// The kirari.log line of a recorded pair: "pair held 12.345 s → 12.387 s, worst block 0.41 (held ≤ 0.70),
// score 0.031 (cut > 0.119), shots: same shot". known_cut: the answer of the pre-analysis shots, nothing
// outside their timeline. useful_area: the share of the image outside black bars (the score is relative to
// it).
std::string pair_mark_line(const PairMark& mark, const gpu::PairScores& scores, std::optional<bool> known_cut,
                           double useful_area);

// The tint of a verdict, in sRGB: a light veil over the whole image (wash) and a stronger frame (frame). Blue
// for a held drawing, red for a cut.
struct PairTint {
  std::array<float, 4> wash{};
  std::array<float, 4> frame{};
  friend bool operator==(const PairTint&, const PairTint&) = default;
};
PairTint pair_tint(PairVerdict verdict);

}  // namespace kirari::app::play
