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

namespace kirari::gpu {
struct PairScores;
}  // namespace kirari::gpu

namespace kirari::app::play {

enum class PairVerdict : std::uint8_t { Held, Cut };

struct PairMark {
  std::uint32_t epoch = 0;
  std::int64_t from_us = 0;  // pts de a
  std::int64_t to_us = 0;    // pts de b
  PairVerdict verdict = PairVerdict::Held;
};

// The last recorded pairs, written by gpu and read by main at each presentation (short lock).
class PairMarks {
 public:
  // Enough for gpu's lead over the display (ring and frames in flight) at ×1 as at ×8.
  static constexpr std::size_t kKept = 64;
  void add(const PairMark& mark);
  // The verdict of the pair that ends at or after pts_us and starts before: the shown frame is part of it.
  std::optional<PairVerdict> at(std::uint32_t epoch, std::int64_t pts_us) const;
  void clear();

 private:
  mutable std::mutex mutex_;
  std::array<PairMark, kKept> marks_{};
  std::size_t count_ = 0;
  std::size_t next_ = 0;
};

// The kirari.log line of a recorded pair: "paire tenue 12.345 s → 12.387 s, pire bloc 0.41 (tenue ≤ 0.70),
// score 0.031 (coupe > 0.120), plans : même plan". known_cut: the answer of the pre-analysis shots, nothing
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
