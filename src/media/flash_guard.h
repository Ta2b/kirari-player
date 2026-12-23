// Detection of flashes dangerous for photosensitive people.
//
// Rules of EA IRIS (BSD-3), the free tool that serves as arbiter (docs/flash-limiter.md), themselves those of
// ITU-R BT.1702 and of the Harding tests:
//
// - A transition: the image's average luminance varies in one direction by at least 14 cd/m² (differences in
//   the same direction add up over a second at most), the darker image under 160 cd/m² (IRIS: 0.1 and 0.8 of
//   relative luminance, for a white of 200 cd/m²). A difference only counts if at least a quarter of the
//   screen carries it: cells moved in its direction by at least half of it, or by 7 cd/m² (half the
//   threshold) when that is less. Saturated red: the same on the average of red, threshold 14 on IRIS's scale
//   (media/flash_cells.h). A flash is a pair of opposite transitions.
// - The thresholds are 30% below those of IRIS (20): IRIS judges for a television with a white of 200 cd/m²,
//   an HDR screen shows SDR white higher (265 cd/m² on a 1,000 cd/m² QD-OLED) and its highlights well beyond.
//   The night lightning of Re:Zero S4E18 (3:37) stayed at a 0.09 difference, under IRIS's 0.1.
// - Frequency: more than three flashes (six transitions) in one second; or, over five seconds, at least four
//   seconds at two flashes per second or more (the long sequence, measured like IRIS).
//
// The light judged is the source's (SDR white at 203 cd/m², the nits of a PQ or HLG source), like IRIS: the
// grade amplifies a flash of the source, it does not create one. The first version judged each cell of 16 × 9
// at the grade's light, over a quarter of a 10° field (WCAG), with a Michelson contrast above 160 cd/m²:
// ordinary anime motion passed for flashes (Sintel: 490 s marked out of 888, IRIS none). The cells now only
// serve the dimming (flash_dimmer.h).
//
// The limiter returns a dangerous sequence (from its first transition to one second after the last);
// media/flash_dimmer.h dims its images.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "media/flash_cells.h"

namespace kirari::media {

inline constexpr double kFlashStepNits = 14.0;
inline constexpr double kFlashDarkNits = 160.0;
inline constexpr double kFlashRedStep = 14.0;
inline constexpr int kFlashesPerSecond = 3;  // beyond, the sequence is dangerous
// The long sequence (IRIS, TransitionTracker): at least two flashes per second, four seconds out of five.
inline constexpr int kFlashLongTransitions = 4;
inline constexpr std::int64_t kFlashLongWindowUs = 5'000'000;
inline constexpr std::int64_t kFlashLongBusyUs = 4'000'000;
// The sequence holds one second after the last dangerous instant.
inline constexpr std::int64_t kFlashHoldUs = 1'000'000;
inline constexpr double kFlashArea = 0.25;      // of the screen that changes, for a difference to count
inline constexpr std::size_t kFlashZones = 16;  // the analysis at ingestion: 4 × 4 zones

// A timestamp equal to the last one or behind it by at most kFlashJumpUs (a badly stamped TS or MKV, two
// frames with the same best-effort timestamp) is not a jump: the image is skipped. Beyond it, backward or
// forward, the history no longer follows the video and starts over: a gap would otherwise compare two
// unrelated images and count its whole length as flashing.
inline constexpr std::int64_t kFlashJumpUs = 500'000;
enum class PtsStep : std::uint8_t { Next, Stale, Jump };
constexpr PtsStep pts_step(std::int64_t last_us, std::int64_t pts_us) {
  if (last_us == INT64_MIN) return PtsStep::Next;
  if (pts_us <= last_us) return last_us - pts_us <= kFlashJumpUs ? PtsStep::Stale : PtsStep::Jump;
  return pts_us - last_us > kFlashJumpUs ? PtsStep::Jump : PtsStep::Next;
}

// The dangerous sequence an image is in.
struct FlashDanger {
  // The first transition of the second (or of the five seconds, for a long sequence) that triggered it, moved
  // back while it holds when the long sequence concludes after the short rule.
  std::int64_t from_us = 0;
  std::int64_t until_us = 0;
  std::int64_t last_turn_us = 0;  // the last transition seen, luminance or red, dangerous or not
  bool red = false;               // the saturated red rule marked it (alone or with luminance)
};

class FlashGuard {
 public:
  // The source image at pts_us. True as long as the dangerous sequence holds.
  bool push(std::int64_t pts_us, const FlashCells& cells);
  // The sixteen zones of the analysis at ingestion (4 × 4, cd/m²).
  bool push(std::int64_t pts_us, std::span<const float, kFlashZones> zone_nits);
  // The same luminance everywhere (the tests, and a source without zones).
  bool push(std::int64_t pts_us, double nits);

  // An image whose analysis is missing: in the middle of an already fast series of variations (five
  // transitions in the second: one more hidden flash would make it dangerous), it counts as one transition,
  // once per series of lost images. Outside that, nothing: a single transition followed by lost images (the
  // start of a video, a loaded GPU) would mark a still image.
  bool missed(std::int64_t pts_us);
  // The sequence holds at the last image seen.
  bool limited() const { return last_pts_ < limited_until_; }
  // The sequence that holds at the last image seen, if any.
  std::optional<FlashDanger> danger() const {
    if (!limited()) return std::nullopt;
    return FlashDanger{.from_us = danger_from_,
                       .until_us = limited_until_,
                       .last_turn_us = last_turn_,
                       .red = red_sequence_};
  }

  void reset();

 private:
  // One kind of flash: luminance, or saturated red.
  struct Kind {
    std::vector<float> last;  // the previous image, cell by cell
    double last_mean = 0.0;
    // The differences of the current variation, in one direction, over a second at most, and their sum. Each
    // keeps the mean it started from: the darker image of a transition is the lowest of its variation.
    struct Step {
      std::int64_t pts_us = 0;
      double diff = 0.0;
      double from = 0.0;
    };
    std::deque<Step> run;
    double run_sum = 0.0;
    bool counted = false;            // the variation has made its transition
    std::deque<std::int64_t> turns;  // transitions of the last second
    // The last five seconds, image by image: at least kFlashLongTransitions in the second, and the first
    // transition of that second (the start of the long sequence).
    struct Busy {
      std::int64_t pts_us = 0;
      bool busy = false;
      std::int64_t first_turn_us = 0;
    };
    std::deque<Busy> busy;
  };

  static void feed(Kind& kind, std::int64_t pts_us, std::span<const float> values, bool luminance);
  bool judge(std::int64_t pts_us);
  // True if this kind is dangerous at pts_us; from: the start of its sequence.
  static bool dangerous(Kind& kind, std::int64_t pts_us, std::int64_t& from);

  Kind luminance_;
  Kind red_;
  int w_ = 0, h_ = 0;
  std::int64_t last_pts_ = INT64_MIN;
  std::int64_t limited_until_ = INT64_MIN;
  std::int64_t danger_from_ = 0;
  std::int64_t previous_end_ = INT64_MIN;  // the end of the sequence before the current one
  std::int64_t last_turn_ = INT64_MIN;
  bool red_sequence_ = false;  // the red rule concluded during the current sequence
  bool started_ = false;
  bool missing_ = false;  // the last image seen is a lost analysis
};

}  // namespace kirari::media
