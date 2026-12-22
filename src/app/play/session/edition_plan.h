// Playing a Matroska ordered edition in its order: the parts are ranges of the file, played one after the
// other. At the end of a part, an exact seek leads to the start of the next one, unless it extends it in the
// file; after the last, playback ends. The playback bar stays the file's. The parts of another file (linked
// theme) are not played.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace kirari::app::play {

struct PlayPart {
  static constexpr std::int64_t kToEnd = std::numeric_limits<std::int64_t>::max();
  std::int64_t start_us = 0;
  std::int64_t end_us = kToEnd;
};

class EditionPlan {
 public:
  struct Jump {
    std::int64_t to_us = 0;
  };
  struct End {};
  using Step = std::variant<std::monostate, Jump, End>;

  EditionPlan() = default;
  explicit EditionPlan(std::vector<PlayPart> parts) : parts_(std::move(parts)) {}

  bool active() const { return !parts_.empty(); }

  // A requested seek (bar, keys, resume) to target_us: the part that contains it becomes the current part.
  // Outside any part: the start of the first part that follows in the file. std::nullopt: after the last,
  // playback is over.
  std::optional<std::int64_t> seek(std::int64_t target_us);

  // A frame of the current epoch is shown at pts_us; period_us: the source's period (0 unknown), not that of
  // the interpolated output, which would find the part's last frame one source too late. Returns the jump to
  // the next part when the next source would leave the part, or the end.
  Step shown(std::int64_t pts_us, std::int64_t period_us);

  // From this instant, the frames of the file are no longer those of the part being played, nor of the parts
  // that extend it: none is shown. kToEnd without a part entered.
  std::int64_t end_us() const;
  // The part being played has nothing more to show (the clock has passed end_us, or the file ends): the jump
  // to the part that follows it in the edition, or the end.
  Step over();

 private:
  std::size_t last_extending() const;  // the last of the parts that extend the current one in the file
  Step next();
  bool inside(std::size_t index, std::int64_t pts_us, std::int64_t period_us) const;

  std::vector<PlayPart> parts_;
  std::size_t index_ = 0;  // the current part, in the edition's order
  bool entered_ = false;   // a frame of the current part has been shown since the last jump
  bool jumped_ = false;    // a jump to the current part is waiting for its first frame
};

}  // namespace kirari::app::play
