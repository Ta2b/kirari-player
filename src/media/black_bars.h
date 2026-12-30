// The black bars encoded in the picture itself, which no header announces (those the container names are
// hidden at decoding, picture_crop.h). Measured on keyframes spread over the whole file, then on what they
// have in common: a dark scene hides an edge of the picture on some of them, never on all, and a video that
// changes format on the way (a 4:3 episode with a 16:9 opening) keeps its largest picture.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>
#include <stop_token>
#include <vector>

#include "core/frame.h"
#include "core/shown_area.h"
#include "core/types.h"

namespace kirari::media {

// The black lines and columns on each side of one frame.
struct FrameBars {
  int top = 0;
  int bottom = 0;
  int left = 0;
  int right = 0;
  friend bool operator==(const FrameBars&, const FrameBars&) = default;
};
// Nothing for a black frame, or one that cannot be read (format, memory).
std::optional<FrameBars> bars_of(const DecodedFrame& frame);

// The bars a whole video has, from those of its frames.
class BarMeter {
 public:
  // The bars of a frame of this size. Frames of several sizes: no bars.
  void add(const FrameBars& bars, int width, int height);
  // The picture without its bars; the whole of it without a clear answer.
  ShownArea area() const;
  std::size_t frames() const { return seen_.size(); }

 private:
  std::vector<FrameBars> seen_;
  int width_ = 0;
  int height_ = 0;
  bool resized_ = false;
};

// Reads the keyframes of the played video track, in software, with a demuxer of its own: a background
// thread's work. stop interrupts it, then refuses.
std::expected<ShownArea, Refusal> measure_black_bars(const std::filesystem::path& file,
                                                     const std::stop_token& stop = {});

}  // namespace kirari::media
