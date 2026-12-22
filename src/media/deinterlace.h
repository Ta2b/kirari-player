// Deinterlacing of software images: libavfilter's bwdif, one image at a time (send_frame), only the images
// marked interlaced processed. bwdif reads the next image: the output is one image late, returned by flush()
// at the end of the stream.
//
// A 29.97 fps interlaced stream is almost always, in anime, 23.976 telecine (3:2). It goes through fieldmatch
// (the fields of one image stitched back together), bwdif on the images still combed only, then decimate (the
// duplicate image of each five-image cycle dropped): 23.976 whole images instead of 29.97 images rebuilt from
// one field.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <memory>
#include <optional>

#include "core/types.h"
#include "media/av_util.h"

namespace kirari::media {

enum class FieldMode {
  Deinterlace,      // bwdif alone
  InverseTelecine,  // fieldmatch, bwdif on the combed images, decimate
  MatchFields,      // fieldmatch, bwdif on the combed images, without decimate: 2:2, progressive MBAFF
};

class Deinterlacer {
 public:
  // centred: an inverse telecine keeps its images around their source's instants instead of spacing them
  // evenly from the first one read, for a reader (the shot pre-analysis) whose instants serve another.
  explicit Deinterlacer(FieldMode mode = FieldMode::Deinterlace, bool centred = false);
  ~Deinterlacer();
  Deinterlacer(Deinterlacer&&) noexcept;
  Deinterlacer& operator=(Deinterlacer&&) noexcept;

  // A decoded image, in microseconds; the graph is rebuilt if the size or the format changes, after returning
  // the images it retained.
  std::expected<void, Refusal> push(FramePtr frame);
  // The end of the stream: the retained images come out through pull().
  std::expected<void, Refusal> flush();
  // A deinterlaced image, or nothing while bwdif waits for the next one.
  std::expected<FramePtr, Refusal> pull();
  // A jump: the graph is thrown away, rebuilt at the next image.
  void reset();
  bool active() const;  // an interlaced image has passed since opening or the last jump

 private:
  struct Graph;
  std::expected<FramePtr, Refusal> take();  // an image of the graph, in microseconds
  std::expected<void, Refusal> rebuild(const AVFrame& frame);
  void resync(AVFrame& out);  // telecine: decimate's timestamps realigned on the source's
  std::unique_ptr<Graph> graph_;
  std::deque<FramePtr> drained_;  // the old graph's images, returned before the new one's
  FieldMode mode_ = FieldMode::Deinterlace;
  bool centred_ = false;
  bool active_ = false;
  std::optional<std::int64_t> offset_us_;  // source instant minus decimate's, since the last realignment
  // centred_: the same of the last images, a cycle of the pulldown at most, and how many since a realignment.
  std::array<std::int64_t, 4> cycle_us_{};
  std::size_t cycle_seen_ = 0;
};

}  // namespace kirari::media
