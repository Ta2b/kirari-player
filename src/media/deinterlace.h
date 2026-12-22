// Deinterlacing of software images: libavfilter's bwdif, one image at a time (send_frame), only the images
// marked interlaced processed. bwdif reads the next image: the output is one image late, returned by flush()
// at the end of the stream.
//
// A 29.97 fps interlaced stream is almost always, in anime, 23.976 telecine (3:2). It goes through fieldmatch
// (the fields of one image stitched back together), bwdif on the images still combed only, then decimate (the
// duplicate image of each five-image cycle dropped): 23.976 whole images instead of 29.97 images rebuilt from
// one field. The whole images of a soft telecine (pulldown.h) in the same stream have no duplicate: they go
// around decimate, whose cycle ends before them.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "core/types.h"
#include "media/av_util.h"
#include "media/film_passages.h"

namespace kirari::media {

enum class FieldMode {
  Deinterlace,      // bwdif alone
  InverseTelecine,  // fieldmatch, bwdif on the combed images, decimate
  MatchFields,      // fieldmatch, bwdif on the combed images, without decimate: 2:2, progressive MBAFF
  FilmPassages,     // InverseTelecine or Deinterlace, passage by passage (film_passages.h)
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
  // A deinterlaced image, or nothing while the filters wait for the next ones.
  std::expected<FramePtr, Refusal> pull();
  // A jump: the graphs are thrown away, rebuilt at the next image.
  void reset();
  bool active() const;  // an interlaced image has passed since opening or the last jump

 private:
  struct Graph;
  struct Step;
  // An image in graph_, under inverse telecine: its instant in the file, which counts fields, and itself if
  // it is whole and has no duplicate.
  struct Source {
    std::int64_t pts_us = kNoPts;
    FramePtr whole;
  };
  struct Held {
    const std::uint8_t* pixels = nullptr;  // tells which image decimate returns
    std::int64_t source_us = kNoPts;
  };
  static std::span<const Step> steps_of(FieldMode mode);
  static std::expected<std::unique_ptr<Graph>, Refusal> build(const AVFrame& frame,
                                                              std::span<const Step> steps);

  std::expected<void, Refusal> feed_judged();  // the images of passages_ that are ready
  std::expected<void, Refusal> feed(FramePtr frame, FieldMode mode);
  std::expected<void, Refusal> collect();    // what graph_ returns, to ready_ or to decimate
  std::expected<void, Refusal> end_graph();  // everything graph_ retains comes out of it
  std::expected<void, Refusal> decimate(FramePtr frame, std::int64_t source_us);
  // Everything decimate retains comes out of it; next_us: when the image that follows is shown, if known.
  std::expected<void, Refusal> end_cycle(std::int64_t next_us);
  void place(FramePtr frame, std::int64_t source_us);

  std::unique_ptr<Graph> graph_;
  std::deque<Source> sources_;
  std::unique_ptr<Graph> decimate_;
  std::deque<FramePtr> ready_;
  FilmPassages passages_;  // FieldMode::FilmPassages
  FieldMode mode_ = FieldMode::Deinterlace;
  FieldMode graph_mode_ = FieldMode::Deinterlace;  // of graph_: never FilmPassages
  bool centred_ = false;
  bool active_ = false;
  bool after_repeat_ = false;                  // the last image repeats a field
  std::vector<Held> cycle_;                    // the images decimate holds
  std::optional<std::int64_t> dropped_us_;     // the source instant of the last one it dropped
  std::int64_t placed_ = 0;                    // film images since decimate_ was built
  std::optional<std::int64_t> offset_us_;      // source instant minus even one, since the last realignment
  std::optional<std::int64_t> last_whole_us_;  // the instant of the last image that went around decimate
  // centred_: offset_us_ of the last images, a cycle of the pulldown at most, and how many since a
  // realignment.
  std::array<std::int64_t, 4> offsets_us_{};
  std::size_t offsets_seen_ = 0;
};

}  // namespace kirari::media
