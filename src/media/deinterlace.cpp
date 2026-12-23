// Deinterlacing (deinterlace.h): the mode's libavfilter graph, rebuilt at each change of size or format, and
// its images brought back to microseconds.
#include "media/deinterlace.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>
#include <utility>

extern "C" {
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavutil/frame.h>
#include <libavutil/mathematics.h>
}

#include "media/log.h"
#include "media/pulldown.h"

namespace kirari::media {

namespace {

struct GraphFree {
  void operator()(AVFilterGraph* graph) const { avfilter_graph_free(&graph); }
};

std::unexpected<Refusal> refused(std::string_view what, int err) {
  return std::unexpected(Refusal{RefusalCode::DecodeFailed, std::format("bwdif: {} ({})", what, err)});
}

// The images of a cycle of the 2:3 pulldown, one of which decimate drops.
constexpr std::size_t kCycle = 5;

// How long n images last, at 23.976 and at 29.97 fps.
std::int64_t film_us(std::int64_t n) {
  return av_rescale(n, 1'001'000, 24);
}
std::int64_t video_us(std::int64_t n) {
  return av_rescale(n, 1'001'000, 30);
}

}  // namespace

// --- Graphs ---

struct Deinterlacer::Step {
  const char* filter;
  const char* args;
};

struct Deinterlacer::Graph {
  std::unique_ptr<AVFilterGraph, GraphFree> graph;
  AVFilterContext* source = nullptr;
  AVFilterContext* sink = nullptr;
  int width = 0;
  int height = 0;
  int format = -1;

  bool fits(const AVFrame& frame) const {
    return width == frame.width && height == frame.height && format == frame.format;
  }
  // nullptr: the end of the stream.
  std::expected<void, Refusal> add(AVFrame* frame) const {
    const int err = av_buffersrc_add_frame_flags(source, frame, AV_BUFFERSRC_FLAG_KEEP_REF);
    if (err < 0 && (frame != nullptr || err != AVERROR_EOF))
      return refused(frame != nullptr ? "image" : "end of stream", err);
    return {};
  }
  // An image, in microseconds; nothing while the filters wait for the next one.
  std::expected<FramePtr, Refusal> take() const {
    FramePtr out(av_frame_alloc());
    if (!out) return refused("image", AVERROR(ENOMEM));
    const int err = av_buffersink_get_frame(sink, out.get());
    if (err == AVERROR(EAGAIN) || err == AVERROR_EOF) return FramePtr();
    if (err < 0) return refused("output", err);
    // bwdif doubles the time base (one image per field possible), decimate changes it.
    const AVRational base = av_buffersink_get_time_base(sink);
    if (out->pts != AV_NOPTS_VALUE) out->pts = av_rescale_q(out->pts, base, kMicroseconds);
    if (out->duration > 0) out->duration = av_rescale_q(out->duration, base, kMicroseconds);
    out->best_effort_timestamp = out->pts;
    return out;
  }
};

// The mode's filters, between the source and the output. Without fieldmatch (an FFmpeg built without it),
// bwdif alone.
std::span<const Deinterlacer::Step> Deinterlacer::steps_of(FieldMode mode) {
  static constexpr std::array<Step, 2> kSteps{{{"fieldmatch", "order=auto:combmatch=full"},
                                               {"bwdif", "mode=send_frame:parity=auto:deint=interlaced"}}};
  if (mode == FieldMode::Deinterlace) return std::span(kSteps).last(1);
  if (avfilter_get_by_name("fieldmatch") != nullptr) return kSteps;
  make_logger()->warn("fieldmatch missing from FFmpeg: deinterlaced by bwdif alone");
  return std::span(kSteps).last(1);
}

std::expected<std::unique_ptr<Deinterlacer::Graph>, Refusal> Deinterlacer::build(
    const AVFrame& frame, std::span<const Step> steps) {
  auto fresh = std::make_unique<Graph>();
  fresh->graph.reset(avfilter_graph_alloc());
  if (!fresh->graph) return refused("graph", AVERROR(ENOMEM));
  fresh->width = frame.width;
  fresh->height = frame.height;
  fresh->format = frame.format;
  // decimate asks for a constant rate: that of telecine, 29.97.
  const std::string args = std::format(
      "video_size={}x{}:pix_fmt={}:time_base=1/1000000:pixel_aspect={}/{}:frame_rate=30000/1001", frame.width,
      frame.height, frame.format, frame.sample_aspect_ratio.num > 0 ? frame.sample_aspect_ratio.num : 1,
      frame.sample_aspect_ratio.den > 0 ? frame.sample_aspect_ratio.den : 1);
  if (const int err = avfilter_graph_create_filter(&fresh->source, avfilter_get_by_name("buffer"), "in",
                                                   args.c_str(), nullptr, fresh->graph.get());
      err < 0)
    return refused("source", err);
  AVFilterContext* previous = fresh->source;
  for (const Step& step : steps) {
    AVFilterContext* filter = nullptr;
    if (const int err = avfilter_graph_create_filter(&filter, avfilter_get_by_name(step.filter), step.filter,
                                                     step.args, nullptr, fresh->graph.get());
        err < 0)
      return refused(step.filter, err);
    if (const int err = avfilter_link(previous, 0, filter, 0); err < 0) return refused("link", err);
    previous = filter;
  }
  if (const int err = avfilter_graph_create_filter(&fresh->sink, avfilter_get_by_name("buffersink"), "out",
                                                   nullptr, nullptr, fresh->graph.get());
      err < 0)
    return refused("output", err);
  if (const int err = avfilter_link(previous, 0, fresh->sink, 0); err < 0) return refused("link", err);
  if (const int err = avfilter_graph_config(fresh->graph.get(), nullptr); err < 0)
    return refused("graph", err);
  return fresh;
}

// --- Images in and out ---

Deinterlacer::Deinterlacer(FieldMode mode, bool centred)
    : mode_(mode), graph_mode_(mode), centred_(centred) {}
Deinterlacer::~Deinterlacer() = default;
Deinterlacer::Deinterlacer(Deinterlacer&&) noexcept = default;
Deinterlacer& Deinterlacer::operator=(Deinterlacer&&) noexcept = default;

std::expected<void, Refusal> Deinterlacer::push(FramePtr frame) {
  if ((frame->flags & AV_FRAME_FLAG_INTERLACED) != 0) active_ = true;
  if (mode_ != FieldMode::FilmPassages) return feed(std::move(frame), mode_);
  passages_.push(std::move(frame));
  return feed_judged();
}

std::expected<void, Refusal> Deinterlacer::feed_judged() {
  while (auto judged = passages_.pull()) {
    const FieldMode mode = judged->film ? FieldMode::InverseTelecine : FieldMode::Deinterlace;
    if (auto fed = feed(std::move(judged->frame), mode); !fed) return fed;
  }
  return {};
}

std::expected<void, Refusal> Deinterlacer::feed(FramePtr frame, FieldMode mode) {
  // Size, format or passage changed: the retained images come out first, then the graph is rebuilt.
  if (graph_ && (mode != graph_mode_ || !graph_->fits(*frame))) {
    if (auto ended = end_graph(); !ended) return ended;
    graph_.reset();
    last_whole_us_.reset();
  }
  if (!graph_) {
    auto built = build(*frame, steps_of(mode));
    if (!built) return std::unexpected(std::move(built.error()));
    graph_ = std::move(*built);
    graph_mode_ = mode;
  }
  // The timestamp FFmpeg guessed (pts absent from an AVI or an MPEG-PS) goes through the graph.
  if (mode != FieldMode::InverseTelecine) {
    if (frame->best_effort_timestamp != AV_NOPTS_VALUE) frame->pts = frame->best_effort_timestamp;
    if (auto added = graph_->add(frame.get()); !added) return added;
    return collect();
  }
  // Here it counts fields: pts holds it when the image is shown at another instant (PulldownClock).
  if (frame->pts == AV_NOPTS_VALUE) frame->pts = frame->best_effort_timestamp;
  if (frame->best_effort_timestamp == AV_NOPTS_VALUE) frame->best_effort_timestamp = frame->pts;
  // One image in two of a soft telecine repeats a field; the one after it, whole too, belongs with it.
  const bool repeats = repeats_field(*frame);
  const bool whole = repeats || (after_repeat_ && (frame->flags & AV_FRAME_FLAG_INTERLACED) == 0);
  after_repeat_ = repeats;
  FramePtr seen(av_frame_clone(frame.get()));
  if (!seen) return refused("image", AVERROR(ENOMEM));
  seen->repeat_pict = 0;  // bwdif would leave its neighbours combed
  // It goes through the graph all the same: the images next to it look for their fields there.
  sources_.push_back({.pts_us = frame->pts, .whole = whole ? std::move(frame) : FramePtr()});
  if (auto added = graph_->add(seen.get()); !added) return added;
  return collect();
}

std::expected<void, Refusal> Deinterlacer::collect() {
  while (true) {
    auto out = graph_->take();
    if (!out) return std::unexpected(std::move(out.error()));
    if (!*out) return {};
    if (graph_mode_ != FieldMode::InverseTelecine || sources_.empty()) {
      ready_.push_back(std::move(*out));
      continue;
    }
    Source source = std::move(sources_.front());
    sources_.pop_front();
    if (!source.whole) {
      if (auto decimated = decimate(std::move(*out), source.pts_us); !decimated) return decimated;
      continue;
    }
    if (auto ended = end_cycle(source.whole->best_effort_timestamp); !ended) return ended;
    last_whole_us_ = source.whole->best_effort_timestamp;
    ready_.push_back(std::move(source.whole));
  }
}

std::expected<void, Refusal> Deinterlacer::end_graph() {
  if (!graph_) return {};
  if (auto ended = graph_->add(nullptr); !ended) return ended;
  if (auto collected = collect(); !collected) return collected;
  sources_.clear();
  after_repeat_ = false;
  return end_cycle(kNoPts);
}

std::expected<void, Refusal> Deinterlacer::flush() {
  passages_.end();
  if (auto fed = feed_judged(); !fed) return fed;
  return end_graph();
}

std::expected<FramePtr, Refusal> Deinterlacer::pull() {
  if (ready_.empty()) return FramePtr();
  FramePtr front = std::move(ready_.front());
  ready_.pop_front();
  return front;
}

void Deinterlacer::reset() {
  *this = Deinterlacer(mode_, centred_);
}

bool Deinterlacer::active() const {
  return active_;
}

// --- Five images to four ---

std::expected<void, Refusal> Deinterlacer::decimate(FramePtr frame, std::int64_t source_us) {
  static constexpr std::array<Step, 1> kDecimate{{{"decimate", ""}}};
  if (!decimate_) {
    if (avfilter_get_by_name("decimate") == nullptr) {
      ready_.push_back(std::move(frame));
      return {};
    }
    auto built = build(*frame, kDecimate);
    if (!built) return std::unexpected(std::move(built.error()));
    decimate_ = std::move(*built);
    // The film goes on at its pace after a whole image.
    if (last_whole_us_ && !centred_) offset_us_ = add_saturated(*last_whole_us_, film_us(1));
  }
  cycle_.push_back({.pixels = frame->data[0], .source_us = source_us});
  if (auto added = decimate_->add(frame.get()); !added) return added;
  if (cycle_.size() < kCycle) return {};
  // The images themselves come out, but one, with rewritten timestamps: those of the file count.
  std::size_t next = 0;
  while (true) {
    auto out = decimate_->take();
    if (!out) return std::unexpected(std::move(out.error()));
    if (!*out) break;
    while (next < cycle_.size() && cycle_[next].pixels != (*out)->data[0])
      dropped_us_ = cycle_[next++].source_us;
    if (next == cycle_.size()) return refused("decimate", AVERROR_BUG);
    place(std::move(*out), cycle_[next++].source_us);
  }
  if (next < cycle_.size()) dropped_us_ = cycle_[next].source_us;
  cycle_.clear();
  return {};
}

// decimate drops nothing from a cycle cut short: the duplicate, if it is there, is where the previous cycles
// had it. Without one before, all the images stay, at the source's instants.
std::expected<void, Refusal> Deinterlacer::end_cycle(std::int64_t next_us) {
  if (!decimate_) return {};
  if (auto ended = decimate_->add(nullptr); !ended) return ended;
  for (std::size_t i = 0; i < cycle_.size(); ++i) {
    auto out = decimate_->take();
    if (!out) return std::unexpected(std::move(out.error()));
    if (!*out) break;
    const std::int64_t from_us = cycle_[i].source_us;
    if (dropped_us_) {
      if (time_distance(add_saturated(*dropped_us_, video_us(kCycle)), from_us) >
          static_cast<std::uint64_t>(video_us(1) / 2))
        place(std::move(*out), from_us);
      continue;
    }
    const std::int64_t to_us = i + 1 < cycle_.size() ? cycle_[i + 1].source_us : next_us;
    const bool follows = from_us != kNoPts && to_us > from_us &&
                         time_distance(from_us, to_us) < static_cast<std::uint64_t>(video_us(2));
    (*out)->pts = (*out)->best_effort_timestamp = from_us;
    (*out)->duration = follows ? to_us - from_us : video_us(1);
    ready_.push_back(std::move(*out));
  }
  decimate_.reset();
  cycle_.clear();
  dropped_us_.reset();
  offset_us_.reset();
  offsets_seen_ = 0;
  placed_ = 0;
  return {};
}

// The images kept are spaced evenly (in a 3:2 cycle, the source's instant is up to 33 ms off), and realigned
// on the source's instant as soon as they drift apart by more than one image, and at the first image: a gap
// in the source (lost TS packets, concatenated VOBs) would vanish, and a portion already at 23.976 would
// shrink by a fifth, the image running ahead of the sound. The place of the first image in the cycle thus
// shifts all the following ones, by up to 25 ms from one start to another; centred_, they follow the mean of
// a whole cycle, the same from any start.
void Deinterlacer::place(FramePtr frame, std::int64_t source_us) {
  const std::int64_t even_us = film_us(placed_++);
  if (source_us != AV_NOPTS_VALUE) {
    const std::int64_t offset_us = add_saturated(source_us, -even_us);
    if (!offset_us_ || time_distance(offset_us, *offset_us_) > static_cast<std::uint64_t>(film_us(1))) {
      offset_us_ = offset_us;
      offsets_seen_ = 0;
    }
    if (centred_) {
      offsets_us_.at(offsets_seen_++ % offsets_us_.size()) = offset_us;
      const std::size_t known = std::min(offsets_seen_, offsets_us_.size());
      std::int64_t drift_us = 0;  // from the last offset: a sum of instants could overflow
      for (std::size_t i = 0; i < known; ++i) drift_us += offsets_us_.at(i) - *offset_us_;
      offset_us_ = *offset_us_ + drift_us / static_cast<std::int64_t>(known);
    }
  }
  frame->pts = offset_us_ ? add_saturated(even_us, *offset_us_) : AV_NOPTS_VALUE;
  frame->best_effort_timestamp = frame->pts;
  frame->duration = film_us(1);
  ready_.push_back(std::move(frame));
}

}  // namespace kirari::media
