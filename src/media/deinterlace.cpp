// Deinterlacing (deinterlace.h): the mode's libavfilter graph, rebuilt at each change of size or format, and
// its images brought back to microseconds.
#include "media/deinterlace.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

extern "C" {
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
#include <libavutil/mathematics.h>
#include <libavutil/pixdesc.h>
}

#include "media/log.h"

namespace kirari::media {

namespace {

struct GraphFree {
  void operator()(AVFilterGraph* graph) const { avfilter_graph_free(&graph); }
};

std::unexpected<Refusal> refused(std::string_view what, int err) {
  return std::unexpected(Refusal{RefusalCode::DecodeFailed, std::format("bwdif: {} ({})", what, err)});
}

struct Step {
  const char* filter;
  const char* args;
};

constexpr Step kBwdif{"bwdif", "mode=send_frame:parity=auto:deint=interlaced"};

// The mode's filters, between the source and the output. Without fieldmatch or decimate (an FFmpeg built
// without them), telecine falls back to bwdif alone.
std::vector<Step> steps_of(FieldMode mode) {
  if (mode == FieldMode::InverseTelecine) {
    if (avfilter_get_by_name("fieldmatch") != nullptr && avfilter_get_by_name("decimate") != nullptr)
      return {{"fieldmatch", "order=auto:combmatch=full"}, kBwdif, {"decimate", ""}};
    make_logger()->warn("fieldmatch or decimate missing from FFmpeg: telecine deinterlaced by bwdif alone");
  }
  if (mode == FieldMode::MatchFields) {
    if (avfilter_get_by_name("fieldmatch") != nullptr)
      return {{"fieldmatch", "order=auto:combmatch=full"}, kBwdif};
    make_logger()->warn("fieldmatch missing from FFmpeg: same-instant fields deinterlaced by bwdif alone");
  }
  return {kBwdif};
}

}  // namespace

struct Deinterlacer::Graph {
  std::unique_ptr<AVFilterGraph, GraphFree> graph;
  AVFilterContext* source = nullptr;
  AVFilterContext* sink = nullptr;
  int width = 0;
  int height = 0;
  int format = -1;
};

Deinterlacer::Deinterlacer(FieldMode mode) : mode_(mode) {}
Deinterlacer::~Deinterlacer() = default;
Deinterlacer::Deinterlacer(Deinterlacer&&) noexcept = default;
Deinterlacer& Deinterlacer::operator=(Deinterlacer&&) noexcept = default;

std::expected<void, Refusal> Deinterlacer::rebuild(const AVFrame& frame) {
  auto fresh = std::make_unique<Graph>();
  fresh->graph.reset(avfilter_graph_alloc());
  if (!fresh->graph) return refused("graph", AVERROR(ENOMEM));
  fresh->width = frame.width;
  fresh->height = frame.height;
  fresh->format = frame.format;
  // decimate asks for a constant rate: that of telecine, 29.97.
  const std::string args = std::format("video_size={}x{}:pix_fmt={}:time_base=1/1000000:pixel_aspect={}/{}{}",
                                       frame.width, frame.height, frame.format,
                                       frame.sample_aspect_ratio.num > 0 ? frame.sample_aspect_ratio.num : 1,
                                       frame.sample_aspect_ratio.den > 0 ? frame.sample_aspect_ratio.den : 1,
                                       mode_ == FieldMode::InverseTelecine ? ":frame_rate=30000/1001" : "");
  if (const int err = avfilter_graph_create_filter(&fresh->source, avfilter_get_by_name("buffer"), "in",
                                                   args.c_str(), nullptr, fresh->graph.get());
      err < 0)
    return refused("source", err);
  // fieldmatch matches in 8 bits only. Beyond, it matches on an 8-bit copy and takes the fields from the
  // source (ppsrc): a 10-bit 1080i keeps its depth instead of a silent conversion to 8 bits.
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame.format));
  const bool deep = desc != nullptr && desc->comp[0].depth > 8 && avfilter_get_by_name("split") != nullptr &&
                    avfilter_get_by_name("scale") != nullptr;
  AVFilterContext* previous = fresh->source;
  for (const Step& step : steps_of(mode_)) {
    const bool clean_source = deep && std::string_view(step.filter) == "fieldmatch";
    const std::string filter_args = clean_source ? std::format("{}:ppsrc=1", step.args) : step.args;
    AVFilterContext* filter = nullptr;
    if (const int err = avfilter_graph_create_filter(&filter, avfilter_get_by_name(step.filter), step.filter,
                                                     filter_args.c_str(), nullptr, fresh->graph.get());
        err < 0)
      return refused(step.filter, err);
    if (clean_source) {
      // split gives both outputs its input's format: the 8-bit copy comes from a scale of its own, the
      // second input is the source.
      AVFilterContext* split = nullptr;
      AVFilterContext* copy = nullptr;
      if (const int err = avfilter_graph_create_filter(&split, avfilter_get_by_name("split"), "split", "2",
                                                       nullptr, fresh->graph.get());
          err < 0)
        return refused("split", err);
      if (const int err = avfilter_graph_create_filter(&copy, avfilter_get_by_name("scale"), "match_copy", "",
                                                       nullptr, fresh->graph.get());
          err < 0)
        return refused("scale", err);
      if (const int err = avfilter_link(previous, 0, split, 0); err < 0) return refused("link", err);
      if (const int err = avfilter_link(split, 0, copy, 0); err < 0) return refused("link", err);
      if (const int err = avfilter_link(copy, 0, filter, 0); err < 0) return refused("link", err);
      if (const int err = avfilter_link(split, 1, filter, 1); err < 0) return refused("link", err);
    } else if (const int err = avfilter_link(previous, 0, filter, 0); err < 0) {
      return refused("link", err);
    }
    previous = filter;
  }
  if (const int err = avfilter_graph_create_filter(&fresh->sink, avfilter_get_by_name("buffersink"), "out",
                                                   nullptr, nullptr, fresh->graph.get());
      err < 0)
    return refused("output", err);
  if (const int err = avfilter_link(previous, 0, fresh->sink, 0); err < 0) return refused("link", err);
  if (const int err = avfilter_graph_config(fresh->graph.get(), nullptr); err < 0)
    return refused("graph", err);
  graph_ = std::move(fresh);
  return {};
}

std::expected<void, Refusal> Deinterlacer::push(FramePtr frame) {
  if ((frame->flags & AV_FRAME_FLAG_INTERLACED) != 0) active_ = true;
  // The timestamp FFmpeg guessed (pts absent from an AVI or an MPEG-PS) goes through the graph.
  if (frame->best_effort_timestamp != AV_NOPTS_VALUE) frame->pts = frame->best_effort_timestamp;
  // decimate rewrites the timestamps; the source's travels beside the image (its properties go through
  // fieldmatch, bwdif and decimate), for take() to resynchronize on it.
  if (mode_ == FieldMode::InverseTelecine) {
    av_buffer_unref(&frame->opaque_ref);
    if (frame->pts != AV_NOPTS_VALUE) {
      frame->opaque_ref = av_buffer_alloc(sizeof(std::int64_t));
      if (frame->opaque_ref == nullptr) return refused("image", AVERROR(ENOMEM));
      std::memcpy(frame->opaque_ref->data, &frame->pts, sizeof(std::int64_t));
    }
  }
  if (!graph_ || graph_->width != frame->width || graph_->height != frame->height ||
      graph_->format != frame->format) {
    if (graph_) {
      // Size or format changed: the retained images come out first, then the graph is rebuilt.
      if (auto flushed = flush(); !flushed) return flushed;
      while (true) {
        auto held = take();
        if (!held) return std::unexpected(held.error());
        if (!*held) break;
        drained_.push_back(std::move(*held));
      }
    }
    if (auto built = rebuild(*frame); !built) return built;
    offset_us_.reset();  // a new decimate starts its own numbering
  }
  if (const int err = av_buffersrc_add_frame_flags(graph_->source, frame.get(), AV_BUFFERSRC_FLAG_KEEP_REF);
      err < 0)
    return refused("image", err);
  return {};
}

std::expected<void, Refusal> Deinterlacer::flush() {
  if (!graph_) return {};
  if (const int err = av_buffersrc_add_frame_flags(graph_->source, nullptr, 0); err < 0 && err != AVERROR_EOF)
    return refused("end of stream", err);
  return {};
}

std::expected<FramePtr, Refusal> Deinterlacer::take() {
  if (!graph_) return FramePtr();
  FramePtr out(av_frame_alloc());
  if (!out) return refused("image", AVERROR(ENOMEM));
  const int err = av_buffersink_get_frame(graph_->sink, out.get());
  if (err == AVERROR(EAGAIN) || err == AVERROR_EOF) return FramePtr();
  if (err < 0) return refused("output", err);
  // bwdif doubles the time base (one image per field possible), decimate changes it: back to microseconds.
  const AVRational base = av_buffersink_get_time_base(graph_->sink);
  if (out->pts != AV_NOPTS_VALUE) out->pts = av_rescale_q(out->pts, base, kMicroseconds);
  if (mode_ == FieldMode::InverseTelecine) {
    // decimate keeps the duration of an image at 29.97: the output's comes from its rate.
    const AVRational rate = av_buffersink_get_frame_rate(graph_->sink);
    out->duration = rate.num > 0 ? av_rescale(1'000'000, rate.den, rate.num) : 0;
    resync(*out);
  } else if (out->duration > 0) {
    out->duration = av_rescale_q(out->duration, base, kMicroseconds);
  }
  out->best_effort_timestamp = out->pts;
  return out;
}

// decimate numbers its images first pts + n × 1001/24000: a gap in the source (lost TS packets, concatenated
// VOBs) would vanish, and a portion already at 23.976 would shrink by a fifth, the image running ahead of the
// sound. Its even spacing is kept (in a 3:2 cycle, a kept image's source instant is up to 33 ms off it), and
// realigned on the source's instant as soon as they drift apart by more than one image, and at the first
// image (decimate rounds it to its grid).
void Deinterlacer::resync(AVFrame& out) {
  std::int64_t source = AV_NOPTS_VALUE;
  if (out.opaque_ref != nullptr && out.opaque_ref->size == sizeof(std::int64_t))
    std::memcpy(&source, out.opaque_ref->data, sizeof(std::int64_t));
  av_buffer_unref(&out.opaque_ref);
  if (out.pts == AV_NOPTS_VALUE || source == AV_NOPTS_VALUE ||
      time_distance(source, out.pts) > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
    return;
  const std::int64_t image = std::max<std::int64_t>(out.duration, 1);
  if (!offset_us_ ||
      time_distance(add_saturated(out.pts, *offset_us_), source) > static_cast<std::uint64_t>(image))
    offset_us_ = source - out.pts;
  out.pts = add_saturated(out.pts, *offset_us_);
}

std::expected<FramePtr, Refusal> Deinterlacer::pull() {
  if (!drained_.empty()) {
    FramePtr front = std::move(drained_.front());
    drained_.pop_front();
    return front;
  }
  return take();
}

void Deinterlacer::reset() {
  graph_.reset();
  offset_us_.reset();
  drained_.clear();
  active_ = false;
}

bool Deinterlacer::active() const {
  return active_;
}

}  // namespace kirari::media
