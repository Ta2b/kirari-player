// Measurement of the encoded black bars (black_bars.h).
#include "media/black_bars.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stop_token>
#include <utility>

#include "media/demuxer.h"
#include "media/keyframe_preview.h"
#include "media/log.h"
#include "media/selection.h"
#include "media/video_decoder.h"
#include "media/yuv_sample.h"

namespace kirari::media {
namespace {

// Above black by more than this, in 8-bit luma codes, a point belongs to the picture: ffmpeg's cropdetect
// takes the same limit (24, for a black at 16). The encoder's noise in a bar stays under it.
constexpr int kAboveBlack = 8;
// One point in 200 may pass it in a line that is still a bar: the ringing of a bright edge next to it.
constexpr int kStrayShare = 200;
// A line is read one point in kStep.
constexpr int kStep = 4;

constexpr int kKeyframes = 24;
// A bar thinner than 1 % of the side is not worth a crop, and a picture smaller than half of it is a doubt.
constexpr double kThinnest = 0.01;
constexpr double kLeastKept = 0.5;
// Frames that must reach the edges found, to within kThinnest: the edges of real bars are the same in every
// scene, those of a dark one are not.
constexpr std::size_t kLeastFrames = 4;
constexpr std::size_t kLeastShare = 4;  // one frame in four

// The bars before and after the picture along one axis; `black(i)`: line i holds nothing but black.
template <class Black>
std::optional<std::pair<int, int>> edges(int length, const Black& black) {
  int first = 0;
  while (first < length && black(first)) ++first;
  if (first == length) return std::nullopt;
  int last = length - 1;
  while (last > first && black(last)) --last;
  return std::pair{first, length - 1 - last};
}

// The bar both sides share, in lines; 0 without a clear answer. The two bars of a picture are equal: a logo
// or a subtitle burnt into one of them keeps both.
int common_bar(std::span<const FrameBars> seen, int length, int FrameBars::* before, int FrameBars::* after) {
  int bar = length;
  for (const FrameBars& bars : seen) bar = std::min({bar, bars.*before, bars.*after});
  const double thinnest = length * kThinnest;
  if (bar < thinnest || length - 2 * bar < length * kLeastKept) return 0;
  const auto reached = std::ranges::count_if(
      seen, [&](const FrameBars& bars) { return std::max(bars.*before, bars.*after) <= bar + thinnest; });
  if (std::cmp_less(reached, std::max(kLeastFrames, seen.size() / kLeastShare))) return 0;
  return bar;
}

// The first line of the picture is mixed with the bar, by the encoder then by the upscaler: it goes with it.
double share_of(int bar, int length) {
  return bar == 0 ? 0.0 : static_cast<double>(bar + 1) / length;
}

}  // namespace

// --- One frame ---

std::optional<FrameBars> bars_of(const DecodedFrame& frame) {
  const std::optional<yuv::Layout> layout = yuv::layout_of(frame.format);
  if (!layout || frame.data == nullptr || frame.data->memory() != FrameMemory::Host) return std::nullopt;
  if (frame.width < kStep || frame.height < kStep) return std::nullopt;
  const auto luma = frame.data->host_plane(0);
  const std::size_t stride = frame.data->host_stride(0);
  const int black = frame.color.range == ColorRange::Full ? 0 : 16;
  const int limit = (black + kAboveBlack) << (layout->bits - 8);
  const auto all_black = [&](int length, const auto& at) {
    int bright = 0;
    const int allowed = length / kStep / kStrayShare;
    for (int i = kStep / 2; i < length; i += kStep)
      if (at(i) > limit && ++bright > allowed) return false;
    return true;
  };
  const auto rows = edges(frame.height, [&](int y) {
    return all_black(frame.width, [&](int x) { return yuv::sample(luma, stride, x, y, *layout); });
  });
  const auto columns = edges(frame.width, [&](int x) {
    return all_black(frame.height, [&](int y) { return yuv::sample(luma, stride, x, y, *layout); });
  });
  if (!rows || !columns) return std::nullopt;
  return FrameBars{
      .top = rows->first, .bottom = rows->second, .left = columns->first, .right = columns->second};
}

// --- The whole video ---

void BarMeter::add(const FrameBars& bars, int width, int height) {
  resized_ = resized_ || (!seen_.empty() && (width != width_ || height != height_));
  width_ = width;
  height_ = height;
  seen_.push_back(bars);
}

ShownArea BarMeter::area() const {
  if (resized_ || seen_.empty()) return {};
  const double x = share_of(common_bar(seen_, width_, &FrameBars::left, &FrameBars::right), width_);
  const double y = share_of(common_bar(seen_, height_, &FrameBars::top, &FrameBars::bottom), height_);
  return {.left = x, .top = y, .right = 1.0 - x, .bottom = 1.0 - y};
}

std::expected<ShownArea, Refusal> measure_black_bars(const std::filesystem::path& file,
                                                     const std::stop_token& stop) {
  auto demuxer = Demuxer::open(file, {.attachments = false}, stop);
  if (!demuxer) return std::unexpected(std::move(demuxer.error()));
  const std::optional<int> played = played_video(demuxer->tracks());
  if (!played) return std::unexpected(Refusal{RefusalCode::TrackUnavailable, "no video track in this file"});
  const std::array<int, 1> keep{*played};
  if (auto ok = demuxer->keep_only(keep); !ok) return std::unexpected(std::move(ok.error()));
  auto decoder = VideoDecoder::open(*demuxer->track(*played),
                                    DecoderOptions{.attempts = {HwApi::Software}, .threads = 1});
  if (!decoder) return std::unexpected(std::move(decoder.error()));
  // A stop also cuts a read in progress, which retries for up to 20 s on a hesitating share.
  const std::stop_callback on_stop(stop, [&reader = *demuxer] { reader.interrupt(); });
  BarMeter meter;
  const std::int64_t duration_us = std::max<std::int64_t>(demuxer->duration_us(), 0);
  for (int i = 0; i < kKeyframes; ++i) {
    const std::int64_t at_us = duration_us / kKeyframes * i + duration_us / kKeyframes / 2;
    const auto frame = keyframe_at(*demuxer, *decoder, *played, at_us, stop);
    if (stop.stop_requested())
      return std::unexpected(Refusal{RefusalCode::Cancelled, "black bars: measurement stopped"});
    if (!frame) continue;
    if (const auto bars = bars_of(*frame)) meter.add(*bars, frame->width, frame->height);
  }
  const ShownArea area = meter.area();
  make_logger()->info("track {}: black bars measured over {} keyframes: picture kept {:.1f} % x {:.1f} %",
                      *played, meter.frames(), area.width() * 100.0, area.height() * 100.0);
  return area;
}

}  // namespace kirari::media
