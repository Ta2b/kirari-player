// Seek bar thumbnails (keyframe_preview.h): a keyframe decoded in software, reduced by averaging 4 × 4 points
// per pixel, converted to sRGB by the source's matrix (BT.601 or BT.709).
#include "media/keyframe_preview.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <stop_token>
#include <utility>

#include "core/thread_role.h"
#include "media/demuxer.h"
#include "media/video_decoder.h"
#include "media/yuv_sample.h"

namespace kirari::media {

// --- Decoding a keyframe ---

std::optional<DecodedFrame> keyframe_at(Demuxer& demuxer, VideoDecoder& decoder, int track,
                                        std::int64_t target_us, const std::stop_token& stop) {
  if (!demuxer.seek(target_us, track, SeekTarget::NearestKeyframe)) return std::nullopt;
  decoder.flush();
  bool ended = false;  // end of stream sent: no more packets, the decoder returns what it holds
  for (int packets = 0; packets < 400; ++packets) {
    if (stop.stop_requested()) return std::nullopt;
    auto received = decoder.receive();
    if (!received) return std::nullopt;
    if (*received) return std::move(*received);
    if (decoder.drained()) return std::nullopt;
    if (ended) continue;
    auto packet = demuxer.read();
    if (!packet) return std::nullopt;
    if (!*packet) {
      if (!decoder.send_end()) return std::nullopt;
      ended = true;
    } else if ((*packet)->track == track) {
      if (!decoder.send(**packet)) return std::nullopt;
      // Once the keyframe is sent, the end of stream makes it come out right away: otherwise the decoder
      // would hold it until the next image, and B-frame reordering adds packets (3.5 to 4 times longer, seven
      // packets decoded instead of one). The next call's flush() resumes after this end.
      if ((*packet)->keyframe) {
        if (!decoder.send_end()) return std::nullopt;
        ended = true;
      }
    }
  }
  return std::nullopt;
}

// --- Reduction and color ---

namespace {

constexpr int kTaps = 4;  // points averaged per pixel, on each axis

std::uint8_t to_byte(double value) {
  return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 255.0)));
}

}  // namespace

std::expected<PreviewImage, Refusal> preview_of(const DecodedFrame& frame, int width, double pixel_aspect) {
  if (yuv::is_hdr(frame.color)) return refuse(RefusalCode::FormatUnsupported, "HDR video: no sRGB thumbnail");
  const std::optional<yuv::Layout> layout = yuv::layout_of(frame.format);
  if (!layout) return refuse(RefusalCode::FormatUnsupported, "pixel format not supported for a thumbnail");
  if (frame.data == nullptr || frame.data->memory() != FrameMemory::Host)
    return refuse(RefusalCode::FormatUnsupported, "decoded frame outside host memory");
  if (frame.width < 2 || frame.height < 2 || width < 2)
    return refuse(RefusalCode::FormatUnsupported, "frame too small for a thumbnail");

  // A pixel shape outside any real source (0 for unknown, a forged SAR) counts as square.
  constexpr double kMinAspect = 0.25, kMaxAspect = 4.0;
  if (!std::isfinite(pixel_aspect) || pixel_aspect < kMinAspect || pixel_aspect > kMaxAspect)
    pixel_aspect = 1.0;
  const double shown_width = frame.width * pixel_aspect;
  PreviewImage out;
  out.width = std::min(width, frame.width);
  out.height = std::max(
      2,
      static_cast<int>(std::lround(static_cast<double>(frame.height) * out.width / shown_width / 2.0)) * 2);
  out.pts_us = frame.pts_us;
  out.rgba.resize(static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height) * 4U);

  const bool bt709 = frame.color.matrix != ColorMatrix::Bt601;
  const double kr = bt709 ? 0.2126 : 0.299;
  const double kb = bt709 ? 0.0722 : 0.114;
  const double kg = 1.0 - kr - kb;
  const bool full = frame.color.range == ColorRange::Full;
  const double scale = std::ldexp(1.0, layout->bits - 8);
  const double y_off = full ? 0.0 : 16.0 * scale;
  const double y_gain = 255.0 / ((full ? 255.0 : 219.0) * scale);
  const double c_gain = 255.0 / ((full ? 255.0 : 224.0) * scale);
  const double c_mid = 128.0 * scale;

  const auto luma = frame.data->host_plane(0);
  const std::size_t luma_stride = frame.data->host_stride(0);
  const auto plane_u = frame.data->host_plane(1);
  const std::size_t u_stride = frame.data->host_stride(1);
  const auto plane_v = layout->semi_planar ? plane_u : frame.data->host_plane(2);
  const std::size_t v_stride = layout->semi_planar ? u_stride : frame.data->host_stride(2);
  const int channels = layout->semi_planar ? 2 : 1;

  const double step_x = static_cast<double>(frame.width) / out.width;
  const double step_y = static_cast<double>(frame.height) / out.height;
  std::size_t at = 0;
  for (int oy = 0; oy < out.height; ++oy) {
    for (int ox = 0; ox < out.width; ++ox) {
      double y = 0.0, u = 0.0, v = 0.0;
      for (int ty = 0; ty < kTaps; ++ty) {
        const int sy = std::min(frame.height - 1, static_cast<int>((oy + (ty + 0.5) / kTaps) * step_y));
        for (int tx = 0; tx < kTaps; ++tx) {
          const int sx = std::min(frame.width - 1, static_cast<int>((ox + (tx + 0.5) / kTaps) * step_x));
          y += yuv::sample(luma, luma_stride, sx, sy, *layout);
          u += yuv::sample(plane_u, u_stride, sx / 2, sy / 2, *layout, 0, channels);
          v += yuv::sample(plane_v, v_stride, sx / 2, sy / 2, *layout, layout->semi_planar ? 1 : 0, channels);
        }
      }
      constexpr double kCount = kTaps * kTaps;
      const double yy = (y / kCount - y_off) * y_gain;
      const double cb = (u / kCount - c_mid) * c_gain;
      const double cr = (v / kCount - c_mid) * c_gain;
      const double r = yy + 2.0 * (1.0 - kr) * cr;
      const double b = yy + 2.0 * (1.0 - kb) * cb;
      const double g = (yy - kr * r - kb * b) / kg;
      out.rgba[at++] = to_byte(r);
      out.rgba[at++] = to_byte(g);
      out.rgba[at++] = to_byte(b);
      out.rgba[at++] = 255;
    }
  }
  return out;
}

// --- Thumbnail reader ---

struct KeyframePreview::State {
  Demuxer demuxer;
  VideoDecoder decoder;
  int track = -1;
  int width = 0;
  double pixel_aspect = 1.0;  // the track's SAR
  std::stop_token stop;
  // A stop cuts a read in progress (a retry lasts up to 20 s), not only the opening.
  std::unique_ptr<std::stop_callback<std::function<void()>>> on_stop;
};

KeyframePreview::KeyframePreview(std::unique_ptr<State> state) : state_(std::move(state)) {}
KeyframePreview::KeyframePreview(KeyframePreview&&) noexcept = default;
KeyframePreview& KeyframePreview::operator=(KeyframePreview&&) noexcept = default;
KeyframePreview::~KeyframePreview() = default;

std::expected<KeyframePreview, Refusal> KeyframePreview::open(const std::filesystem::path& file, int width,
                                                              std::stop_token stop) {
  auto demuxer = Demuxer::open(file, {.attachments = false}, stop);
  if (!demuxer) return std::unexpected(std::move(demuxer.error()));
  const TrackInfo* video = nullptr;
  for (const TrackInfo& track : demuxer->tracks())
    if (track.kind == TrackKind::Video && !track.attached_picture) {
      video = &track;
      break;
    }
  if (video == nullptr) return refuse(RefusalCode::TrackUnavailable, "no video track in this file");
  if (const auto color = track_color(*video); color && yuv::is_hdr(*color))
    return refuse(RefusalCode::FormatUnsupported, "HDR video: no sRGB thumbnail");
  const int track = video->index;
  const std::array<int, 1> keep{track};
  if (auto ok = demuxer->keep_only(keep); !ok) return std::unexpected(std::move(ok.error()));
  // A single thread, in the background: a thumbnail never takes more than one core, even during a fast hover,
  // and comes after playback (core/thread_role.h). A 1080p keyframe stays under ten or so ms.
  set_thread_role(ThreadRole::Awaited);
  auto decoder = VideoDecoder::open(*video, DecoderOptions{.attempts = {HwApi::Software}, .threads = 1});
  if (!decoder) return std::unexpected(std::move(decoder.error()));
  const Rational sar = video->sample_aspect;
  auto state = std::make_unique<State>(
      State{.demuxer = std::move(*demuxer),
            .decoder = std::move(*decoder),
            .track = track,
            .width = width,
            .pixel_aspect = sar.num > 0 && sar.den > 0 ? static_cast<double>(sar.num) / sar.den : 1.0,
            .stop = std::move(stop)});
  Demuxer* reader = &state->demuxer;
  state->on_stop = std::make_unique<std::stop_callback<std::function<void()>>>(
      state->stop, std::function<void()>([reader] { reader->interrupt(); }));
  return KeyframePreview(std::move(state));
}

std::int64_t KeyframePreview::duration_us() const {
  return std::max<std::int64_t>(state_->demuxer.duration_us(), 0);
}

std::expected<PreviewImage, Refusal> KeyframePreview::at(std::int64_t target_us) {
  const std::optional<DecodedFrame> frame = keyframe_at(state_->demuxer, state_->decoder, state_->track,
                                                        std::max<std::int64_t>(target_us, 0), state_->stop);
  if (!frame) return refuse(RefusalCode::DecodeFailed, "unreadable keyframe");
  return preview_of(*frame, state_->width, state_->pixel_aspect);
}

}  // namespace kirari::media
