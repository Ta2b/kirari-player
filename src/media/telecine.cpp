// Measurement of telecine and field alignment (telecine.h): a few seconds decoded in software around the
// first quarter of the file, each image compared with the previous one field by field.
#include "media/telecine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <tuple>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/dict.h>
#include <libavutil/frame.h>
#include <libavutil/pixdesc.h>
}

#include "av/input_whitelist.h"
#include "media/av_util.h"
#include "media/log.h"
#include "media/video_decoder.h"

namespace kirari::media {
namespace {

// One line out of kRowStep of each parity, one column out of kColumnStep: enough to measure a field without
// reading it whole.
constexpr int kRowStep = 8;
constexpr int kColumnStep = 4;
// In 8-bit units: below a mean difference of kMoving, nothing moved; a field is "repeated" if it differs by
// at most kRepeatShare from the other. No absolute threshold: after an MPEG-2 encoder, a repeated field still
// differs by 1 to 6 levels from its copy, while the other field moves by tens.
constexpr double kMoving = 1.0;
constexpr double kRepeatShare = 0.3;
// At least kMinCompared images compared, of which kMinMoving moving, to conclude; a 2:3 repeats twice out of
// five (0.4 of the moving images), a real 30i repeats none.
constexpr int kMinCompared = 40;
constexpr int kMinMoving = 20;
constexpr double kTelecineShare = 0.2;
constexpr double kNativeShare = 0.08;

// What is decoded to measure: enough images to conclude, without delaying the opening.
constexpr int kMaxFrames = 120;
constexpr int kMaxPackets = 600;
constexpr auto kBudget = std::chrono::seconds(4);

// The images the decoder returns, measured; their number.
int drain(AVCodecContext& ctx, AVFrame& frame, TelecineMeter& meter, FieldAlignmentMeter& alignment) {
  int measured = 0;
  while (avcodec_receive_frame(&ctx, &frame) >= 0) {
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame.format));
    const int blocked = AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_RGB;
    if (desc != nullptr && frame.data[0] != nullptr && (desc->flags & blocked) == 0 &&
        (desc->flags & AV_PIX_FMT_FLAG_PLANAR) != 0 && desc->comp[0].depth >= 8 &&
        desc->comp[0].depth <= 16) {
      const int depth = desc->comp[0].depth;
      meter.push(frame.data[0], frame.linesize[0], frame.width, frame.height, depth > 8 ? 2 : 1, depth);
      alignment.push(frame.data[0], frame.linesize[0], frame.width, frame.height, depth > 8 ? 2 : 1, depth);
      ++measured;
    }
    av_frame_unref(&frame);
  }
  return measured;
}

}  // namespace

void TelecineMeter::push(const std::uint8_t* luma, std::ptrdiff_t stride, int width, int height,
                         int sample_bytes, int bits) {
  if (luma == nullptr || width < 16 || height < 2 * kRowStep || (sample_bytes != 1 && sample_bytes != 2))
    return;
  const int shift = std::max(bits - 8, 0);
  std::vector<std::uint16_t> top;
  std::vector<std::uint16_t> bottom;
  for (int y = 0; y + 1 < height; y += kRowStep) {
    for (int parity = 0; parity < 2; ++parity) {
      const std::uint8_t* row = luma + static_cast<std::ptrdiff_t>(y + parity) * stride;
      auto& into = parity == 0 ? top : bottom;
      for (int x = 0; x < width; x += kColumnStep) {
        const auto index = static_cast<std::size_t>(x) * static_cast<std::size_t>(sample_bytes);
        const std::uint16_t value =
            sample_bytes == 1 ? row[index] : static_cast<std::uint16_t>(row[index] | (row[index + 1] << 8));
        into.push_back(static_cast<std::uint16_t>(value >> shift));
      }
    }
  }
  if (top_.size() == top.size() && !top.empty()) {
    const auto mean_difference = [](const std::vector<std::uint16_t>& a,
                                    const std::vector<std::uint16_t>& b) {
      std::int64_t total = 0;
      for (std::size_t i = 0; i < a.size(); ++i)
        total += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
      return static_cast<double>(total) / static_cast<double>(a.size());
    };
    const double d_top = mean_difference(top, top_);
    const double d_bottom = mean_difference(bottom, bottom_);
    const double high = std::max(d_top, d_bottom);
    const double low = std::min(d_top, d_bottom);
    ++compared_;
    if (high >= kMoving) {
      ++moving_;
      if (low <= kRepeatShare * high) ++repeats_;
    }
  }
  top_ = std::move(top);
  bottom_ = std::move(bottom);
}

TelecineMeter::Verdict TelecineMeter::verdict() const {
  if (compared_ < kMinCompared || moving_ < kMinMoving) return Verdict::Unknown;
  const double share = static_cast<double>(repeats_) / static_cast<double>(moving_);
  if (share >= kTelecineShare) return Verdict::Telecine;
  if (share <= kNativeShare) return Verdict::Native;
  return Verdict::Unknown;
}

std::optional<bool> measure_telecine(Demuxer& demuxer, const TrackInfo& track) {
  return measure_interlace(demuxer, track).telecine;
}

InterlaceMeasure measure_interlace(Demuxer& demuxer, const TrackInfo& track) {
  if (track.kind != TrackKind::Video || !track.parameters) return {};
  const AVCodec* codec = avcodec_find_decoder(track.parameters->av().codec_id);
  if (codec == nullptr) return {};
  CodecContextPtr ctx(avcodec_alloc_context3(codec));
  if (!ctx || avcodec_parameters_to_context(ctx.get(), &track.parameters->av()) < 0) return {};
  ctx->thread_count = background_decoder_threads();
  // The track has not yet gone through VideoDecoder::open, which refuses a decoder outside the list; the
  // measurement would otherwise give it hundreds of packets of the file.
  AVDictionary* settings = nullptr;
  (void)av_dict_set(&settings, "codec_whitelist", av::kAllowedDecoders, 0);
  const int opened = avcodec_open2(ctx.get(), codec, &settings);
  av_dict_free(&settings);
  if (opened < 0) return {};
  FramePtr frame(av_frame_alloc());
  if (!frame) return {};

  const std::array<int, 1> keep{track.index};
  if (!demuxer.keep_only(keep)) return {};
  // Around the first quarter: credits or a still logo at the start show no motion.
  if (const std::int64_t duration = demuxer.duration_us(); duration > 0)
    std::ignore = demuxer.seek(duration / 4, track.index, SeekTarget::NearestKeyframe);

  TelecineMeter meter;
  FieldAlignmentMeter alignment;
  const auto started = std::chrono::steady_clock::now();
  int frames = 0;
  bool ended = false;
  for (int packets = 0; packets < kMaxPackets && frames < kMaxFrames && !ended; ++packets) {
    if (std::chrono::steady_clock::now() - started > kBudget) break;
    auto packet = demuxer.read();
    if (!packet) break;
    if (!*packet) {
      avcodec_send_packet(ctx.get(), nullptr);
      ended = true;
    } else if ((*packet)->track != track.index || avcodec_send_packet(ctx.get(), (*packet)->av.get()) < 0) {
      continue;
    }
    frames += drain(*ctx, *frame, meter, alignment);
  }
  std::ignore = demuxer.seek_file(0, track.index);  // reading starts again from the beginning
  const auto verdict = meter.verdict();
  const auto fields = alignment.verdict();
  make_logger()->info(
      "track {}: telecine measured over {} frames ({} moving, {} repeated fields): {}; "
      "same-instant fields: {} ({} moving frames, {} combed)",
      track.index, meter.compared(), meter.moving(), meter.repeats(),
      verdict == TelecineMeter::Verdict::Telecine ? "yes"
      : verdict == TelecineMeter::Verdict::Native ? "no, true 30i"
                                                  : "inconclusive",
      fields == FieldAlignmentMeter::Verdict::Aligned  ? "yes"
      : fields == FieldAlignmentMeter::Verdict::Combed ? "no, combed"
                                                       : "inconclusive",
      alignment.moving(), alignment.combed());
  InterlaceMeasure result;
  if (verdict != TelecineMeter::Verdict::Unknown)
    result.telecine = verdict == TelecineMeter::Verdict::Telecine;
  if (fields != FieldAlignmentMeter::Verdict::Unknown)
    result.aligned = fields == FieldAlignmentMeter::Verdict::Aligned;
  return result;
}

// Real 30i does not have to lose one frame in five; without a conclusion, the assumed telecine (the anime
// case) stays. The two fields of each frame from the same instant (2:2 from a PAL DVD, progressive MBAFF):
// fieldmatch stitches them back before bwdif. Real interlaced keeps bwdif alone.
void settle_fields(Demuxer& demuxer, int video_track) {
  const TrackInfo* track = demuxer.track(video_track);
  if (track == nullptr || !track->interlaced) return;
  const InterlaceMeasure measured = measure_interlace(demuxer, *track);
  if (track->inverse_telecine && measured.telecine)
    demuxer.set_inverse_telecine(video_track, *measured.telecine);
  if (!demuxer.track(video_track)->inverse_telecine && measured.aligned.value_or(false))
    demuxer.set_field_match(video_track, true);
}

}  // namespace kirari::media
