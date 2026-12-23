// Measurement of telecine and field alignment (telecine.h): a few seconds decoded in software around the
// first quarter of the file, each image compared with the previous one field by field.
#include "media/telecine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <tuple>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/dict.h>
#include <libavutil/frame.h>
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

// The picture headers read: two seconds. Too few say nothing.
constexpr int kMaxPictures = 60;
constexpr int kMinPictures = 12;

// The images the decoder returns, measured; their number.
int drain(AVCodecContext& ctx, AVFrame& frame, TelecineMeter& meter, FieldAlignmentMeter& alignment) {
  int measured = 0;
  while (avcodec_receive_frame(&ctx, &frame) >= 0) {
    if (const auto luma = luma_plane_of(frame)) {
      meter.push(luma->data, luma->stride, luma->width, luma->height, luma->sample_bytes, luma->bits);
      alignment.push(luma->data, luma->stride, luma->width, luma->height, luma->sample_bytes, luma->bits);
      ++measured;
    }
    av_frame_unref(&frame);
  }
  return measured;
}

// Reads the track alone from around the first quarter: credits or a still logo at the start show no motion.
bool aim_at_quarter(Demuxer& demuxer, const TrackInfo& track) {
  const std::array<int, 1> keep{track.index};
  if (!demuxer.keep_only(keep)) return false;
  if (const std::int64_t duration = demuxer.duration_us(); duration > 0)
    std::ignore = demuxer.seek(duration / 4, track.index, SeekTarget::NearestKeyframe);
  return true;
}

// 29.97 fps, as the container averages it: a short VOB says 29.75, and one that assumes a telecine
// says 23.976.
bool ntsc_rate(const TrackInfo& track) {
  const std::int64_t num = track.frame_rate.num, den = track.frame_rate.den;
  return track.inverse_telecine || (num > den * 29 && 2 * num < den * 61);
}

// The codecs whose pictures say they repeat a field, and whose FFmpeg parser reads it.
bool flags_fields(AVCodecID codec) {
  return codec == AV_CODEC_ID_MPEG2VIDEO || codec == AV_CODEC_ID_H264 || codec == AV_CODEC_ID_VC1;
}

struct ParserClose {
  void operator()(AVCodecParserContext* parser) const { av_parser_close(parser); }
};

}  // namespace

void TelecineMeter::Count::add(Change change) {
  if (change == Change::Unknown) return;
  ++compared;
  if (change == Change::Still) return;
  ++moving;
  if (change == Change::Repeated) ++repeats;
}

TelecineMeter::Change TelecineMeter::push(const std::uint8_t* luma, std::ptrdiff_t stride, int width,
                                          int height, int sample_bytes, int bits) {
  if (luma == nullptr || width < 16 || height < 2 * kRowStep || (sample_bytes != 1 && sample_bytes != 2))
    return Change::Unknown;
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
  Change change = Change::Unknown;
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
    change = high < kMoving ? Change::Still : low <= kRepeatShare * high ? Change::Repeated : Change::Moved;
  }
  top_ = std::move(top);
  bottom_ = std::move(bottom);
  count_.add(change);
  return change;
}

TelecineMeter::Verdict TelecineMeter::Count::verdict() const {
  if (compared < kMinCompared || moving < kMinMoving) return Verdict::Unknown;
  const double share = static_cast<double>(repeats) / static_cast<double>(moving);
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

  if (!aim_at_quarter(demuxer, track)) return {};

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

// --- Picture headers ---

// A field shown again makes a film image of the picture, whatever its header says of the fields: MPEG-2 only
// repeats one of a whole image, and H.264 gives the order of the fields of its repeated ones, which FFmpeg's
// parser reads as two fields. (The parser counts the fields beyond the first; the decoder, those beyond the
// second.)
void PulldownFlags::add(bool two_fields, int extra_fields) {
  ++pictures;
  if (extra_fields == 2)
    ++repeating;
  else if (two_fields)
    ++interlaced;
}

// One picture in five at least: a passage of 24 images out of 60 pictures read is enough to call the film
// one.
bool PulldownFlags::soft_telecine() const {
  return pictures >= kMinPictures && repeating * 5 >= pictures;
}
bool PulldownFlags::has_interlaced() const {
  return pictures >= kMinPictures && interlaced * 5 >= pictures;
}

PulldownFlags measure_pulldown(Demuxer& demuxer, const TrackInfo& track) {
  if (track.kind != TrackKind::Video || !track.parameters || !ntsc_rate(track)) return {};
  const AVCodecParameters& av = track.parameters->av();
  if (!flags_fields(av.codec_id)) return {};
  const std::unique_ptr<AVCodecParserContext, ParserClose> parser(av_parser_init(av.codec_id));
  CodecContextPtr ctx(avcodec_alloc_context3(nullptr));
  if (!parser || !ctx || avcodec_parameters_to_context(ctx.get(), &av) < 0) return {};
  parser->flags |= PARSER_FLAG_COMPLETE_FRAMES;
  if (!aim_at_quarter(demuxer, track)) return {};
  PulldownFlags seen;
  const auto started = std::chrono::steady_clock::now();
  while (seen.pictures < kMaxPictures && std::chrono::steady_clock::now() - started <= kBudget) {
    auto packet = demuxer.read();
    if (!packet || !*packet) break;
    if ((*packet)->track != track.index) continue;
    const AVPacket& data = *(*packet)->av;
    std::uint8_t* parsed = nullptr;
    int size = 0;
    av_parser_parse2(parser.get(), ctx.get(), &parsed, &size, data.data, data.size, data.pts, data.dts,
                     data.pos);
    seen.add(parser->field_order != AV_FIELD_PROGRESSIVE && parser->field_order != AV_FIELD_UNKNOWN,
             parser->repeat_pict);
  }
  std::ignore = demuxer.seek_file(0, track.index);  // reading starts again from the beginning
  make_logger()->info("track {}: {} picture headers read, {} repeat a field, {} interlaced", track.index,
                      seen.pictures, seen.repeating, seen.interlaced);
  return seen;
}

// A soft telecine says so itself, and its interlaced passages are judged as they come (film_passages.h). A
// track can also be announced progressive on its first pictures alone, and be hard telecine further on: only
// a measurement that concludes changes it. Real 30i does not have to lose one frame in five; without a
// conclusion, the assumed telecine (the anime case) stays. The two fields of each frame from the same instant
// (2:2 from a PAL DVD, progressive MBAFF): fieldmatch stitches them back before bwdif. Real interlaced keeps
// bwdif alone.
void settle_fields(Demuxer& demuxer, int video_track) {
  const TrackInfo* track = demuxer.track(video_track);
  if (track == nullptr) return;
  const PulldownFlags flags = measure_pulldown(demuxer, *track);
  if (flags.soft_telecine()) {
    demuxer.set_soft_telecine(video_track);
    return;
  }
  const bool announced = track->interlaced;
  if (!announced && !flags.has_interlaced()) return;
  const InterlaceMeasure measured = measure_interlace(demuxer, *track);
  if (!announced) {
    if (measured.telecine.value_or(false)) demuxer.set_inverse_telecine(video_track, true);
    return;
  }
  if (track->inverse_telecine && measured.telecine)
    demuxer.set_inverse_telecine(video_track, *measured.telecine);
  if (!demuxer.track(video_track)->inverse_telecine && measured.aligned.value_or(false))
    demuxer.set_field_match(video_track, true);
}

void settle_fields_as(Demuxer& demuxer, const TrackInfo& known) {
  if (known.soft_telecine) {
    demuxer.set_soft_telecine(known.index);
    return;
  }
  demuxer.set_inverse_telecine(known.index, known.inverse_telecine);
  demuxer.set_field_match(known.index, known.field_match);
}

}  // namespace kirari::media
