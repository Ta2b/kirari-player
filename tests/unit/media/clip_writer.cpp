#include "clip_writer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <numbers>
#include <random>
#include <span>
#include <string_view>
#include <system_error>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/error.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/pixdesc.h>
#include <libavutil/samplefmt.h>
}

namespace kirari::media::test {
namespace {

constexpr int kSampleRate = 48000;
constexpr int kSamplesPerPacket = 960;   // 20 ms
constexpr int kAudioBytesPerSample = 4;  // stereo s16

std::unexpected<std::string> fail(std::string_view where, int error) {
  std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
  av_strerror(error, text.data(), text.size());
  return std::unexpected(std::format("{}: {}", where, text.data()));
}

std::unexpected<std::string> fail(std::string_view where) {
  return std::unexpected(std::string(where));
}

struct Output {
  AVFormatContext* ctx = nullptr;
  AVCodecContext* encoder = nullptr;
  AVFrame* frame = nullptr;
  AVPacket* packet = nullptr;
  Output() = default;
  Output(const Output&) = delete;
  Output& operator=(const Output&) = delete;
  ~Output() {
    av_packet_free(&packet);
    av_frame_free(&frame);
    avcodec_free_context(&encoder);
    if (ctx != nullptr && ctx->pb != nullptr) avio_closep(&ctx->pb);
    avformat_free_context(ctx);
  }
};

void set_tags(AVStream& stream, const std::string& language, const std::string& title) {
  if (!language.empty()) av_dict_set(&stream.metadata, "language", language.c_str(), 0);
  if (!title.empty()) av_dict_set(&stream.metadata, "title", title.c_str(), 0);
}

bool set_extradata(AVCodecParameters& par, std::string_view bytes) {
  par.extradata = static_cast<std::uint8_t*>(av_mallocz(bytes.size() + AV_INPUT_BUFFER_PADDING_SIZE));
  if (par.extradata == nullptr) return false;
  std::copy(bytes.begin(), bytes.end(), par.extradata);
  par.extradata_size = static_cast<int>(bytes.size());
  return true;
}

void add_hidden_edges(AVCodecParameters& par, const std::array<std::uint32_t, 4>& edges) {
  auto* data = av_packet_side_data_new(&par.coded_side_data, &par.nb_coded_side_data,
                                       AV_PKT_DATA_FRAME_CROPPING, 4 * edges.size(), 0);
  for (std::size_t i = 0; i < edges.size(); ++i) AV_WL32(data->data + 4 * i, edges[i]);
}

void add_hdr10(AVCodecParameters& par) {
  auto* mastering_sd =
      av_packet_side_data_new(&par.coded_side_data, &par.nb_coded_side_data,
                              AV_PKT_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata), 0);
  auto* mastering = reinterpret_cast<AVMasteringDisplayMetadata*>(mastering_sd->data);
  *mastering = AVMasteringDisplayMetadata{};
  const std::array<std::array<int, 2>, 3> primaries{{{708, 292}, {170, 797}, {131, 46}}};
  for (std::size_t i = 0; i < 3; ++i) {
    mastering->display_primaries[i][0] = av_make_q(primaries[i][0], 1000);
    mastering->display_primaries[i][1] = av_make_q(primaries[i][1], 1000);
  }
  mastering->white_point[0] = av_make_q(3127, 10000);
  mastering->white_point[1] = av_make_q(3290, 10000);
  mastering->max_luminance = av_make_q(1000, 1);
  mastering->min_luminance = av_make_q(1, 10000);
  mastering->has_primaries = 1;
  mastering->has_luminance = 1;

  auto* light_sd =
      av_packet_side_data_new(&par.coded_side_data, &par.nb_coded_side_data, AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
                              sizeof(AVContentLightMetadata), 0);
  auto* light = reinterpret_cast<AVContentLightMetadata*>(light_sd->data);
  light->MaxCLL = 1000;
  light->MaxFALL = 400;
}

// Lossy: each image has its uniform luma, which decoding finds within ±3.
bool is_flat(const ClipSpec& spec) {
  return spec.codec != VideoCodec::Ffv1 || !spec.encoder.empty();
}

AVCodecID codec_id(VideoCodec codec) {
  switch (codec) {
    case VideoCodec::Mpeg4:
      return AV_CODEC_ID_MPEG4;
    case VideoCodec::Mpeg2:
      return AV_CODEC_ID_MPEG2VIDEO;
    case VideoCodec::Flv1:
      return AV_CODEC_ID_FLV1;
    case VideoCodec::Ffv1:
      break;
  }
  return AV_CODEC_ID_FFV1;
}

// Encoder context opened for the clip, or the reason for the failure.
std::expected<AVCodecContext*, std::string> open_encoder(const ClipSpec& spec, bool global_header) {
  const AVCodec* codec = spec.encoder.empty() ? avcodec_find_encoder(codec_id(spec.codec))
                                              : avcodec_find_encoder_by_name(spec.encoder.c_str());
  const bool mpeg = spec.encoder.empty() && spec.codec != VideoCodec::Ffv1;
  if (codec == nullptr) return fail(std::format("encoder {} missing from this build", spec.encoder));
  AVCodecContext* enc = avcodec_alloc_context3(codec);
  if (enc == nullptr) return fail("encoder context");
  enc->width = spec.width;
  enc->height = spec.height;
  enc->pix_fmt = spec.pixel_format;
  enc->time_base = av_inv_q(spec.frame_rate);
  enc->framerate = spec.frame_rate;
  enc->gop_size = spec.gop;
  enc->max_b_frames = spec.b_frames;
  enc->color_primaries = spec.color.primaries;
  enc->color_trc = spec.color.transfer;
  enc->colorspace = spec.color.matrix;
  enc->color_range = spec.color.range;
  enc->chroma_sample_location = spec.color.siting;
  enc->sample_aspect_ratio = spec.sample_aspect;
  if (mpeg) {
    enc->flags |= AV_CODEC_FLAG_QSCALE;
    enc->global_quality = FF_QP2LAMBDA * 2;
  } else if (spec.encoder.empty()) {
    enc->level = 3;
  }
  if (global_header) enc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
  // Without scene change detection: keyframes fall every `gop`.
  AVDictionary* options = nullptr;
  if (mpeg) av_dict_set(&options, "sc_threshold", "1000000000", 0);
  if (!spec.encoder.empty()) {  // NVENC: constant qp, fine enough for the luma within ±3
    av_dict_set(&options, "rc", "constqp", 0);
    av_dict_set(&options, "qp", "18", 0);
  }
  const int opened = avcodec_open2(enc, codec, &options);
  av_dict_free(&options);
  if (opened < 0) {
    avcodec_free_context(&enc);
    return fail(std::format("encoder {}", codec->name), opened);
  }
  return enc;
}

// Zeros after an MPEG-2 image, which its syntax allows: past the 2048 bytes of a VOB pack, each image starts
// its own and gives it its timestamps, as on a DVD. Uniform images weigh too little for that.
int pad_packet(AVPacket& packet) {
  constexpr int kPackBytes = 2048;
  const int size = packet.size;
  if (size >= kPackBytes) return 0;
  const int err = av_grow_packet(&packet, kPackBytes - size);
  if (err >= 0) std::fill(packet.data + size, packet.data + kPackBytes, std::uint8_t{0});
  return err;
}

// The start of the header `code` in an MPEG-2 packet, past its start code: an extension when `extension` is
// its number. nullptr: none.
std::uint8_t* find_extension(AVPacket& packet, int extension) {
  for (int i = 0; i + 8 < packet.size; ++i) {
    std::uint8_t* at = packet.data + i;
    if (at[0] == 0 && at[1] == 0 && at[2] == 1 && at[3] == 0xB5 && (at[4] >> 4) == extension) return at + 4;
  }
  return nullptr;
}

void set_bit(std::uint8_t& byte, int bit, bool on) {
  byte = static_cast<std::uint8_t>(on ? byte | (1U << bit) : byte & ~(1U << bit));
}

// The flags of a DVD, which the encoder does not write: the sequence is not progressive, the picture says its
// field order, whether it repeats a field, and whether it is progressive. frame_pred_frame_dct stays set, so
// that the syntax of the slices does not change; the height must be a multiple of 32.
bool flag_picture(AVPacket& packet, const CodedPicture& picture) {
  constexpr int kSequenceExtension = 1;
  constexpr int kPictureCodingExtension = 8;
  if (std::uint8_t* sequence = find_extension(packet, kSequenceExtension); sequence != nullptr)
    set_bit(sequence[1], 3, false);
  std::uint8_t* coding = find_extension(packet, kPictureCodingExtension);
  if (coding == nullptr) return false;
  set_bit(coding[3], 7, picture.top_first);
  set_bit(coding[3], 1, picture.repeat_first);
  set_bit(coding[4], 7, picture.progressive);
  return true;
}

// The first field of each picture, counted in fields, and where the last one ends.
std::vector<std::int64_t> field_starts(const std::vector<CodedPicture>& pictures) {
  std::vector<std::int64_t> starts{0};
  for (const CodedPicture& picture : pictures)
    starts.push_back(starts.back() + (picture.repeat_first ? 3 : 2));
  return starts;
}

// A bright square, over a texture that does not move.
int square_value(const CodedPicture& picture, int plane, int x, int y) {
  if (plane != 0) return 128;
  const int instant = y % 2 == 0 ? picture.top : picture.bottom;
  const int left = (instant % kSquareSlots) * kSquareSlot;
  return x >= left && x < left + 3 * kSquareSlot ? 220 : 40 + (x * 5 + y * 3) % 40;
}

// The instant the line y of image n was filmed at.
int filmed_at(Fields fields, int y, int n) {
  constexpr std::array<std::array<int, 2>, 5> kPulldown{{{0, 0}, {1, 1}, {1, 2}, {2, 3}, {3, 3}}};
  const auto parity = static_cast<std::size_t>(y % 2);
  switch (fields) {
    case Fields::Telecined:
      return 4 * (n / 5) + kPulldown.at(static_cast<std::size_t>(n % 5)).at(parity);
    case Fields::Native:
      return 2 * n + y % 2;
    case Fields::Progressive:
      break;
  }
  return n;
}

// A still shot: gradient of ±12 around its luma, chroma specific to the shot (8 bits).
int shot_value(const ClipSpec& spec, int plane, int x, int y, int n) {
  n = filmed_at(spec.fields, y, n);
  const auto at = static_cast<std::size_t>(n / spec.shot_frames) % spec.shot_lumas.size();
  const int shot = static_cast<int>(at);
  if (plane == 0 && spec.fields != Fields::Progressive) {
    n -= n % spec.shot_frames % spec.drawing_instants;
    return std::clamp(spec.shot_lumas[at] + ((x + 5 * n) * 11 + y * 3) % 40 - 20, 16, 235);
  }
  if (plane == 0) {
    if (std::ranges::contains(spec.flash_images, n)) return 235;
    const int ramp = (x + y) * 24 / std::max(1, spec.width + spec.height) - 12;
    return std::clamp(spec.shot_lumas[at] + ramp, 16, 235);
  }
  return plane == 1 ? 128 + ((shot * 37) % 61) - 30 : 128 + ((shot * 53) % 67) - 33;
}

void fill_frame(AVFrame& frame, const ClipSpec& spec, int n) {
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(spec.pixel_format);
  const int bits = desc->comp[0].depth;
  for (int plane = 0; plane < 3; ++plane) {
    const int w = plane == 0 ? spec.width : AV_CEIL_RSHIFT(spec.width, desc->log2_chroma_w);
    const int h = plane == 0 ? spec.height : AV_CEIL_RSHIFT(spec.height, desc->log2_chroma_h);
    for (int y = 0; y < h; ++y) {
      std::uint8_t* row = frame.data[plane] + static_cast<std::ptrdiff_t>(y) * frame.linesize[plane];
      for (int x = 0; x < w; ++x) {
        const int value = !spec.pictures.empty()
                              ? square_value(spec.pictures.at(static_cast<std::size_t>(n)), plane, x, y)
                          : spec.shot_frames > 0 ? shot_value(spec, plane, x, y, n)
                          : is_flat(spec)        ? (plane == 0 ? flat_luma(n) : 128)
                                                 : pattern(plane, x, y, n, bits);
        if (bits > 8) {
          row[2 * x] = static_cast<std::uint8_t>(value & 0xFF);
          row[2 * x + 1] = static_cast<std::uint8_t>(value >> 8);
        } else {
          row[x] = static_cast<std::uint8_t>(value);
        }
      }
    }
  }
}

class Writer {
 public:
  explicit Writer(const ClipSpec& spec) : spec_(spec) {}
  Writer(const Writer&) = delete;
  Writer& operator=(const Writer&) = delete;
  ~Writer() {
    for (AVCodecContext*& enc : audio_encoders_) avcodec_free_context(&enc);
  }

  std::expected<void, std::string> write(const std::filesystem::path& path) {
    const std::string file = path.string();
    if (const int err =
            avformat_alloc_output_context2(&out_.ctx, nullptr, spec_.container.c_str(), file.c_str());
        err < 0) {
      return fail("container", err);
    }
    const auto extras = [&] {
      for (const auto& [width, height] : spec_.extra_videos) add_extra_video(width, height);
    };
    if (spec_.extra_videos_first) extras();
    if (auto ok = add_video(); !ok) return ok;
    if (!spec_.extra_videos_first) extras();
    for (const AudioSpec& audio : spec_.audio) {
      if (auto ok = add_audio(audio); !ok) return ok;
    }
    for (const SubtitleSpec& subs : spec_.subtitles) add_subtitles(subs);
    for (const AttachmentSpec& attachment : spec_.attachments) add_attachment(attachment);
    add_chapters();
    add_programs();
    if (const int err = avio_open(&out_.ctx->pb, file.c_str(), AVIO_FLAG_WRITE); err < 0)
      return fail("avio", err);
    // No wait bound between tracks: the video is written before the sound, the muxer keeps everything and
    // orders by dts.
    out_.ctx->max_interleave_delta = std::numeric_limits<std::int64_t>::max();
    AVDictionary* options = nullptr;
    if (spec_.m2ts) av_dict_set(&options, "mpegts_m2ts_mode", "1", 0);
    const int header = avformat_write_header(out_.ctx, &options);
    av_dict_free(&options);
    if (header < 0) return fail("header", header);
    if (spec_.interleave_subtitles) {
      out_.packet = av_packet_alloc();
      if (auto ok = write_subtitles(); !ok) return ok;
    }
    if (auto ok = encode_video(); !ok) return ok;
    if (auto ok = write_audio(); !ok) return ok;
    if (!spec_.interleave_subtitles) {
      if (auto ok = write_subtitles(); !ok) return ok;
    }
    if (const int err = av_write_trailer(out_.ctx); err < 0) return fail("trailer", err);
    return {};
  }

 private:
  std::expected<void, std::string> add_video() {
    auto enc = open_encoder(spec_, (out_.ctx->oformat->flags & AVFMT_GLOBALHEADER) != 0);
    if (!enc) return std::unexpected(enc.error());
    out_.encoder = *enc;
    video_ = avformat_new_stream(out_.ctx, nullptr);
    avcodec_parameters_from_context(video_->codecpar, out_.encoder);
    video_->time_base = out_.encoder->time_base;
    video_->avg_frame_rate = spec_.frame_rate;
    video_->codecpar->field_order = spec_.fields == Fields::Progressive ? spec_.field_order : AV_FIELD_TT;
    video_->sample_aspect_ratio =
        spec_.container_aspect.num > 0 ? spec_.container_aspect : spec_.sample_aspect;
    video_->disposition = AV_DISPOSITION_DEFAULT;
    if (spec_.color.hdr10) add_hdr10(*video_->codecpar);
    if (spec_.hidden_edges != std::array<std::uint32_t, 4>{})
      add_hidden_edges(*video_->codecpar, spec_.hidden_edges);
    return {};
  }

  void add_extra_video(int width, int height) {
    AVStream* st = avformat_new_stream(out_.ctx, nullptr);
    st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    st->codecpar->codec_id = AV_CODEC_ID_MPEG4;
    st->codecpar->format = AV_PIX_FMT_YUV420P;
    st->codecpar->width = width;
    st->codecpar->height = height;
    st->time_base = {1, 1000};
  }

  std::expected<void, std::string> add_audio(const AudioSpec& audio) {
    AVStream* st = avformat_new_stream(out_.ctx, nullptr);
    AVCodecParameters& par = *st->codecpar;
    audio_encoders_.push_back(nullptr);
    par.codec_type = AVMEDIA_TYPE_AUDIO;
    par.codec_id = AV_CODEC_ID_PCM_S16LE;
    par.format = AV_SAMPLE_FMT_S16;
    par.sample_rate = kSampleRate;
    av_channel_layout_default(&par.ch_layout, 2);
    par.bits_per_coded_sample = 16;
    par.block_align = kAudioBytesPerSample;
    par.bit_rate = static_cast<std::int64_t>(kSampleRate) * kAudioBytesPerSample * 8;
    st->time_base = {1, kSampleRate};
    st->disposition = audio.is_default ? AV_DISPOSITION_DEFAULT : 0;
    set_tags(*st, audio.language, audio.title);
    audio_.push_back(st);
    return audio.encoder.empty() ? std::expected<void, std::string>{}
                                 : open_audio_encoder(*st, audio.encoder);
  }

  std::expected<void, std::string> open_audio_encoder(AVStream& st, const std::string& name) {
    const AVCodec* codec = avcodec_find_encoder_by_name(name.c_str());
    if (codec == nullptr) return fail(std::format("encoder {} missing from this build", name));
    AVCodecContext*& enc = audio_encoders_.back();
    enc = avcodec_alloc_context3(codec);
    if (enc == nullptr) return fail("audio encoder context");
    enc->sample_rate = kSampleRate;
    const void* formats = nullptr;
    int count = 0;
    avcodec_get_supported_config(nullptr, codec, AV_CODEC_CONFIG_SAMPLE_FORMAT, 0, &formats, &count);
    const std::span known(static_cast<const AVSampleFormat*>(formats), static_cast<std::size_t>(count));
    const auto takes = [known](AVSampleFormat format) { return std::ranges::contains(known, format); };
    enc->sample_fmt = takes(AV_SAMPLE_FMT_S16)    ? AV_SAMPLE_FMT_S16
                      : takes(AV_SAMPLE_FMT_S16P) ? AV_SAMPLE_FMT_S16P
                                                  : AV_SAMPLE_FMT_FLTP;
    enc->time_base = {1, kSampleRate};
    enc->strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
    av_channel_layout_default(&enc->ch_layout, 2);
    if (const int err = avcodec_open2(enc, codec, nullptr); err < 0) return fail("encoder " + name, err);
    if (const int err = avcodec_parameters_from_context(st.codecpar, enc); err < 0)
      return fail(name + " track", err);
    return {};
  }

  void add_subtitles(const SubtitleSpec& subs) {
    AVStream* st = avformat_new_stream(out_.ctx, nullptr);
    st->codecpar->codec_type = AVMEDIA_TYPE_SUBTITLE;
    st->codecpar->codec_id = subs.image ? AV_CODEC_ID_HDMV_PGS_SUBTITLE : AV_CODEC_ID_ASS;
    if (!subs.image) set_extradata(*st->codecpar, kAssHeader);
    st->time_base = {1, 1000};
    st->disposition = (subs.is_default ? AV_DISPOSITION_DEFAULT : 0) |
                      (subs.forced ? AV_DISPOSITION_FORCED : 0) |
                      (subs.commentary ? AV_DISPOSITION_COMMENT : 0) |
                      (subs.hearing_impaired ? AV_DISPOSITION_HEARING_IMPAIRED : 0);
    set_tags(*st, subs.language, subs.title);
    subtitles_.push_back(st);
  }

  void add_attachment(const AttachmentSpec& attachment) {
    AVStream* st = avformat_new_stream(out_.ctx, nullptr);
    st->codecpar->codec_type = AVMEDIA_TYPE_ATTACHMENT;
    st->codecpar->codec_id = AV_CODEC_ID_TTF;
    set_extradata(*st->codecpar, attachment.data);
    av_dict_set(&st->metadata, "filename", attachment.filename.c_str(), 0);
    av_dict_set(&st->metadata, "mimetype", attachment.mime_type.c_str(), 0);
  }

  void add_chapters() {
    if (spec_.chapters.empty()) return;
    out_.ctx->chapters = static_cast<AVChapter**>(av_calloc(spec_.chapters.size(), sizeof(AVChapter*)));
    for (const ChapterSpec& spec : spec_.chapters) {
      auto* chapter = static_cast<AVChapter*>(av_mallocz(sizeof(AVChapter)));
      chapter->id = out_.ctx->nb_chapters + 1;
      chapter->time_base = {1, 1000};
      chapter->start = spec.start_ms;
      chapter->end = spec.end_ms;
      av_dict_set(&chapter->metadata, "title", spec.title.c_str(), 0);
      out_.ctx->chapters[out_.ctx->nb_chapters++] = chapter;
    }
  }

  void add_programs() {
    for (int id = 1; const std::vector<unsigned>& tracks : spec_.programs) {
      static_cast<void>(av_new_program(out_.ctx, id));
      for (const unsigned track : tracks) av_program_add_stream_index(out_.ctx, id, track);
      ++id;
    }
  }

  std::expected<void, std::string> drain_encoder() {
    while (true) {
      const int err = avcodec_receive_packet(out_.encoder, out_.packet);
      if (err == AVERROR(EAGAIN) || err == AVERROR_EOF) return {};
      if (err < 0) return fail("video packet", err);
      if (!spec_.pictures.empty()) {
        if (!stamp_picture()) return fail("picture header");
      } else {
        av_packet_rescale_ts(out_.packet, out_.encoder->time_base, video_->time_base);
      }
      out_.packet->stream_index = video_->index;
      if (spec_.codec == VideoCodec::Mpeg2) {
        if (const int grown = pad_packet(*out_.packet); grown < 0) return fail("video padding", grown);
      }
      if (const int w = av_interleaved_write_frame(out_.ctx, out_.packet); w < 0)
        return fail("video write", w);
    }
  }

  // The packet of one of spec_.pictures, that the encoder numbered: its header, then its place in fields.
  bool stamp_picture() {
    const auto at = static_cast<std::size_t>(out_.packet->pts);
    if (!flag_picture(*out_.packet, spec_.pictures.at(at))) return false;
    const std::int64_t before = std::min<std::int64_t>(out_.packet->dts, 0);  // the delay of the B-frames
    const std::int64_t start = starts_.at(at);
    out_.packet->dts = before * 2 + starts_.at(static_cast<std::size_t>(out_.packet->dts - before));
    out_.packet->pts = start;
    out_.packet->duration = starts_.at(at + 1) - start;
    av_packet_rescale_ts(out_.packet, {1'001, 60'000}, video_->time_base);
    return true;
  }

  std::expected<void, std::string> encode_video() {
    out_.frame = av_frame_alloc();
    if (out_.packet == nullptr) out_.packet = av_packet_alloc();
    out_.frame->format = spec_.pixel_format;
    out_.frame->width = spec_.width;
    out_.frame->height = spec_.height;
    if (const int err = av_frame_get_buffer(out_.frame, 0); err < 0) return fail("frame", err);
    starts_ = field_starts(spec_.pictures);
    const int count = spec_.pictures.empty() ? spec_.frames : static_cast<int>(spec_.pictures.size());
    for (int n = 0; n < count; ++n) {
      av_frame_make_writable(out_.frame);
      fill_frame(*out_.frame, spec_, n);
      if (spec_.fields != Fields::Progressive)
        out_.frame->flags |= AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST;
      out_.frame->pts = (static_cast<std::size_t>(n) < spec_.frame_ticks.size()
                             ? spec_.frame_ticks[static_cast<std::size_t>(n)]
                             : n) +
                        spec_.video_delay;
      out_.frame->quality = out_.encoder->global_quality;
      if (const int err = avcodec_send_frame(out_.encoder, out_.frame); err < 0) return fail("encoding", err);
      if (auto ok = drain_encoder(); !ok) return ok;
    }
    avcodec_send_frame(out_.encoder, nullptr);
    return drain_encoder();
  }

  // The samples of one frame of a 440 Hz tone at half scale, from sample `at` of the track.
  static void fill_tone(AVFrame& tone, std::int64_t at) {
    const int channels = tone.ch_layout.nb_channels;
    const bool planar = av_sample_fmt_is_planar(static_cast<AVSampleFormat>(tone.format)) != 0;
    for (int c = 0; c < channels; ++c) {
      std::uint8_t* const plane = tone.data[planar ? c : 0];
      for (int i = 0; i < tone.nb_samples; ++i) {
        const double turns = 440.0 * static_cast<double>(at + i) / kSampleRate;
        const double value = 0.5 * std::sin(2.0 * std::numbers::pi * turns);
        if (tone.format == AV_SAMPLE_FMT_FLTP) {
          reinterpret_cast<float*>(plane)[i] = static_cast<float>(value);
          continue;
        }
        reinterpret_cast<std::int16_t*>(plane)[planar ? i : i * channels + c] =
            static_cast<std::int16_t>(32'768.0 * value);
      }
    }
  }

  std::expected<void, std::string> write_tone(AVStream& st, AVCodecContext& enc) {
    AVFrame* tone = out_.frame;
    av_frame_unref(tone);
    tone->format = enc.sample_fmt;
    tone->nb_samples = enc.frame_size;
    tone->sample_rate = enc.sample_rate;
    if (av_channel_layout_copy(&tone->ch_layout, &enc.ch_layout) < 0 || av_frame_get_buffer(tone, 0) < 0)
      return fail("audio frame");
    const std::int64_t samples = av_rescale_q(spec_.frames, av_inv_q(spec_.frame_rate), {1, kSampleRate});
    for (std::int64_t at = 0; at <= samples; at += enc.frame_size) {
      const bool flush = at + enc.frame_size > samples;
      if (av_frame_make_writable(tone) < 0) return fail("audio frame");
      fill_tone(*tone, at);
      tone->pts = at;
      if (const int err = avcodec_send_frame(&enc, flush ? nullptr : tone); err < 0)
        return fail("audio encoding", err);
      while (avcodec_receive_packet(&enc, out_.packet) >= 0) {
        av_packet_rescale_ts(out_.packet, enc.time_base, st.time_base);
        const std::int64_t start = av_rescale_q(spec_.audio_start_ms, {1, 1000}, st.time_base);
        out_.packet->pts += start;
        out_.packet->dts += start;
        out_.packet->stream_index = st.index;
        if (const int err = av_interleaved_write_frame(out_.ctx, out_.packet); err < 0)
          return fail("audio", err);
      }
      if (flush) break;
    }
    return {};
  }

  std::expected<void, std::string> write_audio() {
    const double seconds = spec_.frames * av_q2d(av_inv_q(spec_.frame_rate));
    const auto packets = static_cast<int>(std::ceil(seconds * kSampleRate / kSamplesPerPacket));
    std::string pcm(static_cast<std::size_t>(kSamplesPerPacket * kAudioBytesPerSample), '\0');
    for (std::size_t i = 0; i < pcm.size(); ++i) pcm[i] = static_cast<char>(i % 251);
    for (std::size_t track = 0; track < audio_.size(); ++track) {
      AVStream* st = audio_[track];
      if (AVCodecContext* enc = audio_encoders_[track]; enc != nullptr) {
        if (auto ok = write_tone(*st, *enc); !ok) return ok;
        continue;
      }
      for (int k = 0; k < packets; ++k) {
        const std::int64_t at_ms = std::int64_t{k} * kSamplesPerPacket * 1000 / kSampleRate;
        if (at_ms >= spec_.audio_hole_ms.first && at_ms < spec_.audio_hole_ms.second) continue;
        if (av_new_packet(out_.packet, static_cast<int>(pcm.size())) < 0) return fail("audio packet");
        std::copy(pcm.begin(), pcm.end(), out_.packet->data);
        out_.packet->pts = out_.packet->dts =
            av_rescale_q(spec_.audio_start_ms, {1, 1000}, st->time_base) +
            av_rescale_q(static_cast<std::int64_t>(k) * kSamplesPerPacket, {1, kSampleRate}, st->time_base);
        out_.packet->duration = av_rescale_q(kSamplesPerPacket, {1, kSampleRate}, st->time_base);
        out_.packet->stream_index = st->index;
        out_.packet->flags = AV_PKT_FLAG_KEY;
        if (const int err = av_interleaved_write_frame(out_.ctx, out_.packet); err < 0)
          return fail("audio", err);
      }
    }
    return {};
  }

  std::expected<void, std::string> write_subtitles() {
    for (std::size_t s = 0; s < subtitles_.size(); ++s) {
      AVStream* st = subtitles_[s];
      int order = 0;
      for (const SubtitleEvent& event : spec_.subtitles[s].events) {
        const std::string line = std::format("{},0,Default,,0,0,0,,{}", order++, event.text);
        if (av_new_packet(out_.packet, static_cast<int>(line.size())) < 0) return fail("ASS packet");
        std::copy(line.begin(), line.end(), out_.packet->data);
        out_.packet->pts = out_.packet->dts = av_rescale_q(event.start_ms, {1, 1000}, st->time_base);
        out_.packet->duration = av_rescale_q(event.duration_ms, {1, 1000}, st->time_base);
        out_.packet->stream_index = st->index;
        out_.packet->flags = AV_PKT_FLAG_KEY;
        if (const int err = av_interleaved_write_frame(out_.ctx, out_.packet); err < 0)
          return fail("ASS", err);
      }
    }
    return {};
  }

  const ClipSpec& spec_;
  Output out_;
  AVStream* video_ = nullptr;
  std::vector<std::int64_t> starts_;  // of spec_.pictures
  std::vector<AVStream*> audio_;
  std::vector<AVCodecContext*> audio_encoders_;  // one per audio track, nullptr: PCM
  std::vector<AVStream*> subtitles_;
};

}  // namespace

int pattern(int plane, int x, int y, int n, int bits) {
  const int max = (1 << bits) - 1;
  switch (plane) {
    case 0:
      return (x * 3 + y * 5 + n * 7) * (bits > 8 ? 4 : 1) & max;
    case 1:
      return (x * 11 + n * 13 + 64) * (bits > 8 ? 4 : 1) & max;
    default:
      return (y * 17 + n * 3 + 128) * (bits > 8 ? 4 : 1) & max;
  }
}

int flat_luma(int n) {
  return 32 + 6 * n;
}

int frame_of_flat_luma(int value) {
  const int n = static_cast<int>(std::lround((value - 32) / 6.0));
  return std::abs(flat_luma(n) - value) <= 3 ? n : -1;
}

std::optional<std::string> encoder_unavailable(const ClipSpec& spec) {
  auto enc = open_encoder(spec, false);
  if (!enc) return enc.error();
  avcodec_free_context(&*enc);
  return std::nullopt;
}

namespace {

// A clip already written after this executable was built comes from the same ClipSpec: each ctest process
// reuses it instead of re-encoding it. Linux only (/proc/self/exe); elsewhere, always rewritten.
bool written_after_build(const std::filesystem::path& clip) {
#ifdef __linux__
  std::error_code ec;
  const auto exe = std::filesystem::last_write_time(std::filesystem::read_symlink("/proc/self/exe", ec), ec);
  if (ec) return false;
  const auto written = std::filesystem::last_write_time(clip, ec);
  return !ec && written > exe;
#else
  (void)clip;
  return false;
#endif
}

}  // namespace

std::expected<std::filesystem::path, std::string> write_clip(const ClipSpec& spec) {
  const std::filesystem::path dir = KIRARI_MEDIA_CLIP_DIR;
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) return fail(std::format("folder {}: {}", dir.string(), ec.message()));
  const std::filesystem::path path = dir / spec.name;
  if (written_after_build(path)) return path;
  // Tests run in parallel processes: each writes its own temporary.
  const std::filesystem::path temporary = dir / std::format("{}.{}.tmp", spec.name, std::random_device{}());
  {
    Writer writer(spec);  // closed before the rename
    if (auto written = writer.write(temporary); !written) return std::unexpected(written.error());
  }
  std::filesystem::rename(temporary, path, ec);
  if (ec && std::filesystem::exists(path)) {
    // Windows refuses to replace a file a reader holds open (FFmpeg opens it without FILE_SHARE_DELETE): the
    // clip already there comes from the same ClipSpec, published whole by a rename.
    std::filesystem::remove(temporary, ec);
    return path;
  }
  if (ec) return fail(std::format("rename: {}", ec.message()));
  return path;
}

std::expected<std::filesystem::path, std::string> join_clips(const std::string& name, const ClipSpec& first,
                                                             const ClipSpec& second) {
  const std::filesystem::path path = std::filesystem::path(KIRARI_MEDIA_CLIP_DIR) / name;
  const std::filesystem::path temporary =
      path.parent_path() / std::format("{}.{}.tmp", name, std::random_device{}());
  {
    std::ofstream out(temporary, std::ios::binary);
    for (const ClipSpec& spec : {first, second}) {
      const auto part = write_clip(spec);
      if (!part) return std::unexpected(part.error());
      out << std::ifstream(*part, std::ios::binary).rdbuf();
    }
    if (!out) return fail("joined clip");
  }
  std::error_code ec;
  std::filesystem::rename(temporary, path, ec);
  if (ec) return fail(std::format("rename: {}", ec.message()));
  return path;
}

}  // namespace kirari::media::test
