// The rewriting of a copied track (track_rewrite.h), by FFmpeg's decoders and encoders of these formats.
#include "export/track_rewrite.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

extern "C" {
#include <libavutil/channel_layout.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
}

#include "core/log.h"

namespace kirari::exporter {
namespace {

// What FFmpeg's own converter gives the encoder: a line of an MP4 holds 64 KiB, before its tags.
constexpr std::size_t kTextBytes = std::size_t{1} << 20U;

// The style of an MP4's track names the font and the size of the tool that made it. SubRip has no style: each
// line would carry them in a tag, over what the player's user chose. FFmpeg's default, which its encoder does
// not write, takes their place; the bold, the italic and the colour stay.
std::string without_font(std::string header) {
  constexpr std::string_view kStyle = "Style: Default,";
  const std::size_t style = header.find(kStyle);
  if (style == std::string::npos) return header;
  const std::size_t font = style + kStyle.size();
  const std::size_t size = header.find(',', font);
  const std::size_t end = size == std::string::npos ? size : header.find(',', size + 1);
  if (end != std::string::npos) header.replace(font, end - font, "Arial,16");
  return header;
}

std::unexpected<Refusal> refused(const char* what, int err) {
  return refuse_av(RefusalCode::EncodeFailed, what, err);
}

}  // namespace

std::expected<TrackRewrite, Refusal> TrackRewrite::open(const AVStream& source, TrackCopy how) {
  const AVCodecParameters& par = *source.codecpar;
  const bool sound = how == TrackCopy::Pcm;
  const AVCodecID written = !sound                            ? AV_CODEC_ID_SUBRIP
                            : par.format == AV_SAMPLE_FMT_S16 ? AV_CODEC_ID_PCM_S16LE
                                                              : AV_CODEC_ID_PCM_S24LE;
  const AVCodec* decoder = avcodec_find_decoder(par.codec_id);
  const AVCodec* encoder = avcodec_find_encoder(written);
  if (decoder == nullptr || encoder == nullptr) return refused("rewritten track", AVERROR_DECODER_NOT_FOUND);
  TrackRewrite r;
  r.time_base_ = source.time_base;
  r.decoder_.reset(avcodec_alloc_context3(decoder));
  r.encoder_.reset(avcodec_alloc_context3(encoder));
  r.frame_.reset(av_frame_alloc());
  r.made_.reset(av_packet_alloc());
  if (!r.decoder_ || !r.encoder_ || !r.frame_ || !r.made_) return refused("rewritten track", AVERROR(ENOMEM));
  if (const int err = avcodec_parameters_to_context(r.decoder_.get(), &par); err < 0)
    return refused("rewritten track: parameters", err);
  r.decoder_->pkt_timebase = source.time_base;
  if (const int err = avcodec_open2(r.decoder_.get(), decoder, nullptr); err < 0)
    return refused("rewritten track: decoder", err);
  AVCodecContext& to = *r.encoder_;
  if (sound) {
    to.sample_fmt = static_cast<AVSampleFormat>(par.format);
    to.sample_rate = par.sample_rate;
    to.time_base = {1, par.sample_rate};
    if (const int err = av_channel_layout_copy(&to.ch_layout, &par.ch_layout); err < 0)
      return refused("rewritten track: channels", err);
  } else {
    const AVCodecContext& from = *r.decoder_;
    const std::string header = without_font(
        std::string(from.subtitle_header, from.subtitle_header + std::max(from.subtitle_header_size, 0)));
    to.time_base = kMicroseconds;
    to.subtitle_header = static_cast<std::uint8_t*>(av_mallocz(header.size() + 1));
    if (to.subtitle_header == nullptr) return refused("rewritten track", AVERROR(ENOMEM));
    std::ranges::copy(header, to.subtitle_header);
    to.subtitle_header_size = static_cast<int>(header.size());
    r.text_.resize(kTextBytes);
  }
  if (const int err = avcodec_open2(&to, encoder, nullptr); err < 0)
    return refused("rewritten track: encoder", err);
  return r;
}

std::expected<void, Refusal> TrackRewrite::describe(AVCodecParameters& out) const {
  if (const int err = avcodec_parameters_from_context(&out, encoder_.get()); err < 0)
    return refused("rewritten track: parameters", err);
  return {};
}

bool TrackRewrite::rewrite_sound(const AVPacket& packet) {
  av_frame_unref(frame_.get());
  if (avcodec_send_packet(decoder_.get(), &packet) < 0 ||
      avcodec_receive_frame(decoder_.get(), frame_.get()) < 0 || frame_->nb_samples <= 0)
    return false;
  // The file announces one format: sound that changes it on the way does not go in.
  if (frame_->format != encoder_->sample_fmt || frame_->sample_rate != encoder_->sample_rate ||
      av_channel_layout_compare(&frame_->ch_layout, &encoder_->ch_layout) != 0) {
    if (!std::exchange(changed_, true))
      log_channel("export")->warn("copied sound in another format from here on, left out: {} Hz, {} channels",
                                  frame_->sample_rate, frame_->ch_layout.nb_channels);
    return false;
  }
  if (avcodec_send_frame(encoder_.get(), frame_.get()) < 0 ||
      avcodec_receive_packet(encoder_.get(), made_.get()) < 0)
    return false;
  made_->duration = av_rescale_q(frame_->nb_samples, {1, frame_->sample_rate}, time_base_);
  return true;
}

bool TrackRewrite::rewrite_text(const AVPacket& packet) {
  AVSubtitle lines{};
  int found = 0;
  if (avcodec_decode_subtitle2(decoder_.get(), &lines, &found, &packet) < 0 || found == 0) return false;
  const int bytes =
      avcodec_encode_subtitle(encoder_.get(), text_.data(), static_cast<int>(text_.size()), &lines);
  avsubtitle_free(&lines);
  if (bytes <= 0 || av_new_packet(made_.get(), bytes) < 0) return false;
  std::copy_n(text_.data(), bytes, made_->data);
  made_->duration = packet.duration;
  return true;
}

bool TrackRewrite::rewrite(AVPacket& packet) {
  av_packet_unref(made_.get());
  if (!(text_.empty() ? rewrite_sound(packet) : rewrite_text(packet))) return false;
  made_->pts = packet.pts;
  made_->dts = packet.dts;
  made_->flags = AV_PKT_FLAG_KEY;
  made_->stream_index = packet.stream_index;
  av_packet_unref(&packet);
  av_packet_move_ref(&packet, made_.get());
  return true;
}

}  // namespace kirari::exporter
