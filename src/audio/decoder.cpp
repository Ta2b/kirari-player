// Audio decoding through libavcodec (decoder.h): stream description, packets and side data, frames converted
// to the queue format.
#include "audio/decoder.h"

#include <bit>
#include <climits>
#include <cstring>
#include <format>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/dict.h>
#include <libavutil/mem.h>
}

#include "av/av_error.h"
#include "av/input_whitelist.h"
#include "core/types.h"

namespace kirari::audio {

using av::av_error_text;
namespace {

// Timestamps go through libavcodec in microseconds.
constexpr AVRational kMicrosecondBase{1, 1'000'000};
constexpr int kMaxCodedChannels = 64;
// libavcodec counts in int, padding included.
constexpr std::size_t kMaxBytes = static_cast<std::size_t>(INT_MAX - AV_INPUT_BUFFER_PADDING_SIZE);

// Copies the stream's parameters into the decoder context.
std::expected<void, Refusal> describe_stream(AVCodecContext& context, const AudioCodecInfo& codec) {
  // 0: the container does not say the rate, the frames will (PcmConverter::configure).
  if ((codec.sample_rate != 0 && !source_rate_accepted(codec.sample_rate)) || codec.channels < 0 ||
      codec.channels > kMaxCodedChannels) {
    return refuse(
        RefusalCode::AudioDecodeFailed,
        std::format("stream \"{}\": {} channels at {} Hz", codec.codec, codec.channels, codec.sample_rate));
  }
  context.sample_rate = codec.sample_rate;
  if (codec.channel_mask != 0 && std::popcount(codec.channel_mask) == codec.channels) {
    av_channel_layout_from_mask(&context.ch_layout, codec.channel_mask);
  } else if (codec.channels > 0) {
    av_channel_layout_default(&context.ch_layout, codec.channels);
  }
  context.block_align = codec.block_align;
  context.bits_per_coded_sample = codec.bits_per_coded_sample;
  context.bit_rate = codec.bit_rate;
  context.pkt_timebase = kMicrosecondBase;
  if (codec.extradata.empty()) return {};
  if (codec.extradata.size() > kMaxBytes) {
    return refuse(RefusalCode::FieldOutOfRange, "audio extradata too large");
  }
  // libavcodec requires zero padding after the data, and frees it itself.
  context.extradata =
      static_cast<std::uint8_t*>(av_mallocz(codec.extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
  if (context.extradata == nullptr) return refuse(RefusalCode::AudioDecodeFailed, "out of memory");
  std::memcpy(context.extradata, codec.extradata.data(), codec.extradata.size());
  context.extradata_size = static_cast<int>(codec.extradata.size());
  return {};
}

}  // namespace

void AudioDecoder::Free::operator()(AVCodecContext* context) const {
  avcodec_free_context(&context);
}
void AudioDecoder::Free::operator()(AVPacket* packet) const {
  av_packet_free(&packet);
}
void AudioDecoder::Free::operator()(AVFrame* frame) const {
  av_frame_free(&frame);
}

AudioDecoder::AudioDecoder(PcmFormat output) : converter_(output) {}
AudioDecoder::AudioDecoder(AudioDecoder&&) noexcept = default;
AudioDecoder& AudioDecoder::operator=(AudioDecoder&&) noexcept = default;
AudioDecoder::~AudioDecoder() = default;

std::expected<AudioDecoder, Refusal> AudioDecoder::open(const AudioCodecInfo& codec, PcmFormat output) {
  const auto format = checked(output);
  if (!format) return std::unexpected(format.error());
  const AVCodecDescriptor* descriptor = avcodec_descriptor_get_by_name(codec.codec.c_str());
  const AVCodec* decoder = descriptor != nullptr ? avcodec_find_decoder(descriptor->id) : nullptr;
  if (decoder == nullptr || descriptor->type != AVMEDIA_TYPE_AUDIO) {
    return refuse(RefusalCode::AudioCodecUnavailable,
                  std::format("no audio decoder for \"{}\"", codec.codec));
  }

  AudioDecoder result(*format);
  result.context_.reset(avcodec_alloc_context3(decoder));
  result.packet_.reset(av_packet_alloc());
  result.frame_.reset(av_frame_alloc());
  if (!result.context_ || !result.packet_ || !result.frame_) {
    return refuse(RefusalCode::AudioDecodeFailed, "out of memory");
  }
  if (auto described = describe_stream(*result.context_, codec); !described) {
    return std::unexpected(described.error());
  }
  // The dynamic range compression coded in an AC-3 or E-AC-3 stream is not applied (drc_scale at 0, like
  // mpv): the dynamics the mixer intended stay whole. Other codecs ignore the option.
  AVDictionary* options = nullptr;
  av_dict_set(&options, "codec_whitelist", av::kAllowedDecoders, 0);  // av/input_whitelist.h
  if (decoder->id == AV_CODEC_ID_AC3 || decoder->id == AV_CODEC_ID_EAC3) {
    av_dict_set(&options, "drc_scale", "0", 0);
  }
  // A damaged FLAC frame is refused by its checksum, which libavcodec does not check by default: decoded all
  // the same, it is a burst of noise at full scale. The gap is filled like that of any lost packet.
  if (decoder->id == AV_CODEC_ID_FLAC) result.context_->err_recognition |= AV_EF_CRCCHECK | AV_EF_EXPLODE;
  const int open_error = avcodec_open2(result.context_.get(), decoder, &options);
  av_dict_free(&options);
  if (const int error = open_error; error < 0) {
    return refuse(RefusalCode::AudioDecodeFailed,
                  std::format("avcodec_open2 \"{}\": {}", codec.codec, av_error_text(error)));
  }
  return result;
}

std::expected<std::vector<PcmBlock>, Refusal> AudioDecoder::decode(const AudioPacket& packet) {
  if (packet.data.empty()) return std::vector<PcmBlock>{};  // an empty packet would mean "end of stream"
  if (packet.data.size() > kMaxBytes) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("audio packet of {} bytes", packet.data.size()));
  }
  av_packet_unref(packet_.get());
  if (av_new_packet(packet_.get(), static_cast<int>(packet.data.size())) < 0) {
    return refuse(RefusalCode::AudioDecodeFailed, "out of memory");
  }
  std::memcpy(packet_->data, packet.data.data(), packet.data.size());
  for (const AudioSideData& side : packet.side_data) {
    if (side.bytes.empty()) continue;
    // A memory refusal leaves the packet without its side data: the sound stays correct, without the
    // trimming.
    if (uint8_t* data = av_packet_new_side_data(packet_.get(), static_cast<AVPacketSideDataType>(side.type),
                                                side.bytes.size())) {
      std::memcpy(data, side.bytes.data(), side.bytes.size());
    }
  }
  packet_->pts = packet.pts_us.value_or(AV_NOPTS_VALUE);
  packet_->time_base = kMicrosecondBase;
  if (const int error = avcodec_send_packet(context_.get(), packet_.get()); error < 0) {
    return refuse(RefusalCode::AudioDecodeFailed,
                  std::format("packet \"{}\" refused: {}", context_->codec->name, av_error_text(error)));
  }
  return receive();
}

std::expected<std::vector<PcmBlock>, Refusal> AudioDecoder::drain() {
  if (const int error = avcodec_send_packet(context_.get(), nullptr); error < 0 && error != AVERROR_EOF) {
    return refuse(RefusalCode::AudioDecodeFailed, std::format("end of stream: {}", av_error_text(error)));
  }
  auto blocks = receive();
  avcodec_flush_buffers(context_.get());  // the decoder stays usable after a seek
  if (!blocks) return blocks;
  if (PcmBlock tail = converter_.drain(); tail.frames() > 0) blocks->push_back(std::move(tail));
  return blocks;
}

void AudioDecoder::flush() {
  avcodec_flush_buffers(context_.get());
  converter_.reset();
}

std::expected<std::vector<PcmBlock>, Refusal> AudioDecoder::receive() {
  std::vector<PcmBlock> blocks;
  for (;;) {
    const int error = avcodec_receive_frame(context_.get(), frame_.get());
    if (error == AVERROR(EAGAIN) || error == AVERROR_EOF) return blocks;
    if (error < 0) {
      return refuse(RefusalCode::AudioDecodeFailed,
                    std::format("decoding \"{}\": {}", context_->codec->name, av_error_text(error)));
    }
    std::optional<std::int64_t> pts;
    if (frame_->pts != AV_NOPTS_VALUE) pts = frame_->pts;
    auto block = converter_.convert(*frame_, pts);
    av_frame_unref(frame_.get());
    if (!block) return std::unexpected(block.error());
    if (block->frames() > 0) blocks.push_back(std::move(*block));
  }
}

}  // namespace kirari::audio
