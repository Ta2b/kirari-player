// L'audio d'un fichier lu à part (audio_read.h) : sortie mono 8 kHz par libswresample.
#include "app/play/session/audio_read.h"

#include <array>

#include "app/play/player/bridges.h"
#include "audio/decoder.h"
#include "audio/fingerprint.h"
#include "core/thread_role.h"

namespace kirari::app::play {

std::expected<OpenedAudio, Refusal> open_audio(const std::filesystem::path& file) {
  set_thread_role(ThreadRole::Background);
  auto demuxer = media::Demuxer::open(file, {.attachments = false});
  if (!demuxer) return std::unexpected(std::move(demuxer.error()));
  const media::TrackInfo* track = nullptr;
  for (const media::TrackInfo& candidate : demuxer->tracks())
    if (candidate.kind == media::TrackKind::Audio && audio_codec_info(candidate)) {
      track = &candidate;
      break;
    }
  if (track == nullptr) return refuse(RefusalCode::TrackUnavailable, "aucune piste audio décodable");
  const media::TrackInfo audio_track = *track;
  const std::array<int, 1> keep{audio_track.index};
  if (auto ok = demuxer->keep_only(keep); !ok) return std::unexpected(std::move(ok.error()));
  return OpenedAudio{std::move(*demuxer), audio_track};
}

std::expected<void, Refusal> decode_each(media::Demuxer& demuxer, const media::TrackInfo& track,
                                         std::int64_t from_us, std::int64_t to_us,
                                         const std::stop_token& stop,
                                         const std::function<void(std::span<const float>)>& each) {
  auto codec = audio_codec_info(track);
  if (!codec) return std::unexpected(std::move(codec.error()));
  auto decoder = audio::AudioDecoder::open(
      *codec, audio::PcmFormat{.sample_rate = audio::kFingerprintRate, .channels = 1});
  if (!decoder) return std::unexpected(std::move(decoder.error()));
  if (from_us > 0) {
    if (auto placed = demuxer.seek_file(from_us, track.index); !placed)
      return std::unexpected(std::move(placed.error()));
  }
  const auto wanted =
      static_cast<std::size_t>(static_cast<double>(to_us - from_us) * audio::kFingerprintRate / 1'000'000.0);
  std::size_t given = 0;
  const auto keep = [&](std::vector<audio::PcmBlock>&& blocks) {
    for (audio::PcmBlock& block : blocks) {
      block.drop_before(from_us, audio::kFingerprintRate);
      const std::size_t take = std::min(block.samples.size(), wanted - given);
      if (take == 0) return;
      each(std::span<const float>(block.samples).first(take));
      given += take;
    }
  };
  while (given < wanted) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "lecture de l'audio interrompue");
    auto packet = demuxer.read();
    if (!packet) return std::unexpected(std::move(packet.error()));
    if (!*packet) {  // fin du fichier
      if (auto rest = decoder->drain()) keep(std::move(*rest));
      break;
    }
    if ((*packet)->track != track.index) continue;
    auto blocks = decoder->decode(audio_packet(**packet));
    if (!blocks) continue;  // un paquet abîmé n'arrête pas la lecture
    keep(std::move(*blocks));
  }
  return {};
}

std::expected<std::vector<float>, Refusal> decode_span(media::Demuxer& demuxer, const media::TrackInfo& track,
                                                       std::int64_t from_us, std::int64_t to_us,
                                                       const std::stop_token& stop) {
  std::vector<float> mono;
  mono.reserve(
      static_cast<std::size_t>(static_cast<double>(to_us - from_us) * audio::kFingerprintRate / 1'000'000.0));
  auto read = decode_each(demuxer, track, from_us, to_us, stop, [&](std::span<const float> samples) {
    mono.insert(mono.end(), samples.begin(), samples.end());
  });
  if (!read) return std::unexpected(std::move(read.error()));
  return mono;
}

}  // namespace kirari::app::play
