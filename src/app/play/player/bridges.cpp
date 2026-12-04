// Raccords de media vers audio et subs : le contrat est dans bridges.h ; ici, la lecture des paramètres
// FFmpeg et du format mov_text (tx3g).
#include "app/play/player/bridges.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <string>
#include <utility>

extern "C" {
#include <libavcodec/codec_desc.h>
#include <libavcodec/codec_par.h>
#include <libavcodec/packet.h>
}

#include "core/frame.h"

namespace kirari::app::play {

std::expected<audio::AudioCodecInfo, Refusal> audio_codec_info(const media::TrackInfo& track) {
  if (track.kind != media::TrackKind::Audio || !track.parameters) {
    return std::unexpected(
        Refusal{RefusalCode::TrackUnavailable, std::format("piste {} : pas audio", track.index)});
  }
  const AVCodecParameters& par = track.parameters->av();
  const AVCodecDescriptor* descriptor = avcodec_descriptor_get(par.codec_id);
  if (descriptor == nullptr) {
    return std::unexpected(Refusal{
        RefusalCode::AudioCodecUnavailable,
        std::format("piste {} : codec {} inconnu de FFmpeg", track.index, static_cast<int>(par.codec_id))});
  }
  audio::AudioCodecInfo info{
      .codec = descriptor->name,
      .sample_rate = par.sample_rate,
      .channels = par.ch_layout.nb_channels,
      .channel_mask = par.ch_layout.order == AV_CHANNEL_ORDER_NATIVE ? par.ch_layout.u.mask : 0,
      .block_align = par.block_align,
      .bits_per_coded_sample = par.bits_per_coded_sample,
      .bit_rate = par.bit_rate};
  const auto extra = track.parameters->extradata();
  info.extradata.resize(extra.size());
  if (!extra.empty()) std::memcpy(info.extradata.data(), extra.data(), extra.size());  // C18-11
  return info;
}

void AudioBridge::select(int track, std::uint32_t from_epoch) {
  const std::scoped_lock lock(mutex_);
  undo_track_ = track_;
  undo_previous_ = previous_;
  undo_switch_epoch_ = switch_epoch_;
  previous_ = track_;
  track_ = track;
  switch_epoch_ = from_epoch;
}

void AudioBridge::undo_select() {
  const std::scoped_lock lock(mutex_);
  track_ = undo_track_;
  previous_ = undo_previous_;
  switch_epoch_ = undo_switch_epoch_;
}

int AudioBridge::track_for(std::uint32_t epoch) const {
  const std::scoped_lock lock(mutex_);
  return epoch >= switch_epoch_ ? track_ : previous_;
}

audio::AudioPacket audio_packet(const media::Packet& packet) {
  const auto bytes = packet.data();
  audio::AudioPacket out{.pts_us = known_pts(packet.pts_us), .epoch = packet.epoch};
  out.data.resize(bytes.size());
  if (!bytes.empty()) std::memcpy(out.data.data(), bytes.data(), bytes.size());  // C18-11 : un bloc
  if (packet.av) {
    for (int i = 0; i < packet.av->side_data_elems; ++i) {
      const AVPacketSideData& side = packet.av->side_data[i];
      if (side.type != AV_PKT_DATA_SKIP_SAMPLES && side.type != AV_PKT_DATA_NEW_EXTRADATA &&
          side.type != AV_PKT_DATA_PARAM_CHANGE) {
        continue;
      }
      out.side_data.push_back({.type = static_cast<int>(side.type),
                               .bytes = std::vector<std::uint8_t>(side.data, side.data + side.size)});
    }
  }
  // A16-14 : la source dit où la lecture reprend, même quand le seek a échoué et qu'elle revient en arrière.
  out.discard_before_us = packet.discard_before_us;
  return out;
}

bool AudioBridge::try_push(media::Packet&& packet) {
  if (packet.track != track_for(packet.epoch)) return true;  // une autre piste : écartée
  return audio_.push_packet(audio_packet(packet));
}

std::expected<subs::SelectTrack, Refusal> subtitle_track(const media::TrackInfo& track, std::uint32_t id) {
  if (track.kind != media::TrackKind::Subtitle || !track.parameters) {
    return std::unexpected(
        Refusal{RefusalCode::TrackUnavailable, std::format("piste {} : pas de sous-titres", track.index)});
  }
  if (track.codec == "ass" || track.codec == "ssa") {
    const auto extra = track.parameters->extradata();
    std::string header(extra.size(), '\0');
    if (!extra.empty()) std::memcpy(header.data(), extra.data(), extra.size());
    return subs::SelectTrack{.id = id, .source = subs::AssStream{.header = std::move(header)}};
  }
  // mov_text (MP4) : le texte derrière sa longueur, relu par SubsBridge ; WebVTT : le texte de la réplique
  // (A18-15). Les balises de style de l'un et de l'autre ne sont pas rendues.
  if (track.codec == "subrip" || track.codec == "text" || track.codec == "srt" || track.codec == "mov_text" ||
      track.codec == "webvtt") {
    return subs::SelectTrack{.id = id, .source = subs::TextStream{}};
  }
  return std::unexpected(
      Refusal{RefusalCode::TrackUnavailable,
              std::format("piste {} : sous-titres {} non pris en charge", track.index, track.codec)});
}

std::span<const std::byte> mov_text_payload(std::span<const std::byte> packet) {
  // tx3g (ISO 14496-17) : une longueur sur deux octets, gros-boutiste, puis le texte en UTF-8, puis les
  // boîtes de style, laissées de côté.
  if (packet.size() < 2) return {};
  const std::size_t length =
      (std::to_integer<std::size_t>(packet[0]) << 8U) | std::to_integer<std::size_t>(packet[1]);
  return packet.subspan(2, std::min(length, packet.size() - 2));
}

AttachedFonts attached_fonts(std::span<const media::TrackInfo> tracks, std::size_t max_bytes) {
  AttachedFonts out;
  std::size_t total = 0;
  for (const media::TrackInfo& track : tracks) {
    if (!media::is_font(track) || !track.parameters) continue;
    const auto extra = track.parameters->extradata();
    if (extra.size() > max_bytes - total) {
      ++out.dropped;
      continue;
    }
    total += extra.size();
    out.fonts.push_back(subs::AttachFont{.name = track.filename, .data = {extra.begin(), extra.end()}});
  }
  return out;
}

subs::TrackPacket subs_packet(const media::Packet& packet, bool mov_text) {
  auto bytes = packet.data();
  if (mov_text) bytes = mov_text_payload(bytes);
  subs::TrackPacket out{.track = subs_track_id(packet.track),
                        .packet = {.start_us = packet.pts_us, .duration_us = packet.duration_us, .data = {}}};
  out.packet.data.assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  return out;
}

bool SubsBridge::try_push(media::Packet&& packet) {
  if (packet.track != track_.load()) return true;  // piste non choisie : écartée
  if (packet.pts_us == kNoPts) return true;        // sans instant, rien à afficher : écarté
  if (inbox_->try_push(subs_packet(packet, std::ranges::contains(mov_text_, packet.track)))) return true;
  refused_.store(true);
  return false;
}

}  // namespace kirari::app::play
