// Thread source (source.h) : vérification des liens, ouverture du décodeur vidéo, lancement de la boucle
// (source_loop.h).
#include "media/source.h"

#include <algorithm>
#include <format>
#include <utility>

#include "core/thread.h"
#include "core/thread_role.h"
#include "media/source_loop.h"

namespace kirari::media {
namespace {

std::unexpected<Refusal> refuse_link(std::string detail) {
  return std::unexpected(Refusal{RefusalCode::TrackUnavailable, std::move(detail)});
}

std::expected<void, Refusal> check_links(const SourceMedia& media, const SourceLinks& links) {
  if (links.frames == nullptr || links.listener == nullptr) {
    return std::unexpected(
        Refusal{RefusalCode::FieldMissing, "SourceLinks : frames et listener sont exigés"});
  }
  if (links.reserve_bytes < kMinReserveBytes || links.reserve_bytes > kMaxReserveBytes) {
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange,
                                   std::format("SourceLinks.reserve_bytes = {} hors de [{}, {}]",
                                               links.reserve_bytes, kMinReserveBytes, kMaxReserveBytes)});
  }
  for (const PacketRoute& route : links.packets) {
    const TrackInfo* track = media.demuxer.track(route.track);
    if (track == nullptr) return refuse_link(std::format("piste {} absente", route.track));
    if (track->kind != TrackKind::Audio && track->kind != TrackKind::Subtitle) {
      return refuse_link(std::format("piste {} : ni audio ni sous-titres", route.track));
    }
    if (route.sink == nullptr) return refuse_link(std::format("piste {} : puits nul", route.track));
    if (std::ranges::count(links.packets, route.track, &PacketRoute::track) > 1) {
      return refuse_link(std::format("piste {} routée deux fois", route.track));
    }
  }
  return {};
}

}  // namespace

std::expected<SourceMedia, Refusal> open_source(Demuxer demuxer, int video_track,
                                                const DecoderOptions& options) {
  const TrackInfo* track = demuxer.track(video_track);
  if (track == nullptr || track->kind != TrackKind::Video) {
    return refuse_link(std::format("piste {} : pas une piste vidéo", video_track));
  }
  auto decoder = VideoDecoder::open(*track, options);
  if (!decoder) return std::unexpected(decoder.error());
  return SourceMedia{
      .demuxer = std::move(demuxer), .decoder = std::move(*decoder), .video_track = video_track};
}

std::expected<std::unique_ptr<SourceThread>, Refusal> SourceThread::start(SourceMedia media,
                                                                          SourceLinks links,
                                                                          SourceInbox& inbox) {
  if (auto valid = check_links(media, links); !valid) return std::unexpected(valid.error());
  std::vector<int> wanted{media.video_track};
  for (const PacketRoute& route : links.packets) wanted.push_back(route.track);
  if (auto kept = media.demuxer.keep_only(wanted); !kept) return std::unexpected(kept.error());

  SourceListener* listener = links.listener;
  auto thread =
      start_thread("source", ThreadReport([listener](const Refusal& refusal) { listener->failed(refusal); }),
                   [loop = SourceLoop(std::move(media), std::move(links), inbox)](
                       const std::stop_token& stop, const ThreadReport& /*report*/) mutable {
                     set_thread_role(ThreadRole::Playback);  // devant la pré-analyse, qui décode aussi
                     loop.run(stop);
                   });
  if (!thread) return std::unexpected(std::move(thread.error()));
  std::unique_ptr<SourceThread> source(new SourceThread());
  source->thread_ = std::move(*thread);
  return source;
}

}  // namespace kirari::media
