// The curve given beside the images (signalled_color.h).
#include "media/signalled_color.h"

#include <array>
#include <optional>
#include <tuple>

#include "media/log.h"
#include "media/video_decoder.h"

namespace kirari::media {
namespace {

bool hdr_curve(const ColorInfo& color) {
  return color.transfer == Transfer::Pq || color.transfer == Transfer::Hlg;
}

// The first image comes out behind the reordering of the codec and one image of delay (VideoDecoder).
constexpr int kMaxPackets = 40;

std::optional<ColorInfo> first_color(Demuxer& demuxer, const TrackInfo& track) {
  const std::array<int, 1> keep{track.index};
  if (!demuxer.keep_only(keep)) return std::nullopt;
  auto decoder =
      VideoDecoder::open(track, {.attempts = {HwApi::Software}, .threads = background_decoder_threads()});
  if (!decoder) return std::nullopt;
  for (int packets = 0; packets < kMaxPackets && !decoder->drained();) {
    auto frame = decoder->receive();
    if (!frame) return std::nullopt;
    if (*frame) return (*frame)->color;
    auto packet = demuxer.read();
    if (!packet) return std::nullopt;
    if (!*packet) {
      if (!decoder->send_end()) return std::nullopt;
    } else if ((*packet)->track == track.index) {
      ++packets;
      if (!decoder->send(**packet)) return std::nullopt;
    }
  }
  return std::nullopt;
}

}  // namespace

void settle_color(Demuxer& demuxer, int video_track) {
  const TrackInfo* track = demuxer.track(video_track);
  if (track == nullptr || track->frame_color) return;
  const std::optional<ColorInfo> tagged = track_color(*track);
  if (!tagged || tagged->primaries != Primaries::Bt2020 || hdr_curve(*tagged)) return;
  const std::optional<ColorInfo> seen = first_color(demuxer, *track);
  std::ignore = demuxer.seek_file(0, video_track);
  if (!seen || !hdr_curve(*seen)) return;
  make_logger()->info("track {}: HDR curve given beside the images, not in the tags", video_track);
  demuxer.set_frame_color(video_track, *seen);
}

std::optional<HdrMetadata> image_hdr_metadata(Demuxer& demuxer, int video_track) {
  const TrackInfo* track = demuxer.track(video_track);
  if (track == nullptr) return std::nullopt;
  const std::optional<ColorInfo> seen = first_color(demuxer, *track);
  std::ignore = demuxer.seek_file(0, video_track);
  return seen ? seen->hdr : std::nullopt;
}

}  // namespace kirari::media
