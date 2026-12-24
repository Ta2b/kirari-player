// A whole video file, as the player opens one: the container through Demuxer, its picture through the
// software decoder, to the end then again after a seek. FFmpeg's demuxers and decoders are its own; what is
// checked is that the player's code around them (tracks, chapters, timestamps, keyframe search, frame
// conversion) holds on what they let through.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <utility>

#include "core/frame.h"
#include "fuzz_check.h"
#include "fuzz_folder.h"
#include "fuzz_targets.h"
#include "media/demuxer.h"
#include "media/hw_api.h"
#include "media/video_bounds.h"
#include "media/video_decoder.h"

namespace media = kirari::media;

namespace {

// A forged file can promise more than it holds: enough for the whole corpus, which is a second long.
constexpr int kMaxPackets = 400;
constexpr int kMaxFrames = 60;

// The frames waiting in the decoder; false when it refuses, which ends the reading as in playback.
bool take_frames(media::VideoDecoder& decoder, int& frames) {
  while (frames < kMaxFrames) {
    auto received = decoder.receive();
    if (!received) return false;
    if (!*received) return true;
    const kirari::DecodedFrame& frame = **received;
    ++frames;
    kirari::fuzz::require(
        frame.width > 0 && frame.height > 0 && !media::video_out_of_bounds(frame.width, frame.height),
        "a decoded frame is within the bounds of a playable video");
    kirari::fuzz::require(frame.data != nullptr && frame.data->plane_count() > 0, "a frame has its planes");
    for (int plane = 0; plane < frame.data->plane_count(); ++plane)
      kirari::fuzz::require(!frame.data->host_plane(plane).empty(), "a plane is in host memory");
  }
  return true;
}

void read_through(media::Demuxer& demuxer, media::VideoDecoder* decoder, int track) {
  int frames = 0;
  for (int packets = 0; packets < kMaxPackets && frames < kMaxFrames; ++packets) {
    auto packet = demuxer.read();
    if (!packet) return;
    if (!*packet) break;
    if (decoder == nullptr || (*packet)->track != track) continue;
    if (!decoder->send(**packet) || !take_frames(*decoder, frames)) return;
  }
  if (decoder != nullptr && decoder->send_end()) (void)take_frames(*decoder, frames);
}

}  // namespace

int kirari::fuzz::container(const std::uint8_t* data, std::size_t size) {
  static const Folder folder("container");
  const std::filesystem::path path = folder.path() / "vidéo.mkv";
  write_file(path, std::as_bytes(std::span(data, size)));
  auto demuxer = media::Demuxer::open(path);
  if (!demuxer) return 0;
  for (const media::Chapter& chapter : demuxer->chapters())
    require(chapter.end_us >= chapter.start_us, "a chapter ends after its start");
  const auto video = std::ranges::find(demuxer->tracks(), media::TrackKind::Video, &media::TrackInfo::kind);
  std::optional<media::VideoDecoder> decoder;
  int track = -1;
  if (video != demuxer->tracks().end()) {
    track = video->index;
    auto opened = media::VideoDecoder::open(*video, {.attempts = {media::HwApi::Software}, .threads = 1});
    if (opened) decoder.emplace(std::move(*opened));
  }
  media::VideoDecoder* pictures = decoder ? &*decoder : nullptr;
  read_through(*demuxer, pictures, track);
  if (track < 0 || !demuxer->seek(demuxer->duration_us() / 2, track, media::SeekTarget::PreviousKeyframe))
    return 0;
  if (pictures != nullptr) pictures->flush();
  read_through(*demuxer, pictures, track);
  return 0;
}
