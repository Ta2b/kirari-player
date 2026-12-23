// The subs thread's mailbox and its messages.
//
// Protocol:
// - RenderRequest: render asks for the subtitle image of an output pts; one answer per request, in order, at
//   most kMaxPendingRequests in progress.
// - SelectTrack: app (external track, none) or media (container track) chooses the track; packets of another
//   track are ignored.
// - TrackPacket: media delivers a packet of the chosen track.
// - AttachFont: media delivers an attached font, valid for all tracks, preferably before SelectTrack
//   (otherwise the renderer is recreated once). For these two messages, if the bound is reached, the producer
//   retries later.
// - Command: cmd::Quit ends the loop; the others do not concern subs.
// - Flush{e}: requests of epoch < e are dropped without an answer; e increases. The track's events stay:
//   libass discards the duplicates seen again.
// - AtlasReturned: an atlas has no reader left and goes back into the reserve.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "core/inbox.h"
#include "core/messages.h"
#include "subs/subtitle_frame.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_track.h"

namespace kirari::subs {

struct NoTrack {};
struct AssStream {
  std::string header;  // the container's CodecPrivate
};
struct TextStream {
  TextMarkup markup = TextMarkup::Srt;
};
struct ExternalFile {
  std::filesystem::path path;  // external_script(path)
  // What the name adds to the video's (".fr.forced"), where the encoding is read; nothing: not known.
  std::optional<std::string> tags = std::nullopt;
};
using TrackSource = std::variant<NoTrack, AssStream, TextStream, ExternalFile>;

struct SelectTrack {
  std::uint32_t id = 0;  // chosen by the sender, carried by the packets of this track
  TrackSource source;
};

struct TrackPacket {
  std::uint32_t track = 0;
  SubtitlePacket packet;
};

struct AttachFont {
  std::string name;  // attachment name
  std::vector<std::byte> data;
};

struct AtlasReturned {
  std::unique_ptr<SubtitleAtlas> atlas;
};

using SubsInbox = Inbox<RenderRequest, SelectTrack, TrackPacket, AttachFont, Command, Flush, AtlasReturned>;

// Bounds, in type order. AtlasReturned cannot overflow: there are never more than kMaxAtlasesInFlight
// atlases.
inline constexpr SubsInbox::Bounds kSubsInboxBounds{kMaxPendingRequests, 4, 1024, 64, 16, 4,
                                                    kMaxAtlasesInFlight};

}  // namespace kirari::subs
