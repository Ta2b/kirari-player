// Which of a source's tracks an exported file holds: copied as they are, rewritten without loss when the
// container does not take what the source stores (track_rewrite.h), or left out. The Export tab says it
// before the export, the mux applies it. FFmpeg stays out of this header.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "export/container.h"

struct AVCodecParameters;

namespace kirari::exporter {

enum class TrackCopy : std::uint8_t {
  LeftOut,
  AsIs,
  Pcm,     // the LPCM of a Blu-ray or a DVD: the same samples in the PCM the containers take
  SubRip,  // the text of an MP4 (mov_text), its bold, italic and colour kept
};

// A track as the source's container describes it, besides the exported video.
struct SourceTrack {
  const AVCodecParameters* codec = nullptr;  // null: an attachment the reader did not copy
  bool cover = false;                        // an attached picture
  bool attachment = false;                   // a file, with its name and its type
  std::string_view filename;
  std::string_view mime_type;
};

TrackCopy track_copy(Container container, const SourceTrack& track);
// What a track left out is called on screen: "audio truehd", "cover image", "attachments".
std::string left_out_name(const SourceTrack& track);
// The MIME type of a font, from its extension, for an attachment that says none; empty for another file.
std::string_view font_mime_type(std::string_view filename);

}  // namespace kirari::exporter
