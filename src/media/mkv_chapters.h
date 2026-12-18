// The Matroska chapters FFmpeg flattens without saying so: an ordered edition (EditionFlagOrdered, the
// playback order is not the file's) or chapters linked to other segments (ChapterSegmentUID: credits in a
// separate file, fansub BD releases from 2008 to 2014). The player plays the parts of an ordered edition that
// are in the file; it recognizes the others to report them.
#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <vector>

namespace kirari::media {

// A part of an ordered edition, in µs on the segment's timeline (not yet the Demuxer's).
struct ChapterPart {
  static constexpr std::int64_t kToEnd = std::numeric_limits<std::int64_t>::max();
  std::int64_t start_us = 0;
  std::int64_t end_us = kToEnd;  // without ChapterTimeEnd: until the end of the file
};

struct ChapterLayout {
  bool ordered = false;  // an edition with EditionFlagOrdered = 1
  bool linked = false;   // a chapter that points to another segment
  // The played edition (the one with EditionFlagDefault, otherwise the first), if it is ordered: its enabled
  // chapters from this file, in the edition's order. Those from another segment are not included.
  std::vector<ChapterPart> parts;
  bool plain() const { return !ordered && !linked; }
};

// The bytes of a file, read at a given position. The demuxer plugs FFmpeg's AVIOContext into it so that the
// interruption (closing the video) also reaches this read.
class ByteSource {
 public:
  virtual ~ByteSource() = default;
  virtual std::uint64_t size() = 0;
  // Fills `out` from `offset`; false if one of the reads fails or goes past the end.
  virtual bool read(std::uint64_t offset, std::span<std::uint8_t> out) = 0;
};

// Reads the source's Chapters element (through the SeekHead, or by walking the segment up to the first
// Cluster).
ChapterLayout read_chapter_layout(ByteSource& source);

// Reads the file's Chapters element (through the SeekHead, or by walking the segment up to the first
// Cluster). A file that is not Matroska, unreadable or without chapters: a simple layout.
ChapterLayout read_chapter_layout(const std::filesystem::path& path);

}  // namespace kirari::media
