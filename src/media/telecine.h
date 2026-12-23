// An interlaced 29.97 fps stream is either 3:2 telecine (an anime at 23.976 fps, two fields of a film image
// mixed with those of its neighbors) or real 30i (CGI, credits, live). Inverse telecine (fieldmatch, bwdif,
// decimate) drops one image out of five by construction: right for the former, judder for the latter. The
// choice is therefore made on a measurement, not on the rate.
//
// In a 2:3, the images (T1 B1) (T2 B2) (T2 B3) (T3 D…) repeat exactly one field from one image to the next
// (twice per five-image cycle) while the other field moves: an identical field and its same-parity neighbor
// different. A real 30i does not have this event: its two fields move together or stay together.
//
// A soft telecine (pulldown.h) codes the same film whole, and its headers say it: they are read first,
// without decoding.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "media/demuxer.h"
#include "media/field_alignment.h"
#include "media/track.h"

namespace kirari::media {

class TelecineMeter {
 public:
  enum class Verdict : std::uint8_t {
    Unknown,   // too few images, too little motion, or a ratio in between: the earlier choice
    Telecine,  // fields repeated while the other one moves
    Native,    // no repeated field: real 30i
  };
  // An image against the previous one.
  enum class Change : std::uint8_t {
    Unknown,   // the first one, or an unreadable format
    Still,     // nothing moved
    Moved,     // both fields moved
    Repeated,  // one field is repeated and the other moved
  };
  struct Count {
    int compared = 0;  // images compared with their previous one
    int moving = 0;    // where at least one field moved
    int repeats = 0;   // Change::Repeated
    void add(Change change);
    Verdict verdict() const;
  };

  // The luma plane of an interlaced image: `sample_bytes` bytes (1 or 2, little-endian) per sample, `bits`
  // useful bits (8, 10, 12, 16).
  Change push(const std::uint8_t* luma, std::ptrdiff_t stride, int width, int height, int sample_bytes,
              int bits);
  Verdict verdict() const { return count_.verdict(); }
  int compared() const { return count_.compared; }
  int moving() const { return count_.moving; }
  int repeats() const { return count_.repeats; }

 private:
  std::vector<std::uint16_t> top_;  // samples of the even lines of the previous image
  std::vector<std::uint16_t> bottom_;
  Count count_;
};

// Measures `demuxer`'s video track: a few seconds decoded in software around the first quarter of the file.
// The demuxer is then put back at the start. std::nullopt: inconclusive (file too short, decoder failing,
// image without motion), playback then keeps its earlier choice.
std::optional<bool> measure_telecine(Demuxer& demuxer, const TrackInfo& track);

// The same read, with the two verdicts of an interlaced track: telecine or not (like measure_telecine), and
// fields from the same instant or not (FieldAlignmentMeter). std::nullopt: inconclusive.
struct InterlaceMeasure {
  std::optional<bool> telecine;
  std::optional<bool> aligned;
};
InterlaceMeasure measure_interlace(Demuxer& demuxer, const TrackInfo& track);

// What the picture headers say, a few seconds around the first quarter of the file.
struct PulldownFlags {
  int pictures = 0;
  int repeating = 0;   // whole images that show a field again: one in two of a soft telecine
  int interlaced = 0;  // pictures of two fields
  // A picture header, as FFmpeg's parser reads it: two fields rather than a whole image, and how many fields
  // it shows beyond the first.
  void add(bool two_fields, int extra_fields);
  bool soft_telecine() const;
  bool has_interlaced() const;
};
// Reads them without decoding, and puts the demuxer back at the start. Nothing on a track that is not at
// 29.97 fps, or whose codec has no such flag.
PulldownFlags measure_pulldown(Demuxer& demuxer, const TrackInfo& track);

// Before opening the decoder of `video_track`: measures the fields of a track at 29.97 fps, and corrects what
// its container made us assume. Playback and the shot pre-analysis both go through it: they must take the
// same images out of the fields.
void settle_fields(Demuxer& demuxer, int video_track);
// The same without measuring: known is this track as settle_fields left it at an earlier opening of the file.
void settle_fields_as(Demuxer& demuxer, const TrackInfo& known);

}  // namespace kirari::media
