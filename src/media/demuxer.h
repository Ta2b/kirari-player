// Demuxing a file with libavformat: tracks, chapters, packets, seek.
//
// All timestamps come out in microseconds from the start of the file (the container's start_time), including
// in the shared AVPacket: a decoder sets pkt_timebase to 1/1,000,000 and its images come out in the same
// scale.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

#include "core/types.h"
#include "media/mkv_chapters.h"
#include "media/packet.h"
#include "media/track.h"

namespace kirari::media {

enum class SeekTarget : std::uint8_t {
  // Keyframe displayed at or before the target, the basis of the exact seek: all images from the target to
  // the end decode from it, even if the container's index is in dts (MP4 with B-frames) or the GOP is open.
  PreviousKeyframe,
  NearestKeyframe,  // closest keyframe, before or after: fast seek
};

// For the tests: from packet `after_packets`, the next `count` reads of the file fail with `error`, like a
// hesitating disk or network share.
struct ReadFault {
  std::uint64_t after_packets = 0;
  int count = 0;
  int error = 0;
  // True: the error is set in the AVIOContext and the read returns AVERROR_EOF, as an MP4 demuxer does after
  // an I/O error.
  bool sticky_eof = false;
  // Cumulated wait beyond which an I/O error ends playback; 0: the player's value.
  int io_budget_ms = 0;
};

struct OpenOptions {
  // False: attachments (fonts) are neither described nor copied. For side reads (subtitles ahead,
  // pre-analysis, still images) that have no use for them.
  bool attachments = true;
};

class Demuxer {
 public:
  // stop: a stop requested during opening (closing the video) interrupts it like interrupt(); opening a file
  // on a silent share does not hold up the closing.
  static std::expected<Demuxer, Refusal> open(const std::filesystem::path& path, OpenOptions options = {},
                                              std::stop_token stop = {});

  Demuxer(Demuxer&&) noexcept;
  Demuxer& operator=(Demuxer&&) noexcept;
  ~Demuxer();

  // Video, audio, subtitle and attachment tracks; data streams are left out.
  const std::vector<TrackInfo>& tracks() const;
  const std::vector<Chapter>& chapters() const;
  // Matroska: an ordered edition or linked chapters, which chapters() flattens.
  ChapterLayout chapter_layout() const;
  const TrackInfo* track(int index) const;  // nullptr si absente
  std::int64_t duration_us() const;         // 0 si inconnue

  // The telecine measurement (media/telecine.h) settles what the rate alone had assumed. False: the track is
  // real 30i, deinterlaced without dropping an image and at its original rate (29.97 fps).
  void set_inverse_telecine(int index, bool telecine);
  // The track's fields are from the same instant (measured): fieldmatch before bwdif.
  void set_field_match(int index, bool match);

  // Reads only these tracks from now on; the container skips the others.
  std::expected<void, Refusal> keep_only(std::span<const int> tracks);

  // Makes the current read or seek and all following ones fail, from any thread: closing does not stay stuck
  // on a network share that no longer answers. No way back; the Demuxer is only good for destruction.
  void interrupt();

  // Next packet in file order; std::nullopt at the end of the file. A read error is retried; if it lasts, the
  // refusal is `recoverable`: the rest of the file is unreadable, playback stops there as at the end of the
  // file. After interrupt(), the refusal is not.
  std::expected<std::optional<Packet>, Refusal> read();

  // For the tests: makes reads of the file fail, see ReadFault.
  void fail_reads(ReadFault fault);

  // Puts reading on a keyframe of the `reference` track close to target_us. A negative target or one beyond
  // the known duration is refused. The packets read to check the keyframe are then returned by read(), in
  // order.
  std::expected<void, Refusal> seek(std::int64_t target_us, int reference, SeekTarget where);
  // Puts the file before target_us according to the `reference` track's index, without reading a keyframe:
  // for a read that keeps only side tracks (keep_only), like the subtitle pre-read. Reading resumes at the
  // target at the latest; a negative target counts as 0.
  std::expected<void, Refusal> seek_file(std::int64_t target_us, int reference);
  // File repositionings (av_seek_frame) since opening: each costs reads, round trips on a network share.
  std::uint32_t file_seeks() const;
  // Bytes read from the file since opening, skipped tracks included: what reading costs the disk.
  std::int64_t bytes_read() const;

 private:
  struct State;
  explicit Demuxer(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

}  // namespace kirari::media
