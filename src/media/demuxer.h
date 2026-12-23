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

// For the tests: from packet `after_packets`, the next `count` reads of the file, under the demuxer, fail
// with `error`, like a hesitating disk or network share. AVERROR_INVALIDDATA: the demuxer itself fails that
// many times, as on damaged data.
struct ReadFault {
  std::uint64_t after_packets = 0;
  int count = 0;
  int error = 0;
  // Cumulated wait beyond which an I/O error ends playback; 0: the player's value.
  int io_budget_ms = 0;
  // Every read of the handle then open fails, whatever `count` above 0; the file opened again answers.
  bool handle = false;
};

struct OpenOptions {
  // False: attachments (fonts) are neither described nor copied. For side reads (subtitles ahead,
  // pre-analysis, still images) that have no use for them.
  bool attachments = true;
};

class Demuxer {
 public:
  // stop: a stop requested during opening (closing the video) interrupts it like interrupt(), between two
  // reads: a read() blocked in the kernel (silent mounted share) is not cut, the caller bounds its wait
  // (run_pumped_for, abandon_thread). Refusal Cancelled when stopped.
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
  const TrackInfo* track(int index) const;  // nullptr if missing
  std::int64_t duration_us() const;         // 0 if unknown
  // How long the picture and the sound last, by the lengths Matroska muxers write track by track; 0: unknown.
  // duration_us also counts a line of subtitles left open far past the end.
  std::int64_t played_duration_us() const;

  // The telecine measurement (media/telecine.h) settles what the rate alone had assumed. False: the track is
  // real 30i, deinterlaced without dropping an image and at its original rate (29.97 fps).
  void set_inverse_telecine(int index, bool telecine);
  // The headers of the track's pictures say it: a film coded whole, at 23.976 fps.
  void set_soft_telecine(int index);
  // The track's fields are from the same instant (measured): fieldmatch before bwdif.
  void set_field_match(int index, bool match);
  // The colour of the track's frames, read from one of them (media/signalled_color.h).
  void set_frame_color(int index, const ColorInfo& color);
  // follow_resize on the track: the container only knows its size at the start.
  void set_resized(int index, const DecodedFrame& seen);

  // Reads only these tracks from now on; the container skips the others.
  std::expected<void, Refusal> keep_only(std::span<const int> tracks);

  // Makes the current read or seek and all following ones fail, from any thread, as soon as FFmpeg checks its
  // interrupt callback: a retry wait or the next read returns at once. A read() already blocked in the kernel
  // (hard-mounted share, SMB waiting for its timeout) returns only when the system gives up; the owner's wait
  // stays bounded by its own guard (CloseWatch, abandon_thread). No way back; the Demuxer is only good for
  // destruction.
  void interrupt();

  // Next packet in file order; std::nullopt at the end of the file. A read error is retried, without losing a
  // packet; if it lasts, the refusal is `recoverable`: the rest of the file is unreadable until a seek,
  // playback stops there as at the end of the file. After interrupt(), the refusal is not.
  std::expected<std::optional<Packet>, Refusal> read();

  // For the tests: makes reads of the file fail, see ReadFault.
  void fail_reads(ReadFault fault);

  // Puts reading on a keyframe of the `reference` track close to target_us. A negative target or one beyond
  // the known duration is refused. The packets read to check the keyframe are then returned by read(), in
  // order.
  std::expected<void, Refusal> seek(std::int64_t target_us, int reference, SeekTarget where);
  // Puts the file before target_us according to the `reference` track's index, without reading a keyframe:
  // for a read that keeps only side tracks (keep_only), like the subtitle pre-read. Reading resumes at the
  // target at the latest; 0, or a negative target, is the start of the file.
  std::expected<void, Refusal> seek_file(std::int64_t target_us, int reference);
  // Resumes reading at this byte (DecodedFrame::file_pos), for a file whose timestamps start over on the way,
  // where an instant no longer names a place. Refused by the containers that only read from their index.
  std::expected<void, Refusal> seek_byte(std::int64_t file_pos);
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
