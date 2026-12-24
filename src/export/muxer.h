// An export's file: an MKV, MP4 or MOV (export/container.h) where the encoded video comes first, followed by
// the source's tracks (audio, subtitles, attached fonts), copied as they are or rewritten without loss
// (track_copy.h), with its chapters and metadata. The copied packets are read as writing goes, up to the
// video's instant, so that the mux interleaves them without keeping everything in memory. Internal to the
// module.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

#include "av/file_input.h"
#include "core/frame.h"
#include "core/types.h"
#include "export/av_handles.h"
#include "export/container.h"
#include "export/track_copy.h"
#include "export/track_rewrite.h"

namespace kirari::exporter {

// For the tests: from the source's packet `after_packets`, the next `count` reads of its file fail with
// `error`; damaged data (AVERROR_INVALIDDATA) comes from the packets read instead. io_budget_ms > 0: the
// allowed cumulated wait.
struct CopyReadFault {
  std::uint64_t after_packets = 0;
  int count = 0;
  int error = 0;
  int io_budget_ms = 0;
};

// Renames to the destination tried by finish() before keeping the file under another name, and their spacing:
// five seconds for another player to let go of the old file, or an antivirus of the new one.
inline constexpr int kRenameAttempts = 10;
inline constexpr int kRenamePauseMs = 500;

class Muxer {
 public:
  // Opens the source and prepares the output, without creating the file, in the container of its extension.
  // Refused: MediaUnreadable, FileUnwritable (unknown extension). video_stream: the video stream the player
  // chose (SAR, color and language come from it); -1: the best according to FFmpeg.
  static std::expected<Muxer, Refusal> open(const std::filesystem::path& source,
                                            const std::filesystem::path& output, int video_stream = -1,
                                            CopyChoice choice = {});
  Muxer(Muxer&& other) noexcept;
  Muxer& operator=(Muxer&&) = delete;
  Muxer(const Muxer&) = delete;
  Muxer& operator=(const Muxer&) = delete;
  ~Muxer();

  AVRational source_aspect() const;  // pixel aspect ratio of the source video

  // The encoder's video track, then the copied tracks, the header and the file. Refused: FileUnwritable,
  // EncodeFailed; here and below, InsufficientSpace on a full disk.
  std::expected<void, Refusal> begin(const AVCodecContext& encoder);
  // An encoder packet, dated in its time base: the copied packets up to its instant go before it. The packet
  // is consumed. A failing read of the copied tracks is retried like the video's (av/file_input.h); stop cuts
  // the wait. Refused: EncodeFailed.
  std::expected<void, Refusal> write_video(AVPacket& packet, const std::stop_token& stop = {});
  // The remaining copied packets, then the end of the file, renamed to the destination. Refused:
  // EncodeFailed, FileUnwritable. A complete file whose rename keeps being refused is never deleted: it stays
  // under "<name> (export N).<ext>" next to the destination, or as the partial file, and the refusal carries
  // kKeptFileKey (export_writer.h) with that path. stop is a cancellation: it cuts the waits, and requested
  // before the file has taken its name, the partial file is deleted and the destination left as it was
  // (EncodeFailed).
  std::expected<void, Refusal> finish(const std::stop_token& stop = {});
  // Closes the file without finishing it and deletes the partial file: an existing file at the same path is
  // only touched at the successful end of finish().
  void abandon();
  // Non-empty: reading the copied tracks stopped on an error (not the end of the file), audio and subtitles
  // stop there. The export stays written.
  const std::string& copy_error() const { return copy_error_; }
  // The source's tracks the file does not carry (a format the container refuses, a cover image, another
  // video track), as "audio truehd": said with the export's end, not only in the log. Set by begin().
  const std::vector<std::string>& left_out() const { return left_out_; }
  std::int64_t bytes() const;  // bytes written so far
  void fail_copy_reads(CopyReadFault fault) {
    fault_ = fault;
    if (fault.io_budget_ms > 0) source_->set_budget(fault.io_budget_ms);
  }
  // For the tests: the next `count` renames to the destination fail as if the old file were locked.
  void fail_renames(int count) { failed_renames_ = count; }
  // For the tests, after begin(): the writes to the file fail from now on, with this AVERROR code.
  void fail_writes(int error) { output_->pb->error = error; }

 private:
  Muxer() = default;
  // The next copied packet in pending_, or the end.
  std::expected<void, Refusal> read_copy(const std::stop_token& stop);
  int read_source();  // av_read_frame, or fault_'s error
  bool retry_copy(int err, av::ReadRetry& retry, const std::stop_token& stop);
  std::expected<void, Refusal> write_copies(std::int64_t until_us, const std::stop_token& stop);
  std::int64_t copy_delay_us(int index) const;      // playback's delay for this track of the source
  bool place_copy(AVPacket& packet, AVStream& to);  // false: out of the file, to drop
  int close_output();                               // < 0: closing the file failed (final write, full disk)
  // The closed, complete file moved to the destination, or kept (finish()).
  std::expected<void, Refusal> place_finished(const std::stop_token& stop);
  TrackCopy copied_track(unsigned index);  // begin(): how the source's track goes in
  std::expected<void, Refusal> add_copy(unsigned index, TrackCopy how);
  std::unexpected<Refusal> cancelled();  // abandon(), and the refusal of a cancelled finish()
  std::error_code rename_to_destination();

  std::filesystem::path output_path_;
  std::filesystem::path partial_path_;  // written here, then renamed to output_path_ at the end
  std::string copy_error_;
  std::vector<std::string> left_out_;
  Container container_ = Container::Matroska;
  // The stop of the call in progress: it cuts the reads of source_, which keeps its address.
  std::unique_ptr<std::stop_token> reading_stop_;
  std::unique_ptr<av::FileInput> source_;  // read by input_, closed after it
  // The stop of finish(): it cuts the move of an MP4 index, which reads and writes the whole file again.
  std::unique_ptr<std::stop_token> ending_stop_;
  FormatPtr input_;
  AVFormatContext* output_ = nullptr;
  std::vector<int> map_;                                   // source stream → output stream, -1: not copied
  std::map<int, std::unique_ptr<TrackRewrite>> rewrites_;  // by source stream, those not copied as they are
  int source_video_ = -1;
  CopyChoice choice_;
  AVRational encoder_time_base_{1, 1'000'000};
  std::int64_t start_us_ = 0;
  PacketPtr pending_;  // the next copied packet, read ahead
  std::int64_t pending_us_ = 0;
  std::int64_t written_ = 0;  // bytes of the closed file
  // Last video dts written, in the track's base: MP4 and MOV refuse an equal dts.
  std::int64_t last_dts_ = std::numeric_limits<std::int64_t>::min();
  bool copies_done_ = false;
  bool opened_ = false;  // the file exists
  bool finished_ = false;
  CopyReadFault fault_;
  std::uint64_t copies_read_ = 0;    // packets read from the source, for fault_
  std::int64_t dropped_copies_ = 0;  // copied packets the mux refused (write_copies)
  int failed_renames_ = 0;           // for fail_renames
};

}  // namespace kirari::exporter
