// An export's file: an MKV, MP4 or MOV (export/container.h) where the encoded video comes first, followed by
// the source's tracks copied as is (audio, subtitles, attached fonts), with its chapters and metadata. The
// copied packets are read as writing goes, up to the video's instant, so that the mux interleaves them
// without keeping everything in memory. Internal to the module.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <stop_token>
#include <string>
#include <vector>

#include "core/frame.h"
#include "core/types.h"
#include "export/av_handles.h"
#include "export/container.h"

namespace kirari::av {
class ReadRetry;
}

namespace kirari::exporter {

// For the tests: from the source's packet `after_packets`, the next `count` reads of the copied tracks fail
// with `error`. sticky_eof: the error is set in the AVIOContext and the read returns AVERROR_EOF, as MP4 does
// after an I/O error. io_budget_ms > 0: the allowed cumulated wait.
struct CopyReadFault {
  std::uint64_t after_packets = 0;
  int count = 0;
  int error = 0;
  bool sticky_eof = false;
  int io_budget_ms = 0;
};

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

  AVRational source_aspect() const;                    // pixel aspect ratio of the source video
  ColorInfo source_color() const;                      // its color (av_handles.h: color_of)
  std::int64_t start_us() const { return start_us_; }  // start of the source in the container

  // The encoder's video track, then the copied tracks, the header and the file. Refused: FileUnwritable,
  // EncodeFailed.
  std::expected<void, Refusal> begin(const AVCodecContext& encoder);
  // An encoder packet, dated in its time base: the copied packets up to its instant go before it. The packet
  // is consumed. A failing read of the copied tracks is retried like the video's (av/read_retry.h); stop cuts
  // the wait. Refused: EncodeFailed.
  std::expected<void, Refusal> write_video(AVPacket& packet, const std::stop_token& stop = {});
  // The remaining copied packets, then the end of the file. Refused: EncodeFailed.
  std::expected<void, Refusal> finish(const std::stop_token& stop = {});
  // Closes the file without finishing it and deletes the partial file: an existing file at the same path is
  // only touched at the successful end of finish().
  void abandon();
  // Non-empty: reading the copied tracks stopped on an error (not the end of the file), audio and subtitles
  // stop there. The export stays written.
  const std::string& copy_error() const { return copy_error_; }
  std::int64_t bytes() const;  // bytes written so far
  void fail_copy_reads(CopyReadFault fault) { fault_ = fault; }

 private:
  Muxer() = default;
  // The next copied packet in pending_, or the end.
  std::expected<void, Refusal> read_copy(const std::stop_token& stop);
  int read_source();  // av_read_frame, or fault_'s error
  bool retry_copy(int err, av::ReadRetry& retry, const std::stop_token& stop);
  std::expected<void, Refusal> write_copies(std::int64_t until_us, const std::stop_token& stop);
  int close_output();  // < 0: closing the file failed (final write, full disk)

  std::filesystem::path output_path_;
  std::filesystem::path partial_path_;  // written here, then renamed to output_path_ at the end
  std::string copy_error_;
  Container container_ = Container::Matroska;
  FormatPtr input_;
  AVFormatContext* output_ = nullptr;
  std::vector<int> map_;  // source stream → output stream, -1: not copied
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
  std::uint64_t copies_read_ = 0;  // packets read from the source, for fault_
};

}  // namespace kirari::exporter
