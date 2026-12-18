// An export's copied tracks (export/muxer.h) facing a hesitating source: a transient I/O failure, a damaged
// block or an error MP4 hides behind an end of file are retried like the video read (av/read_retry.h), and
// audio goes to the end; a failure that lasts, or does not heal, stops the copies and says so (copy_error),
// the encoded video stays; a requested stop cuts the wait.
#include "export/muxer.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <stop_token>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "clip_writer.h"
#include "export/av_handles.h"

namespace kirari::exporter {
namespace {

constexpr int kWidth = 64;
constexpr int kHeight = 48;
constexpr int kFrames = 30;
constexpr std::int64_t kFrameUs = 40'000;

std::filesystem::path source_with_audio() {
  static const auto path = media::test::write_clip(media::test::ClipSpec{.name = "export-muxer-source.mkv",
                                                                         .width = kWidth,
                                                                         .height = kHeight,
                                                                         .frames = kFrames,
                                                                         .audio = {{.language = "jpn"}}});
  REQUIRE(path);
  return *path;
}

struct Written {
  int audio_packets = 0;
  int video_packets = 0;
  std::string copy_error;
};

int count_packets(const std::filesystem::path& file, AVMediaType type) {
  AVFormatContext* raw = nullptr;
  REQUIRE(avformat_open_input(&raw, file.string().c_str(), nullptr, nullptr) == 0);
  const FormatPtr input(raw);
  REQUIRE(avformat_find_stream_info(raw, nullptr) >= 0);
  int count = 0;
  const PacketPtr packet(av_packet_alloc());
  while (av_read_frame(raw, packet.get()) >= 0) {
    if (raw->streams[packet->stream_index]->codecpar->codec_type == type) ++count;
    av_packet_unref(packet.get());
  }
  return count;
}

// An export of kFrames fake video packets on the source, its copied reads skewed by fault.
Written export_with(const CopyReadFault& fault, const std::stop_token& stop = {}) {
  const std::filesystem::path output = kirari::test::scratch_root() / "kirari-export-muxer.mkv";
  std::filesystem::remove(output);
  auto muxer = Muxer::open(source_with_audio(), output);
  REQUIRE(muxer);
  muxer->fail_copy_reads(fault);
  // An encoder's context, without opening it: the mux only reads the track's description from it.
  const CodecContextPtr encoder(avcodec_alloc_context3(nullptr));
  REQUIRE(encoder);
  encoder->codec_type = AVMEDIA_TYPE_VIDEO;
  encoder->codec_id = AV_CODEC_ID_FFV1;
  encoder->width = kWidth;
  encoder->height = kHeight;
  encoder->pix_fmt = AV_PIX_FMT_YUV420P;
  encoder->time_base = kMicroseconds;
  encoder->framerate = {25, 1};
  REQUIRE(muxer->begin(*encoder));
  const PacketPtr packet(av_packet_alloc());
  for (int n = 0; n < kFrames; ++n) {
    REQUIRE(av_new_packet(packet.get(), 16) == 0);
    packet->pts = n * kFrameUs;
    packet->dts = packet->pts;
    packet->flags = AV_PKT_FLAG_KEY;
    REQUIRE(muxer->write_video(*packet, stop));
    av_packet_unref(packet.get());
  }
  REQUIRE(muxer->finish(stop));
  Written written{.audio_packets = count_packets(output, AVMEDIA_TYPE_AUDIO),
                  .video_packets = count_packets(output, AVMEDIA_TYPE_VIDEO),
                  .copy_error = muxer->copy_error()};
  std::error_code error;
  std::filesystem::remove(output, error);
  return written;
}

TEST_CASE("Mux: a hesitant read is retried, the audio goes to the end", "[export][muxer]") {
  const Written clean = export_with({});
  REQUIRE(clean.audio_packets > 4);
  CHECK(clean.video_packets == kFrames);
  CHECK(clean.copy_error.empty());

  SECTION("Transient I/O failure") {
    const Written w = export_with({.after_packets = 4, .count = 3, .error = AVERROR(EIO)});
    CHECK(w.audio_packets == clean.audio_packets);
    CHECK(w.copy_error.empty());
  }
  SECTION("Damaged block") {
    const Written w = export_with({.after_packets = 4, .count = 3, .error = AVERROR_INVALIDDATA});
    CHECK(w.audio_packets == clean.audio_packets);
    CHECK(w.copy_error.empty());
  }
  SECTION("I/O error hidden behind an end of file") {
    const Written w =
        export_with({.after_packets = 4, .count = 2, .error = AVERROR(ETIMEDOUT), .sticky_eof = true});
    CHECK(w.audio_packets == clean.audio_packets);
    CHECK(w.copy_error.empty());
  }
}

TEST_CASE("Mux: a lasting failure stops the copies and says so, the video stays", "[export][muxer]") {
  const Written clean = export_with({});
  SECTION("Wait exhausted") {
    const Written w =
        export_with({.after_packets = 4, .count = 1'000, .error = AVERROR(EIO), .io_budget_ms = 100});
    CHECK(w.audio_packets < clean.audio_packets);
    CHECK_FALSE(w.copy_error.empty());
    CHECK(w.video_packets == kFrames);
  }
  SECTION("Error that does not heal: no wait") {
    const auto start = std::chrono::steady_clock::now();
    const Written w = export_with({.after_packets = 4, .count = 1'000, .error = AVERROR(ENOMEM)});
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
    CHECK(w.audio_packets < clean.audio_packets);
    CHECK_FALSE(w.copy_error.empty());
    CHECK(w.video_packets == kFrames);
  }
}

TEST_CASE("Mux: a requested stop cuts the wait of a failure", "[export][muxer]") {
  std::stop_source stop;
  stop.request_stop();
  const auto start = std::chrono::steady_clock::now();
  const Written w =
      export_with({.after_packets = 4, .count = 1'000, .error = AVERROR(EIO)}, stop.get_token());
  // Without the stop, the rule's 20 s of waiting would pass before stopping the copies.
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
  CHECK(w.copy_error.empty());  // the export is abandoned: nothing to report
  CHECK(w.video_packets == kFrames);
}

}  // namespace
}  // namespace kirari::exporter
