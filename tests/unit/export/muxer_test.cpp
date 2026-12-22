// An export's copied tracks (export/muxer.h) facing a hesitating source: a transient I/O failure, a damaged
// block or an error MP4 hides behind an end of file are retried like the video read (av/file_input.h), and
// audio goes to the end; a failure that lasts, or does not heal, stops the copies and says so (copy_error),
// the encoded video stays; a requested stop cuts the wait. A source that does not start at 0 gives a file
// that does. The finished file survives a refused final rename.
#include "export/muxer.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stop_token>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/scratch_dir.h"
#include "clip_writer.h"
#include "core/utf8_path.h"
#include "export/av_handles.h"
#include "export/export_writer.h"
#include "export/partial_file.h"

namespace kirari::exporter {
namespace {

constexpr int kWidth = 64;
constexpr int kHeight = 48;
constexpr int kFrames = 30;
constexpr std::int64_t kFrameUs = 40'000;

// container: FFmpeg's name; MOV does not carry the clips' FFV1.
std::filesystem::path source_with_audio(const std::string& container = "matroska") {
  media::test::ClipSpec spec{.name = "export-muxer-source.mkv",
                             .width = kWidth,
                             .height = kHeight,
                             .frames = kFrames,
                             .audio = {{.language = "jpn"}}};
  if (container != "matroska") {
    spec.name = "export-muxer-source." + container;
    spec.container = container;
    spec.codec = media::test::VideoCodec::Mpeg4;
  }
  const auto path = media::test::write_clip(spec);
  REQUIRE(path);
  return *path;
}

struct Written {
  int audio_packets = 0;
  int video_packets = 0;
  std::string copy_error;
  bool cancelled = false;  // finish() refused by the stop, no file written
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
Written export_with(const CopyReadFault& fault, const std::stop_token& stop = {},
                    const std::string& container = "matroska") {
  const std::filesystem::path output = kirari::test::scratch_root() / "kirari-export-muxer.mkv";
  std::filesystem::remove(output);
  auto muxer = Muxer::open(source_with_audio(container), output);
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
  if (stop.stop_requested()) {
    CHECK_FALSE(muxer->finish(stop));
    CHECK_FALSE(std::filesystem::exists(output));
    return Written{.copy_error = muxer->copy_error(), .cancelled = true};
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
    // MOV turns the failed read of a sample into an end of file, and has already stepped past the sample.
    const Written whole = export_with({}, {}, "mov");
    REQUIRE(whole.audio_packets > 4);
    const Written w = export_with({.after_packets = 4, .count = 2, .error = AVERROR(ETIMEDOUT)}, {}, "mov");
    CHECK(w.audio_packets == whole.audio_packets);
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
  CHECK(w.cancelled);           // and its file with it (F41-06)
}

TEST_CASE("Mux: a full disk is said as such, another failure as the file's or the mux's", "[export][muxer]") {
  const std::filesystem::path output = kirari::test::scratch_root() / "kirari-export-muxer-full.mkv";
  std::filesystem::remove(output);
  const int error = GENERATE(AVERROR(ENOSPC), AVERROR(EIO));
  const RefusalCode expected =
      error == AVERROR(ENOSPC) ? RefusalCode::InsufficientSpace : RefusalCode::EncodeFailed;
  auto muxer = Muxer::open(source_with_audio(), output);
  REQUIRE(muxer);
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
  std::expected<void, Refusal> written;
  const auto write = [&](int n) {
    REQUIRE(av_new_packet(packet.get(), 16) == 0);
    packet->pts = packet->dts = n * kFrameUs;
    packet->flags = AV_PKT_FLAG_KEY;
    written = muxer->write_video(*packet);
    av_packet_unref(packet.get());
  };
  SECTION("While writing") {
    for (int n = 0; n < kFrames && written; ++n) {
      if (n == 5) muxer->fail_writes(error);
      write(n);
    }
  }
  SECTION("At the end of the file") {
    for (int n = 0; n < kFrames; ++n) write(n);
    REQUIRE(written);
    muxer->fail_writes(error);
    written = muxer->finish();
  }
  REQUIRE_FALSE(written);
  CHECK(written.error().code == expected);
  muxer->abandon();
  CHECK_FALSE(std::filesystem::exists(output));
}

// F41-06: a cancellation during the end of the file leaves the destination as it was.
TEST_CASE("Mux: a stop requested during the end leaves the destination untouched", "[export][muxer]") {
  const std::filesystem::path output = kirari::test::scratch_root() / "kirari-export-muxer-cancelled.mkv";
  {
    std::ofstream previous(output, std::ios::binary | std::ios::trunc);
    previous << "old export";
  }
  auto muxer = Muxer::open(source_with_audio(), output);
  REQUIRE(muxer);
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
    REQUIRE(muxer->write_video(*packet));
    av_packet_unref(packet.get());
  }
  std::stop_source stop;
  stop.request_stop();
  CHECK_FALSE(muxer->finish(stop.get_token()));
  std::ifstream kept(output, std::ios::binary);
  const std::string content((std::istreambuf_iterator<char>(kept)), std::istreambuf_iterator<char>());
  CHECK(content == "old export");
  kept.close();
  std::error_code error;
  std::filesystem::remove(output, error);
}

}  // namespace
}  // namespace kirari::exporter

namespace kirari::exporter {
namespace {

// D41-12: a Blu-ray m2ts starts at 10:00 in its container; the exported file starts at 0, its audio and its
// chapters with the video (whose instants count from the source's start, like playback's).
TEST_CASE("Mux: the source's start is removed from the copied tracks and the chapters", "[export][muxer]") {
  constexpr int kStartFrames = 250;  // 10 s at 25 fps
  constexpr std::int64_t kStartMs = 10'000;
  static const auto source = media::test::write_clip(
      media::test::ClipSpec{.name = "export-muxer-late-start.mkv",
                            .width = kWidth,
                            .height = kHeight,
                            .frames = kFrames,
                            .video_delay = kStartFrames,
                            .audio_start_ms = kStartMs,
                            .audio = {{.language = "jpn"}},
                            .chapters = {{.start_ms = kStartMs, .end_ms = kStartMs + 600, .title = "A"}}});
  REQUIRE(source);
  const std::filesystem::path output = kirari::test::scratch_root() / "kirari-export-muxer-start.mkv";
  std::filesystem::remove(output);
  auto muxer = Muxer::open(*source, output);
  REQUIRE(muxer);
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
    REQUIRE(muxer->write_video(*packet));
    av_packet_unref(packet.get());
  }
  REQUIRE(muxer->finish());

  AVFormatContext* raw = nullptr;
  REQUIRE(avformat_open_input(&raw, output.string().c_str(), nullptr, nullptr) == 0);
  const FormatPtr input(raw);
  REQUIRE(avformat_find_stream_info(raw, nullptr) >= 0);
  std::int64_t first_audio_us = -1;
  int audio_packets = 0;
  while (av_read_frame(raw, packet.get()) >= 0) {
    const AVStream& st = *raw->streams[packet->stream_index];
    if (st.codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
      if (first_audio_us < 0) first_audio_us = av_rescale_q(packet->pts, st.time_base, kMicroseconds);
      ++audio_packets;
    }
    av_packet_unref(packet.get());
  }
  CHECK(audio_packets > 4);
  CHECK(first_audio_us >= 0);
  CHECK(first_audio_us < 100'000);  // was 10 s
  REQUIRE(raw->nb_chapters == 1);
  CHECK(av_rescale_q(raw->chapters[0]->start, raw->chapters[0]->time_base, kMicroseconds) < 100'000);
  std::error_code error;
  std::filesystem::remove(output, error);
}

}  // namespace
}  // namespace kirari::exporter

namespace kirari::exporter {
namespace {

// kFrames fake packets muxed into output; the first `failed_renames` renames to it fail as if the old file
// were held by another program.
std::expected<void, Refusal> mux_to(const std::filesystem::path& output, int failed_renames) {
  auto muxer = Muxer::open(source_with_audio(), output);
  REQUIRE(muxer);
  muxer->fail_renames(failed_renames);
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
    REQUIRE(muxer->write_video(*packet));
    av_packet_unref(packet.get());
  }
  return muxer->finish();
}

int partial_files(const std::filesystem::path& dir) {
  int count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir))
    count += is_partial_file(entry.path()) ? 1 : 0;
  return count;
}

// Windows: another player still reads the old file, or an antivirus scans the new one, at the instant of the
// rename. It is tried again: the export is not lost.
TEST_CASE("Mux: a rename refused for a moment is tried again", "[export][muxer]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-export-rename-retry";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path output = dir / "episode.mkv";
  REQUIRE(mux_to(output, 2));
  CHECK(count_packets(output, AVMEDIA_TYPE_VIDEO) == kFrames);
  CHECK(partial_files(dir) == 0);
  std::filesystem::remove_all(dir);
}

// A destination that stays refused (here a folder of that name): the finished file is kept under a free name
// next to it, never deleted, and the refusal says where.
TEST_CASE("Mux: a finished file whose destination stays refused is kept", "[export][muxer]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-export-rename-kept";
  std::filesystem::remove_all(dir);
  const std::filesystem::path output = dir / "episode.mkv";
  std::filesystem::create_directories(output / "inside");
  const auto finished = mux_to(output, 0);
  REQUIRE_FALSE(finished);
  CHECK(finished.error().code == RefusalCode::FileUnwritable);
  CHECK(finished.error().key == kKeptFileKey);
  const std::filesystem::path kept = core::path_from_utf8(finished.error().detail);
  CHECK(kept == dir / "episode (export 1).mkv");
  REQUIRE(std::filesystem::is_regular_file(kept));
  CHECK(count_packets(kept, AVMEDIA_TYPE_VIDEO) == kFrames);
  CHECK(std::filesystem::is_directory(output / "inside"));
  CHECK(partial_files(dir) == 0);
  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace kirari::exporter
