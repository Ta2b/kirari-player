// An export's copied tracks (export/muxer.h) facing a hesitating source: a transient I/O failure, a damaged
// block or an error MP4 hides behind an end of file are retried like the video read (av/file_input.h), and
// audio goes to the end; a failure that lasts, or does not heal, stops the copies and says so (copy_error),
// the encoded video stays; a requested stop cuts the wait. A source that does not start at 0 gives a file
// that does. The finished file survives a refused final rename.
#include "export/muxer.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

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

// The index of an MP4 moved to the head reads and writes the whole file again, minutes for a film on a slow
// disk: a cancelled export does not go through it.
TEST_CASE("Mux: a stop requested during the end does not move the index of an MP4", "[export][muxer]") {
  const std::filesystem::path output = kirari::test::scratch_root() / "kirari-export-muxer-cancelled.mp4";
  std::filesystem::remove(output);
  auto muxer = Muxer::open(source_with_audio(), output);
  REQUIRE(muxer);
  const CodecContextPtr encoder(avcodec_alloc_context3(nullptr));
  REQUIRE(encoder);
  encoder->codec_type = AVMEDIA_TYPE_VIDEO;
  encoder->codec_id = AV_CODEC_ID_MPEG4;
  encoder->width = kWidth;
  encoder->height = kHeight;
  encoder->pix_fmt = AV_PIX_FMT_YUV420P;
  encoder->time_base = kMicroseconds;
  encoder->framerate = {25, 1};
  REQUIRE(muxer->begin(*encoder));
  const PacketPtr packet(av_packet_alloc());
  for (int n = 0; n < kFrames; ++n) {
    REQUIRE(av_new_packet(packet.get(), 100'000) == 0);
    std::memset(packet->data, 0, 100'000);
    packet->pts = packet->dts = n * kFrameUs;
    packet->flags = AV_PKT_FLAG_KEY;
    REQUIRE(muxer->write_video(*packet));
    av_packet_unref(packet.get());
  }
  const bool cancelled = GENERATE(true, false);
  std::stop_source stop;
  if (cancelled) stop.request_stop();
  CHECK(muxer->finish(stop.get_token()).has_value() == !cancelled);
  // The size of the finished file, known once its index is written.
  CHECK((muxer->bytes() > 0) == !cancelled);
  CHECK(std::filesystem::exists(output) == !cancelled);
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

namespace kirari::exporter {
namespace {

// --- Tracks rewritten for the container ---

constexpr int kRate = 48'000;
constexpr int kLpcmPackets = 20;
constexpr int kPacketSamples = 240;  // 5 ms, a Blu-ray's LPCM frame

// The sample of a channel at instant n, on `bits`: the channel in its high bits, the instant below.
std::uint32_t lpcm_sample(int channel, int n, int bits) {
  return ((static_cast<std::uint32_t>(channel) + 1U) << (bits - 5)) |
         (static_cast<std::uint32_t>(n) & ((1U << (bits - 5)) - 1U));
}

struct SourceStream {
  AVCodecID codec = AV_CODEC_ID_NONE;
  AVMediaType type = AVMEDIA_TYPE_AUDIO;
  int bits = 0;
  AVChannelLayout layout = AV_CHANNEL_LAYOUT_STEREO;
  std::string extradata;
};
struct SourcePacket {
  std::string data;
  std::int64_t pts_us = 0;
  std::int64_t duration_us = 0;
};

// A source with this single track; format: FFmpeg's name of its container.
std::filesystem::path write_source(const std::string& name, const char* format, const SourceStream& track,
                                   const std::vector<SourcePacket>& packets) {
  const std::filesystem::path path = kirari::test::scratch_root() / name;
  AVFormatContext* out = nullptr;
  REQUIRE(avformat_alloc_output_context2(&out, nullptr, format, path.string().c_str()) >= 0);
  AVStream* st = avformat_new_stream(out, nullptr);
  REQUIRE(st != nullptr);
  AVCodecParameters& par = *st->codecpar;
  par.codec_type = track.type;
  par.codec_id = track.codec;
  if (track.type == AVMEDIA_TYPE_AUDIO) {
    par.sample_rate = kRate;
    par.format = track.bits == 16 ? AV_SAMPLE_FMT_S16 : AV_SAMPLE_FMT_S32;
    par.bits_per_coded_sample = track.bits;
    REQUIRE(av_channel_layout_copy(&par.ch_layout, &track.layout) >= 0);
  }
  if (!track.extradata.empty()) {
    par.extradata =
        static_cast<std::uint8_t*>(av_mallocz(track.extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
    std::ranges::copy(track.extradata, par.extradata);
    par.extradata_size = static_cast<int>(track.extradata.size());
  }
  st->time_base = kMicroseconds;
  av_dict_set(&st->metadata, "language", "jpn", 0);
  REQUIRE(avio_open(&out->pb, path.string().c_str(), AVIO_FLAG_WRITE) >= 0);
  AVDictionary* options = nullptr;
  if (std::string_view(format) == "mpegts") av_dict_set(&options, "mpegts_m2ts_mode", "1", 0);
  REQUIRE(avformat_write_header(out, &options) >= 0);
  av_dict_free(&options);
  const PacketPtr packet(av_packet_alloc());
  for (const SourcePacket& given : packets) {
    REQUIRE(av_new_packet(packet.get(), static_cast<int>(given.data.size())) == 0);
    std::ranges::copy(given.data, packet->data);
    packet->pts = packet->dts = av_rescale_q(given.pts_us, kMicroseconds, st->time_base);
    packet->duration = av_rescale_q(given.duration_us, kMicroseconds, st->time_base);
    packet->flags = AV_PKT_FLAG_KEY;
    REQUIRE(av_interleaved_write_frame(out, packet.get()) >= 0);
  }
  REQUIRE(av_write_trailer(out) >= 0);
  avio_closep(&out->pb);
  avformat_free_context(out);
  return path;
}

void put_be(std::string& to, std::uint32_t value, int bytes) {
  for (int shift = 8 * (bytes - 1); shift >= 0; shift -= 8) to.push_back(static_cast<char>(value >> shift));
}

// The samples of kLpcmPackets packets as the exported file must hold them: interleaved, low byte first.
// low_bits: those a 20-bit sample leaves at zero.
std::string little_endian(int channels, int bits, int bytes, int low_bits = 0) {
  std::string out;
  for (int n = 0; n < kLpcmPackets * kPacketSamples; ++n) {
    for (int c = 0; c < channels; ++c) {
      const std::uint32_t value = lpcm_sample(c, n, bits) << low_bits;
      for (int b = 0; b < bytes; ++b) out.push_back(static_cast<char>(value >> (8 * b)));
    }
  }
  return out;
}

std::vector<SourcePacket> lpcm_packets(const std::function<std::string(int first)>& packet) {
  std::vector<SourcePacket> out;
  for (int k = 0; k < kLpcmPackets; ++k)
    out.push_back({.data = packet(k * kPacketSamples), .pts_us = 5'000LL * k, .duration_us = 5'000});
  return out;
}

struct Exported {
  AVCodecID codec = AV_CODEC_ID_NONE;
  int channels = 0;
  std::string language;
  std::string data;  // the packets, end to end
  std::vector<SourcePacket> packets;
  std::vector<std::string> left_out;
  std::int64_t announced = 0;  // the size the mux gives of the finished file
  std::int64_t size = 0;       // and its size on the disk
};

// The export of source with a fake video: its only copied track, codec NONE when there is none.
Exported exported_track(const std::filesystem::path& source, const std::string& extension = ".mkv") {
  const std::filesystem::path output = kirari::test::scratch_root() / ("kirari-export-rewritten" + extension);
  std::filesystem::remove(output);
  auto muxer = Muxer::open(source, output);
  REQUIRE(muxer);
  const CodecContextPtr encoder(avcodec_alloc_context3(nullptr));
  REQUIRE(encoder);
  encoder->codec_type = AVMEDIA_TYPE_VIDEO;
  encoder->codec_id = extension == ".mkv" ? AV_CODEC_ID_FFV1 : AV_CODEC_ID_MPEG4;
  encoder->width = kWidth;
  encoder->height = kHeight;
  encoder->pix_fmt = AV_PIX_FMT_YUV420P;
  encoder->time_base = kMicroseconds;
  encoder->framerate = {25, 1};
  REQUIRE(muxer->begin(*encoder));
  const PacketPtr packet(av_packet_alloc());
  REQUIRE(av_new_packet(packet.get(), 16) == 0);
  packet->pts = packet->dts = 0;
  packet->flags = AV_PKT_FLAG_KEY;
  REQUIRE(muxer->write_video(*packet));
  av_packet_unref(packet.get());
  REQUIRE(muxer->finish());

  Exported out{.left_out = muxer->left_out(),
               .announced = muxer->bytes(),
               .size = static_cast<std::int64_t>(std::filesystem::file_size(output))};
  AVFormatContext* raw = nullptr;
  REQUIRE(avformat_open_input(&raw, output.string().c_str(), nullptr, nullptr) == 0);
  const FormatPtr input(raw);
  if (raw->nb_streams < 2) return out;
  const AVStream& st = *raw->streams[1];
  out.codec = st.codecpar->codec_id;
  out.channels = st.codecpar->ch_layout.nb_channels;
  if (const AVDictionaryEntry* tag = av_dict_get(st.metadata, "language", nullptr, 0))
    out.language = tag->value;
  while (av_read_frame(raw, packet.get()) >= 0) {
    if (packet->stream_index == 1) {
      const std::string data(reinterpret_cast<const char*>(packet->data),
                             static_cast<std::size_t>(packet->size));
      out.data += data;
      out.packets.push_back({.data = data,
                             .pts_us = av_rescale_q(packet->pts, st.time_base, kMicroseconds),
                             .duration_us = av_rescale_q(packet->duration, st.time_base, kMicroseconds)});
    }
    av_packet_unref(packet.get());
  }
  return out;
}

// A disc's LPCM is played but no container of the export takes it: the file came out without its sound.
TEST_CASE("Mux: the LPCM of a Blu-ray keeps its sound", "[export][muxer]") {
  SECTION("24 bits, 5.1: the disc's channel order becomes the file's") {
    // On the disc: left, right, center, left surround, right surround, LFE; in the file, the LFE is fourth.
    constexpr std::array<int, 6> kDisc{0, 1, 2, 4, 5, 3};
    const auto source =
        write_source("kirari-lpcm-24.m2ts", "mpegts",
                     {.codec = AV_CODEC_ID_PCM_BLURAY, .bits = 24, .layout = AV_CHANNEL_LAYOUT_5POINT1},
                     lpcm_packets([&](int first) {
                       std::string data;
                       put_be(data, kPacketSamples * 6 * 3, 2);
                       put_be(data, 0x91C0, 2);  // 3/2 + LFE, 48 kHz, 24 bits
                       for (int n = first; n < first + kPacketSamples; ++n)
                         for (const int c : kDisc) put_be(data, lpcm_sample(c, n, 24), 3);
                       return data;
                     }));
    const Exported file = exported_track(source);
    CHECK(file.left_out.empty());
    REQUIRE(file.codec == AV_CODEC_ID_PCM_S24LE);
    CHECK(file.channels == 6);
    CHECK(file.data == little_endian(6, 24, 3));
    REQUIRE(file.packets.size() == kLpcmPackets);
    CHECK(file.packets[4].pts_us == 20'000);
  }
  SECTION("16 bits, stereo, in a MOV") {
    const auto source =
        write_source("kirari-lpcm-16.m2ts", "mpegts", {.codec = AV_CODEC_ID_PCM_BLURAY, .bits = 16},
                     lpcm_packets([&](int first) {
                       std::string data;
                       put_be(data, kPacketSamples * 2 * 2, 2);
                       put_be(data, 0x3140, 2);  // stereo, 48 kHz, 16 bits
                       for (int n = first; n < first + kPacketSamples; ++n)
                         for (int c = 0; c < 2; ++c) put_be(data, lpcm_sample(c, n, 16), 2);
                       return data;
                     }));
    const Exported file = exported_track(source, ".mov");
    CHECK(file.left_out.empty());
    REQUIRE(file.codec == AV_CODEC_ID_PCM_S16LE);
    CHECK(file.channels == 2);
    CHECK(file.data == little_endian(2, 16, 2));
  }
}

TEST_CASE("Mux: the LPCM of a DVD keeps its sound, on 16, 20 and 24 bits", "[export][muxer]") {
  const int bits = GENERATE(16, 20, 24);
  CAPTURE(bits);
  // Beyond 16 bits, four samples of a stereo track at a time: their high 16 bits, then their low bits.
  const auto packet = [&](int first) {
    std::string data;
    put_be(data, 0x0C, 1);
    put_be(data, static_cast<std::uint32_t>((((bits - 16) / 4) << 6) | 1), 1);  // 48 kHz, stereo
    put_be(data, 0x80, 1);
    for (int n = first; n < first + kPacketSamples; n += 2) {
      const std::array<std::uint32_t, 4> group{lpcm_sample(0, n, bits), lpcm_sample(1, n, bits),
                                               lpcm_sample(0, n + 1, bits), lpcm_sample(1, n + 1, bits)};
      for (const std::uint32_t value : group) put_be(data, value >> (bits - 16), 2);
      if (bits == 24)
        for (const std::uint32_t value : group) put_be(data, value & 0xFFU, 1);
      if (bits == 20) {
        put_be(data, ((group[0] & 0xFU) << 4) | (group[1] & 0xFU), 1);
        put_be(data, ((group[2] & 0xFU) << 4) | (group[3] & 0xFU), 1);
      }
    }
    return data;
  };
  const auto source = write_source("kirari-lpcm-dvd.vob", "vob", {.codec = AV_CODEC_ID_PCM_DVD, .bits = bits},
                                   lpcm_packets(packet));
  const Exported file = exported_track(source);
  CHECK(file.left_out.empty());
  REQUIRE(file.codec == (bits == 16 ? AV_CODEC_ID_PCM_S16LE : AV_CODEC_ID_PCM_S24LE));
  CHECK(file.channels == 2);
  CHECK(file.data == little_endian(2, bits, bits == 16 ? 2 : 3, bits == 20 ? 4 : 0));
}

TEST_CASE("Mux: the subtitles of an MP4 keep their text in MKV", "[export][muxer]") {
  // The sample description a tx3g track carries, as FFmpeg's encoder writes it from an ASS header.
  const AVCodec* codec = avcodec_find_encoder(AV_CODEC_ID_MOV_TEXT);
  REQUIRE(codec != nullptr);
  const CodecContextPtr encoder(avcodec_alloc_context3(codec));
  const std::string_view header(media::test::kAssHeader);
  encoder->subtitle_header = static_cast<std::uint8_t*>(av_mallocz(header.size() + 1));
  std::ranges::copy(header, encoder->subtitle_header);
  encoder->subtitle_header_size = static_cast<int>(header.size());
  encoder->time_base = kMicroseconds;
  REQUIRE(avcodec_open2(encoder.get(), codec, nullptr) >= 0);
  const std::string extradata(reinterpret_cast<const char*>(encoder->extradata),
                              static_cast<std::size_t>(encoder->extradata_size));
  const auto text = [](std::string_view line) {
    std::string data;
    put_be(data, static_cast<std::uint32_t>(line.size()), 2);
    return data + std::string(line);
  };
  const auto source = write_source(
      "kirari-mov-text.mp4", "mp4",
      {.codec = AV_CODEC_ID_MOV_TEXT, .type = AVMEDIA_TYPE_SUBTITLE, .extradata = extradata},
      {{.data = text("Bonjour, ça va ?"), .pts_us = 1'000'000, .duration_us = 2'000'000},
       {.data = text(""), .pts_us = 3'000'000, .duration_us = 1'000'000},  // the silence between two lines
       {.data = text("Deux\nlignes"), .pts_us = 4'000'000, .duration_us = 1'500'000}});
  const Exported file = exported_track(source);
  CHECK(file.left_out.empty());
  REQUIRE(file.codec == AV_CODEC_ID_SUBRIP);
  CHECK(file.language == "jpn");
  REQUIRE(file.packets.size() == 2);
  CHECK(file.packets[0].data == "Bonjour, ça va ?");
  CHECK(file.packets[0].duration_us == 2'000'000);
  CHECK(file.packets[1].data == "Deux\nlignes");
  CHECK(file.packets[1].pts_us - file.packets[0].pts_us == 3'000'000);
  // MP4 and MOV take it as it is.
  CHECK(exported_track(source, ".mp4").codec == AV_CODEC_ID_MOV_TEXT);
}

struct FiledLine {
  std::string text;
  std::int64_t start_ms = 0;
  std::int64_t duration_ms = 0;
  std::int64_t image_ms = 0;  // the last image before it in the file
  friend bool operator==(const FiledLine&, const FiledLine&) = default;
};

// The export of source with an image per second and playback's choices: the lines of each subtitle track.
std::map<int, std::vector<FiledLine>> exported_lines(const std::filesystem::path& source, int seconds,
                                                     const CopyChoice& choice) {
  const std::filesystem::path output = kirari::test::scratch_root() / "kirari-export-lines.mkv";
  std::filesystem::remove(output);
  auto muxer = Muxer::open(source, output, 0, choice);
  REQUIRE(muxer);
  const CodecContextPtr encoder(avcodec_alloc_context3(nullptr));
  REQUIRE(encoder);
  encoder->codec_type = AVMEDIA_TYPE_VIDEO;
  encoder->codec_id = AV_CODEC_ID_FFV1;
  encoder->width = kWidth;
  encoder->height = kHeight;
  encoder->pix_fmt = AV_PIX_FMT_YUV420P;
  encoder->time_base = kMicroseconds;
  encoder->framerate = {1, 1};
  REQUIRE(muxer->begin(*encoder));
  const PacketPtr packet(av_packet_alloc());
  for (int n = 0; n < seconds; ++n) {
    REQUIRE(av_new_packet(packet.get(), 16) == 0);
    packet->pts = packet->dts = n * 1'000'000LL;
    packet->flags = AV_PKT_FLAG_KEY;
    REQUIRE(muxer->write_video(*packet));
    av_packet_unref(packet.get());
  }
  REQUIRE(muxer->finish());

  AVFormatContext* raw = nullptr;
  REQUIRE(avformat_open_input(&raw, output.string().c_str(), nullptr, nullptr) == 0);
  const FormatPtr input(raw);
  std::map<int, std::vector<FiledLine>> lines;
  std::int64_t image_ms = -1;
  while (av_read_frame(raw, packet.get()) >= 0) {
    const AVStream& st = *raw->streams[packet->stream_index];
    const auto ms = [&st](std::int64_t ts) { return av_rescale_q(ts, st.time_base, AVRational{1, 1'000}); };
    if (st.codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
      if (image_ms < 0) CHECK(packet->pts == 0);  // the subtitles have not moved the whole file
      image_ms = ms(packet->pts);
    } else if (st.codecpar->codec_type == AVMEDIA_TYPE_SUBTITLE) {
      const std::string data(reinterpret_cast<const char*>(packet->data),
                             static_cast<std::size_t>(packet->size));
      lines[packet->stream_index].push_back({.text = data.substr(data.rfind(',') + 1),
                                             .start_ms = ms(packet->pts),
                                             .duration_ms = ms(packet->duration),
                                             .image_ms = image_ms});
    }
    av_packet_unref(packet.get());
  }
  return lines;
}

// X and Z correct subtitles out of step with the video: its export kept the source's instants.
TEST_CASE("Mux: the subtitles chosen in playback keep its delay", "[export][muxer]") {
  using Event = media::test::SubtitleEvent;
  constexpr int kSeconds = 40;
  const std::vector<Event> events{{.start_ms = 1'000, .duration_ms = 1'000, .text = "One"},
                                  {.start_ms = 21'000, .duration_ms = 4'000, .text = "Two"},
                                  {.start_ms = 35'000, .duration_ms = 2'000, .text = "Three"}};
  const auto source = media::test::write_clip(
      {.name = "kirari-export-delayed-lines.mkv",
       .width = kWidth,
       .height = kHeight,
       .frames = kSeconds * 25,
       .audio = {{.language = "jpn"}},
       .subtitles = {{.language = "eng", .events = events}, {.language = "fre", .events = events}},
       .interleave_subtitles = true});
  REQUIRE(source);
  constexpr int kChosen = 3;
  const auto exported = [&](std::int64_t delay_ms) {
    auto lines =
        exported_lines(*source, kSeconds, {.subtitle = kChosen, .subtitle_delay_us = delay_ms * 1'000});
    // The other track is not the one playback corrected.
    CHECK(lines[2] == std::vector<FiledLine>{{"One", 1'000, 1'000, 1'000},
                                             {"Two", 21'000, 4'000, 21'000},
                                             {"Three", 35'000, 2'000, 35'000}});
    return lines[kChosen];
  };
  CHECK(exported(0) == std::vector<FiledLine>{{"One", 1'000, 1'000, 1'000},
                                              {"Two", 21'000, 4'000, 21'000},
                                              {"Three", 35'000, 2'000, 35'000}});
  CHECK(exported(500) == std::vector<FiledLine>{{"One", 1'500, 1'000, 1'000},
                                                {"Two", 21'500, 4'000, 21'000},
                                                {"Three", 35'500, 2'000, 35'000}});
  // Earlier than the first image: the line that ends before it is gone, the other keeps what is left of it.
  // Each stays beside its image in the file, where a player reads it in time.
  CHECK(exported(-23'000) == std::vector<FiledLine>{{"Two", 0, 2'000, 0}, {"Three", 12'000, 2'000, 12'000}});
}

// The index of an MP4 moves to the head once everything is written: the write position then says where the
// index ends, not how long the file is.
TEST_CASE("Mux: the size announced is the finished file's", "[export][muxer]") {
  const std::filesystem::path source = source_with_audio();
  for (const char* extension : {".mkv", ".mp4", ".mov"}) {
    CAPTURE(extension);
    const Exported file = exported_track(source, extension);
    CHECK(file.announced == file.size);
  }
}

}  // namespace
}  // namespace kirari::exporter
