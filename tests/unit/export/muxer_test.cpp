// Les pistes copiées d'un export (export/muxer.h) devant une source qui hésite : une panne d'E/S passagère,
// un bloc abîmé ou une erreur que MP4 cache derrière une fin de fichier se retentent comme la lecture de la
// vidéo (av/read_retry.h), et l'audio va jusqu'au bout ; une panne qui dure, ou qui ne guérit pas, arrête les
// copies et le dit (copy_error), la vidéo encodée reste ; un arrêt demandé coupe l'attente.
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

// Un export de kFrames paquets vidéo factices sur la source, ses lectures copiées faussées par fault.
Written export_with(const CopyReadFault& fault, const std::stop_token& stop = {}) {
  const std::filesystem::path output = kirari::test::scratch_root() / "kirari-export-muxer.mkv";
  std::filesystem::remove(output);
  auto muxer = Muxer::open(source_with_audio(), output);
  REQUIRE(muxer);
  muxer->fail_copy_reads(fault);
  // Le contexte d'un encodeur, sans l'ouvrir : le mux n'en lit que la description de la piste.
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

TEST_CASE("Mux : une lecture qui hésite se retente, l'audio va jusqu'au bout", "[export][muxer]") {
  const Written clean = export_with({});
  REQUIRE(clean.audio_packets > 4);
  CHECK(clean.video_packets == kFrames);
  CHECK(clean.copy_error.empty());

  SECTION("Panne d'E/S passagère") {
    const Written w = export_with({.after_packets = 4, .count = 3, .error = AVERROR(EIO)});
    CHECK(w.audio_packets == clean.audio_packets);
    CHECK(w.copy_error.empty());
  }
  SECTION("Bloc abîmé") {
    const Written w = export_with({.after_packets = 4, .count = 3, .error = AVERROR_INVALIDDATA});
    CHECK(w.audio_packets == clean.audio_packets);
    CHECK(w.copy_error.empty());
  }
  SECTION("Erreur d'E/S cachée derrière une fin de fichier") {
    const Written w =
        export_with({.after_packets = 4, .count = 2, .error = AVERROR(ETIMEDOUT), .sticky_eof = true});
    CHECK(w.audio_packets == clean.audio_packets);
    CHECK(w.copy_error.empty());
  }
}

TEST_CASE("Mux : une panne qui dure arrête les copies et le dit, la vidéo reste", "[export][muxer]") {
  const Written clean = export_with({});
  SECTION("Attente épuisée") {
    const Written w =
        export_with({.after_packets = 4, .count = 1'000, .error = AVERROR(EIO), .io_budget_ms = 100});
    CHECK(w.audio_packets < clean.audio_packets);
    CHECK_FALSE(w.copy_error.empty());
    CHECK(w.video_packets == kFrames);
  }
  SECTION("Erreur qui ne guérit pas : pas d'attente") {
    const auto start = std::chrono::steady_clock::now();
    const Written w = export_with({.after_packets = 4, .count = 1'000, .error = AVERROR(ENOMEM)});
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
    CHECK(w.audio_packets < clean.audio_packets);
    CHECK_FALSE(w.copy_error.empty());
    CHECK(w.video_packets == kFrames);
  }
}

TEST_CASE("Mux : un arrêt demandé coupe l'attente d'une panne", "[export][muxer]") {
  std::stop_source stop;
  stop.request_stop();
  const auto start = std::chrono::steady_clock::now();
  const Written w =
      export_with({.after_packets = 4, .count = 1'000, .error = AVERROR(EIO)}, stop.get_token());
  // Sans l'arrêt, les 20 s d'attente de la règle passeraient avant d'arrêter les copies.
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
  CHECK(w.copy_error.empty());  // l'export est abandonné : rien à dire
  CHECK(w.video_packets == kFrames);
}

}  // namespace
}  // namespace kirari::exporter
