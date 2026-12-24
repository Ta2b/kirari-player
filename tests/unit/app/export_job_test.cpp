// The pure export computations: chain, copied tracks, encoded size, frame rate, file name, room needed,
// depth.
#include "app/play/export/export_job.h"

#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
}

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/export/export_depth.h"
#include "app/play/session/external_subtitles.h"
#include "app/play/session/scripted_input.h"
#include "app/play/ui/visible_error.h"
#include "core/utf8_path.h"
#include "french_ui.h"

namespace kirari::app::play {

TEST_CASE("Export: the menu and the name keep the frame rate of non-interpolated sources", "[app][export]") {
  PlaySettings s;
  s.rife_auto = true;
  s.rife_factor = 10;
  CHECK(export_factor(s, 24.0) == Factor{.num = 2, .den = 1});
  CHECK(export_factor(s, 0.0) == Factor{.num = 2, .den = 1});
  CHECK(export_factor(s, 59.94).num <= export_factor(s, 59.94).den);
  CHECK(export_rate({.num = 60'000, .den = 1'001}, export_factor(s, 59.94)) ==
        media::Rational{.num = 60'000, .den = 1'001});
  s.rife_auto = false;
  s.rife_factor = 3;
  s.rife_factor_den = 2;
  CHECK(export_factor(s, 30.0) == Factor{.num = 3, .den = 2});
  CHECK(export_factor(s, 50.0).num <= export_factor(s, 50.0).den);
}
namespace {

// An empty folder, erased at the end of the test.
struct TempDir {
  explicit TempDir(const char* test)
      : path(kirari::test::scratch_root() / std::format("kirari-export-job-{}", test)) {
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  std::filesystem::path path;
};

}  // namespace

TEST_CASE("Export: the chain without adaptive HDR or grade", "[app][export]") {
  kirari::app::play::FrenchUi french;
  PlaySettings s;
  s.hdr_native = true;
  s.grade = true;
  s.rife_factor = 4;
  s.rife_auto = false;
  const PlaySettings out = export_chain(s);
  CHECK_FALSE(out.hdr_native);
  CHECK_FALSE(out.grade);
  CHECK(out.upscale == s.upscale);
  CHECK(out.rife_factor == 4);
  CHECK(out.work_height == s.work_height);
  s.rife_auto = true;  // playback's Auto becomes ×2
  CHECK(factor_of(export_chain(s)) == kirari::app::play::Factor{.num = 2, .den = 1});
  CHECK(export_factor(s) == factor_of(export_chain(s)));
  s.rife_factor = 1;
  CHECK(export_factor(s) == kirari::app::play::Factor{.num = 1, .den = 1});
  CHECK_FALSE(export_chain(s).rife_auto);
}

TEST_CASE("Export: the chain's output is the working size, doubled by SPAN", "[app][export]") {
  kirari::app::play::FrenchUi french;
  PlaySettings s;
  s.work_height = 720;
  CHECK(chain_output(s, 1920, 1080) == ExportSize{.width = 2560, .height = 1440});
  CHECK(chain_output(s, 1280, 720) == ExportSize{.width = 2560, .height = 1440});
  CHECK(chain_output(s, 720, 480) == ExportSize{.width = 1440, .height = 960});  // under 720: as is
  // Without upscaling the export keeps the source's size, like playback (E09-02).
  s.upscale = false;
  CHECK(chain_output(s, 1920, 1080) == ExportSize{.width = 1920, .height = 1080});
  // "Restore line art" off, SPAN does not run on a 1080p and the source is kept.
  s.upscale = true;
  s.restore_lines = false;
  CHECK(chain_output(s, 1920, 1080) == ExportSize{.width = 1920, .height = 1080});
  CHECK(chain_output(s, 720, 480) == ExportSize{.width = 1440, .height = 960});  // SPAN runs
  // Never beyond 4K: a 1440p without reduction is brought down to 1080p before SPAN.
  s.restore_lines = true;
  s.work_height = 0;
  CHECK(chain_output(s, 2560, 1440) == ExportSize{.width = 3840, .height = 2160});
  CHECK(chain_output(s, 3840, 2160) == ExportSize{.width = 3840, .height = 2160});
}

TEST_CASE("Export: the anime HDR grade, in HDR10 or SDR depending on the codec and the tab's choice",
          "[app][export]") {
  PlaySettings s;
  s.grade = true;
  CHECK(export_grade(s, false, exporter::Codec::Hevc) == ExportGrade::Hdr10);
  CHECK(export_grade(s, false, exporter::Codec::Av1) == ExportGrade::Hdr10);
  CHECK(export_grade(s, false, exporter::Codec::Lossless) == ExportGrade::Hdr10);
  CHECK(export_grade(s, false, exporter::Codec::H264) == ExportGrade::Sdr);  // 8 bits: no PQ
  CHECK(export_grade(s, true, exporter::Codec::Hevc) == ExportGrade::None);  // source already HDR: as is
  // The Export tab's choice: SDR forced everywhere; HDR10 impossible in H.264, which stays in SDR.
  CHECK(export_grade(s, false, exporter::Codec::Hevc, ExportRange::Sdr) == ExportGrade::Sdr);
  CHECK(export_grade(s, false, exporter::Codec::Av1, ExportRange::Hdr10) == ExportGrade::Hdr10);
  CHECK(export_grade(s, false, exporter::Codec::H264, ExportRange::Hdr10) == ExportGrade::Sdr);
  CHECK(export_grade(s, true, exporter::Codec::Hevc, ExportRange::Sdr) == ExportGrade::None);
  CHECK_FALSE(export_range_allowed(ExportRange::Hdr10, exporter::Codec::H264));
  CHECK(export_range_allowed(ExportRange::Sdr, exporter::Codec::H264));
  CHECK(export_range_allowed(ExportRange::Hdr10, exporter::Codec::Hevc));
  // An HDR source, exported as is, keeps its curve on the 8 bits of H.264.
  CHECK(export_banding(true, exporter::Codec::H264));
  CHECK_FALSE(export_banding(false, exporter::Codec::H264));
  CHECK_FALSE(export_banding(true, exporter::Codec::Hevc));
  CHECK_FALSE(export_banding(true, exporter::Codec::Av1));
  CHECK_FALSE(export_banding(true, exporter::Codec::Lossless));
  s.grade = false;  // the Export tab's box, separate from playback
  CHECK(export_grade(s, false, exporter::Codec::Hevc) == ExportGrade::None);
  CHECK(export_grade(s, false, exporter::Codec::Hevc, ExportRange::Hdr10) == ExportGrade::None);

  CHECK_FALSE(export_color(ExportGrade::None).has_value());  // the source's label
  const std::optional<ColorInfo> sdr = export_color(ExportGrade::Sdr);
  REQUIRE(sdr.has_value());
  CHECK(sdr->transfer == Transfer::Bt1886);
  CHECK(sdr->primaries == Primaries::Bt709);
  CHECK_FALSE(sdr->hdr.has_value());
  const std::optional<ColorInfo> hdr = export_color(ExportGrade::Hdr10);
  REQUIRE(hdr.has_value());
  CHECK(hdr->transfer == Transfer::Pq);
  CHECK(hdr->primaries == Primaries::Bt2020);
  CHECK(hdr->matrix == ColorMatrix::Bt2020Ncl);
  REQUIRE(hdr->hdr.has_value());
  CHECK(hdr->hdr->max_luminance == static_cast<float>(kExportPeakNits));
  CHECK(hdr->hdr->max_cll == static_cast<float>(kExportPeakNits));
}

TEST_CASE("Export: exact size of the chain or the source, fixed even height", "[app][export]") {
  kirari::app::play::FrenchUi french;
  const ExportSize chain{.width = 2560, .height = 1440};
  const ExportSize source{.width = 1920, .height = 1080};
  CHECK(export_size(chain, source, kExportChainHeight) == chain);
  CHECK(export_size(chain, source, kExportSourceHeight) == source);
  CHECK(export_size(chain, source, 2160) == ExportSize{.width = 3840, .height = 2160});
  CHECK(export_size(chain, source, 720) == ExportSize{.width = 1280, .height = 720});
  // The exact size does not become 854x480 without an explicit choice: 4:2:0 refuses it.
  CHECK(export_size({.width = 853, .height = 480}, source, kExportChainHeight) ==
        ExportSize{.width = 853, .height = 480});
  CHECK(export_size_problem({.width = 853, .height = 480}));
  CHECK(export_size({.width = 1706, .height = 960}, source, 1080) ==
        ExportSize{.width = 1920, .height = 1080});
  // 4:2:0 requires even dimensions, at least 2 × 2.
  CHECK(export_size({.width = 1, .height = 1}, source, kExportChainHeight) ==
        ExportSize{.width = 1, .height = 1});
  CHECK(export_size_problem({.width = 1, .height = 1}));
  CHECK_FALSE(export_size_problem({.width = 2, .height = 2}));
}

TEST_CASE("Export: source frame rate multiplied by the interpolation, reduced", "[app][export]") {
  kirari::app::play::FrenchUi french;
  const media::Rational ntsc{.num = 24'000, .den = 1'001};
  CHECK(export_rate(ntsc, Factor{.num = 3, .den = 1}) == media::Rational{.num = 72'000, .den = 1'001});
  CHECK(export_rate(ntsc, Factor{.num = 2, .den = 1}) == media::Rational{.num = 48'000, .den = 1'001});
  CHECK(export_rate(ntsc, Factor{.num = 5, .den = 2}) == media::Rational{.num = 60'000, .den = 1'001});
  CHECK(export_rate({.num = 25, .den = 1}, Factor{.num = 3, .den = 2}) ==
        media::Rational{.num = 75, .den = 2});
  // Without interpolation (0 or ×1): the source's frame rate, reduced.
  CHECK(export_rate(ntsc, Factor{}) == ntsc);
  CHECK(export_rate(ntsc, Factor{.num = 1, .den = 1}) == ntsc);
  CHECK(export_rate({.num = 48, .den = 2}, Factor{}) == media::Rational{.num = 24, .den = 1});
  // Unknown: {0, 1}.
  CHECK(export_rate({.num = 0, .den = 1}, Factor{.num = 2, .den = 1}).num == 0);
}

TEST_CASE("Export: the file name and the export screen write the frame rate the same way", "[app][export]") {
  CHECK(export_rate_text({.num = 48'000, .den = 1'001}) == "47.952");
  CHECK(export_rate_text({.num = 24'000, .den = 1'001}) == "23.976");
  CHECK(export_rate_text({.num = 48, .den = 1}) == "48");
  CHECK(export_rate_text({.num = 75, .den = 2}) == "37.5");
  CHECK(export_rate_text({.num = 0, .den = 1}).empty());
  CHECK(export_rate_text({.num = 24, .den = 0}).empty());
}

TEST_CASE("Export: name proposed next to the source, numbered if taken", "[app][export]") {
  kirari::app::play::FrenchUi french;
  const TempDir dir("name");
  const std::filesystem::path source = dir.path / core::path_from_utf8("Épisode 01.mkv");
  const ExportSize size{.width = 3840, .height = 2160};
  const std::filesystem::path first = default_export_path(source, size, {.num = 48'000, .den = 1'001});
  CHECK(first.parent_path() == dir.path);
  CHECK(core::to_utf8(first.filename()) == "Épisode 01 [kirari 3840x2160 47.952fps].mkv");
  CHECK(core::to_utf8(default_export_path(source, size, {.num = 48, .den = 1}).filename()) ==
        "Épisode 01 [kirari 3840x2160 48fps].mkv");
  CHECK(core::to_utf8(default_export_path(source, size, {}).filename()) ==
        "Épisode 01 [kirari 3840x2160].mkv");

  std::ofstream(first).put('x');
  CHECK(core::to_utf8(default_export_path(source, size, {.num = 48'000, .den = 1'001}).filename()) ==
        "Épisode 01 [kirari 3840x2160 47.952fps] (2).mkv");
}

TEST_CASE("Export: the proposed path stays within what Windows opens", "[app][export]") {
  const std::filesystem::path dir = core::path_from_utf8("/v/" + std::string(180, 'd'));
  const std::filesystem::path source =
      dir / core::path_from_utf8("Épisode 01 " + std::string(60, 'n') + ".mkv");
  const ExportSize size{.width = 3840, .height = 2160};
  constexpr std::size_t kWindows = 259;
  const std::filesystem::path path = default_export_path(source, size, {.num = 48, .den = 1}, kWindows);
  // " (2)" to " (999)" may still be added.
  CHECK(path.native().size() + std::string_view(" (999)").size() <= kWindows);
  CHECK(path.parent_path() == dir);
  const std::string name = core::to_utf8(path.filename());
  CHECK(name.starts_with("Épisode 01 n"));
  CHECK(name.ends_with("n [kirari 3840x2160 48fps].mkv"));
  // A path that fits keeps its whole name, and so does any path without that limit.
  CHECK(core::to_utf8(default_export_path("/v/ep.mkv", size, {}, kWindows).filename()) ==
        "ep [kirari 3840x2160].mkv");
  CHECK(core::to_utf8(default_export_path(source, size, {}, 4096).filename()).contains(std::string(60, 'n')));
}

TEST_CASE("Export: \"export\" from --keys starts the export of the current chain without a click",
          "[app][export]") {
  kirari::app::play::FrenchUi french;
  const TempDir dir("keys");
  const std::filesystem::path source = dir.path / "clip.mkv";
  PlaySettings running;
  running.rife_factor = 2;
  running.rife_factor_den = 1;
  running.hdr_native = true;
  media::TrackInfo video;
  video.width = 1920;
  video.height = 1080;
  video.frame_rate = {.num = 24'000, .den = 1'001};

  CHECK_FALSE(scripted_export("Space", running, video, source));
  CHECK_FALSE(scripted_export("exporter", running, video, source));
  const auto job = scripted_export("export", running, video, source);
  REQUIRE(job);
  CHECK(job->chain == running);  // export_run.h removes RTX HDR itself (export_chain)
  CHECK(job->height == kExportChainHeight);
  CHECK(job->codec == exporter::Codec::Hevc);
  CHECK(job->quality == exporter::Quality::VeryHigh);
  // The proposed name: the chain's output (720p ×2 by default) at the interpolated frame rate.
  CHECK(job->output == dir.path / "clip [kirari 2560x1440 47.952fps].mkv");

  const auto named = scripted_export("export=/tmp/sortie.mkv", running, video, source);
  REQUIRE(named);
  CHECK(named->output == std::filesystem::path("/tmp/sortie.mkv"));
  CHECK(named->codec == exporter::Codec::Hevc);
  // Lossless, for the quality benches (tools/bench/small_gpus.py).
  const auto lossless = scripted_export("export-lossless=/tmp/sortie.mkv", running, video, source);
  REQUIRE(lossless);
  CHECK(lossless->codec == exporter::Codec::Lossless);
  CHECK(lossless->output == std::filesystem::path("/tmp/sortie.mkv"));
  CHECK(scripted_export("export-lossless", running, video, source)->codec == exporter::Codec::Lossless);
  CHECK_FALSE(scripted_export("export-losslessly", running, video, source));
  video.frame_rate = {.num = 60, .den = 1};
  const auto sixty = scripted_export("export", running, video, source);
  REQUIRE(sixty);
  CHECK(sixty->output == dir.path / "clip [kirari 2560x1440 60fps].mkv");
}

TEST_CASE("Export: codec and quality label", "[app][export]") {
  {
    kirari::app::play::FrenchUi french;
    CHECK(std::string_view(codec_label(exporter::Codec::Lossless)) ==
          "FFV1 4:2:0 10 bits, sans perte du codec");
    CHECK(std::string_view(quality_label(exporter::Quality::High)) == "Haute qualité");
  }
  // The interface in English: no more "Très haute" in the quality list.
  CHECK(std::string_view(quality_label(exporter::Quality::Standard)) == "Standard quality");
  CHECK(std::string_view(codec_label(exporter::Codec::Lossless)) == "FFV1 4:2:0 10-bit, lossless codec");
}

TEST_CASE("Export: throughput profile with several compute lanes, previous depth otherwise",
          "[app][export]") {
  kirari::app::play::FrenchUi french;
  const ExportDepth one = export_depth(1);
  CHECK_FALSE(one.throughput);
  CHECK(one.ring_slots == 4);
  CHECK(one.buffers == 7);
  CHECK(one.queue == 4);
  const ExportDepth three = export_depth(3);
  CHECK(three.throughput);
  CHECK(three.ring_slots == 8);  // two ×3 pairs and enough to convert
  CHECK(three.queue == 8);
  // The queue fills: a frame handed over keeps its buffer, like the one being encoded and the previous one
  // the fixed frame rate repeats.
  CHECK(three.buffers > three.queue + kWriterHeldBeyondQueue);
}

// D41-02: the audio delay compensates an output device (kept per device); it only goes into the file when the
// tab asks for it. The subtitles' corrects the video: it goes in unless the tab refuses it. The playback's
// tracks become the file's default ones.
TEST_CASE("Export: the playback's delays go into the file, the audio's only on request", "[app][export]") {
  TrackMenu tracks;
  tracks.audio_selected = 2;
  tracks.subtitle_selected = 4;
  ExportJob job;
  PlaySettings running;
  running.audio_delay_ms = -180;
  running.subtitle_delay_ms = 500;
  const exporter::CopyChoice plain = export_copies(job, tracks, running);
  CHECK(plain.audio == 2);
  CHECK(plain.subtitle == 4);
  CHECK_FALSE(plain.subtitles_off);
  CHECK(plain.audio_delay_us == 0);
  CHECK(plain.subtitle_delay_us == 500'000);
  job.audio_delay = true;
  CHECK(export_copies(job, tracks, running).audio_delay_us == -180'000);

  tracks.subtitle_selected = kExternalSubtitleBase;  // an external file is not copied
  CHECK(export_copies(job, tracks, running).subtitle == -1);
  CHECK(export_copies(job, tracks, running).subtitle_delay_us == 0);  // it was set on that file
  tracks.subtitle_selected.reset();
  CHECK(export_copies(job, tracks, running).subtitles_off);
  CHECK(export_copies(job, tracks, running).subtitle_delay_us == 0);
  tracks.subtitle_selected = 4;
  job.subtitle_delay = false;
  CHECK(export_copies(job, tracks, running).subtitle_delay_us == 0);
}

// D41-06: a lossless export the disk cannot hold is refused before the engines, on a floor (2 bits per
// pixel); lossy codecs are not judged on an estimate.
TEST_CASE("Export: the smallest plausible size of a lossless file", "[app][export]") {
  const ExportSize uhd{.width = 3840, .height = 2160};
  const media::Rational rate{.num = 48'000, .den = 1'001};
  constexpr std::int64_t kEpisodeUs = 24LL * 60 * 1'000'000;
  const std::uintmax_t floor = export_bytes_floor(uhd, rate, kEpisodeUs, exporter::Codec::Lossless);
  CHECK(floor > 100ULL << 30);  // an episode in FFV1 4K at 48 fps: more than 100 GiB
  CHECK(floor < 200ULL << 30);
  CHECK(export_bytes_floor(uhd, rate, kEpisodeUs, exporter::Codec::Hevc) == 0);
  CHECK(export_bytes_floor(uhd, rate, 0, exporter::Codec::Lossless) == 0);
  CHECK(export_bytes_floor(uhd, {}, kEpisodeUs, exporter::Codec::Lossless) == 0);
}

// The destination is judged before the engines are prepared, the same way by the menu and the export.
TEST_CASE("Export: the destination refused before the engines", "[app][export]") {
  kirari::app::play::FrenchUi french;
  const TempDir dir("destination");
  const std::filesystem::path source = dir.path / "episode.mkv";
  std::ofstream(source).put('x');
  const std::filesystem::path output = dir.path / "episode [kirari].mkv";
  const auto never_fat = [](const std::filesystem::path&) { return false; };
  CHECK_FALSE(destination_problem(output, source, 0, never_fat));
  // The probe leaves nothing behind.
  CHECK(std::distance(std::filesystem::directory_iterator(dir.path), std::filesystem::directory_iterator()) ==
        1);

  CHECK(destination_problem(source, source, 0, never_fat));
  CHECK(destination_problem({}, source, 0, never_fat));
  CHECK(destination_problem(dir.path / "missing" / "episode.mkv", source, 0, never_fat));
  // A name the file system refuses (past 255 bytes) is refused now, not after hours of encoding.
  CHECK(destination_problem(dir.path / (std::string(300, 'a') + ".mkv"), source, 0, never_fat));
  // Room: a floor larger than any disk.
  const auto full =
      destination_problem(output, source, std::numeric_limits<std::uintmax_t>::max() / 2, never_fat);
  REQUIRE(full);
  CHECK(visible_error(*full) == "pas assez de place sur le disque");
}

// E41-03: a FAT32 drive stops a file at 4 GiB, after tens of minutes of export; it is refused up front, with
// a sentence that says why.
TEST_CASE("Export: a FAT32 destination is refused and says why", "[app][export]") {
  kirari::app::play::FrenchUi french;
  const TempDir dir("fat32");
  const std::filesystem::path source = dir.path / "episode.mkv";
  std::ofstream(source).put('x');
  const auto fat = [](const std::filesystem::path&) { return true; };
  const auto problem = destination_problem(dir.path / "episode [kirari].mkv", source, 0, fat);
  REQUIRE(problem);
  CHECK(problem->key == kExportFatKey);
  CHECK(visible_error(*problem).contains("FAT32"));
  CHECK(visible_error(*problem).contains("4 Gio"));
}

namespace {

// A track as the player's reader describes it.
media::TrackInfo file_track(int index, media::TrackKind kind, AVMediaType type, AVCodecID codec,
                            AVSampleFormat format = AV_SAMPLE_FMT_NONE) {
  AVCodecParameters* par = avcodec_parameters_alloc();
  REQUIRE(par != nullptr);
  par->codec_type = type;
  par->codec_id = codec;
  if (type == AVMEDIA_TYPE_AUDIO) {
    par->sample_rate = 48'000;
    par->format = format;
    par->ch_layout = AV_CHANNEL_LAYOUT_STEREO;
  }
  auto copied = media::CodecParameters::copy_of(*par);
  avcodec_parameters_free(&par);
  REQUIRE(copied);
  return {.index = index, .kind = kind, .parameters = std::move(*copied)};
}

}  // namespace

// The tab says before the export what its end would only say after hours.
TEST_CASE("Export: the tracks the file will not contain are known before it starts", "[app][export]") {
  using exporter::Container;
  using media::TrackKind;
  std::vector<media::TrackInfo> tracks{
      file_track(0, TrackKind::Video, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
      file_track(1, TrackKind::Audio, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY, AV_SAMPLE_FMT_S32),
      file_track(2, TrackKind::Audio, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC, AV_SAMPLE_FMT_FLTP),
      file_track(3, TrackKind::Subtitle, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_ASS),
      file_track(4, TrackKind::Subtitle, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_ASS)};
  tracks.push_back({.index = 5, .kind = TrackKind::Attachment, .filename = "font.ttf"});
  CHECK(export_left_out(tracks, 0, Container::Matroska).empty());
  CHECK(export_left_out(tracks, 0, Container::Mp4) == "audio pcm_bluray, subtitles ass, attachments");
  CHECK(export_left_out(tracks, 0, Container::Mov) == "subtitles ass, attachments");
  // The LPCM whose format the reader could not tell is not promised.
  tracks[1] = file_track(1, TrackKind::Audio, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
  tracks.push_back(file_track(6, TrackKind::Video, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG));
  tracks.back().attached_picture = true;
  CHECK(export_left_out(tracks, 0, Container::Matroska) == "audio pcm_bluray, cover image");
}

}  // namespace kirari::app::play
