// The pure export computations: chain, encoded size, frame rate, file name, depth.
#include "app/play/export/export_job.h"

#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/export/export_depth.h"
#include "app/play/session/scripted_input.h"
#include "core/utf8_path.h"
#include "french_ui.h"

namespace kirari::app::play {

TEST_CASE("Export : le menu et le nom gardent la cadence des sources non interpolées", "[app][export]") {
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

TEST_CASE("Export : la chaîne sans HDR adaptatif ni grade", "[app][export]") {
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

TEST_CASE("Export : la sortie de la chaîne est la taille de travail, doublée par SPAN", "[app][export]") {
  kirari::app::play::FrenchUi french;
  PlaySettings s;
  s.work_height = 720;
  CHECK(chain_output(s, 1920, 1080) == ExportSize{.width = 2560, .height = 1440});
  CHECK(chain_output(s, 1280, 720) == ExportSize{.width = 2560, .height = 1440});
  CHECK(chain_output(s, 720, 480) == ExportSize{.width = 1440, .height = 960});  // under 720: as is
  s.upscale = false;
  CHECK(chain_output(s, 1920, 1080) == ExportSize{.width = 1280, .height = 720});
  // "Restore line art" off, SPAN does not run on a 1080p and the source is kept.
  s.upscale = true;
  s.restore_lines = false;
  CHECK(chain_output(s, 1920, 1080) == ExportSize{.width = 1920, .height = 1080});
  CHECK(chain_output(s, 720, 480) == ExportSize{.width = 1440, .height = 960});  // SPAN tourne
  // Never beyond 4K: a 1440p without reduction is brought down to 1080p before SPAN.
  s.restore_lines = true;
  s.work_height = 0;
  CHECK(chain_output(s, 2560, 1440) == ExportSize{.width = 3840, .height = 2160});
  CHECK(chain_output(s, 3840, 2160) == ExportSize{.width = 3840, .height = 2160});
}

TEST_CASE("Export : le grade HDR anime, en HDR10 ou en SDR selon le codec et le choix de l'onglet",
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

TEST_CASE("Export : taille exacte de la chaîne ou de la source, hauteur fixe paire", "[app][export]") {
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

TEST_CASE("Export : fréquence de la source multipliée par l'interpolation, réduite", "[app][export]") {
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

TEST_CASE("Export : le nom du fichier et l'écran de l'export écrivent la fréquence de la même façon",
          "[app][export]") {
  CHECK(export_rate_text({.num = 48'000, .den = 1'001}) == "47.952");
  CHECK(export_rate_text({.num = 24'000, .den = 1'001}) == "23.976");
  CHECK(export_rate_text({.num = 48, .den = 1}) == "48");
  CHECK(export_rate_text({.num = 75, .den = 2}) == "37.5");
  CHECK(export_rate_text({.num = 0, .den = 1}).empty());
  CHECK(export_rate_text({.num = 24, .den = 0}).empty());
}

TEST_CASE("Export : nom proposé à côté de la source, numéroté s'il est pris", "[app][export]") {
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

TEST_CASE("Export : « export » de --keys lance l'export de la chaîne en cours sans clic", "[app][export]") {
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
  // Lossless, for the quality benches (tools/bench/petits_gpu.py).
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

TEST_CASE("Export : libellé du codec et de la qualité", "[app][export]") {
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

TEST_CASE("Export : profil débit avec plusieurs voies de calcul, profondeur d'avant sinon", "[app][export]") {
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

}  // namespace kirari::app::play
