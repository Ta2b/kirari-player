// The export's grade: the same deep blacks as playback, from the same shots.
#include "app/play/export/export_grade.h"

#include <optional>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/live/chain.h"

namespace kirari::app::play {
namespace {

ExportJob graded_job(exporter::Codec codec) {
  ExportJob job;
  job.chain.grade = true;
  job.chain.flash_guard = false;
  job.chain.rife_factor = 0;
  job.codec = codec;
  return job;
}

// What playback gives the grade on a screen of the export's peak, for the same series (set_grade).
render::GradeChoice played(PlaySettings s, double series_apl_nits, bool hdr) {
  s.hdr_native = hdr;
  s.true_hdr_peak = 0;
  s.grade_values.series_apl_nits = series_apl_nits;
  return grade_of(s, kExportPeakNits);
}

}  // namespace

TEST_CASE("Export: the grade takes the series of deep blacks playback takes", "[app][export]") {
  const auto luts = kirari::test::scratch_root() / "kirari-export-no-luts";
  for (const double series : {20.0, 81.0}) {
    CAPTURE(series);
    const ExportJob hdr = graded_job(exporter::Codec::Hevc);
    const ExportGraded pq = graded_export(hdr, ColorInfo{}, series, luts);
    REQUIRE(pq.look == ExportGrade::Hdr10);
    REQUIRE(pq.params);
    CHECK(pq.params->fs_series > 0.0);
    CHECK(pq.params->fs_series == Catch::Approx(played(hdr.chain, series, true).pq->fs_series));

    const ExportJob sdr = graded_job(exporter::Codec::H264);
    const ExportGraded bt709 = graded_export(sdr, ColorInfo{}, series, luts);
    REQUIRE(bt709.look == ExportGrade::Sdr);
    REQUIRE(bt709.params);
    CHECK(bt709.params->fs_series > 0.0);
    CHECK(bt709.params->fs_series == Catch::Approx(played(sdr.chain, series, false).sdr_anime->fs_series));
    CHECK(bt709.params->fs_apl < 0.0);  // no per-shot curve in a file
  }
  // Without a pre-analysis, the shader's average key.
  CHECK(graded_export(graded_job(exporter::Codec::Hevc), ColorInfo{}, 0.0, luts).params->fs_series < 0.0);
}

TEST_CASE("Export: it reads the shots where playback does", "[app][export]") {
  const Factor still{};
  const Factor twice{.num = 2, .den = 1};
  const ColorInfo sdr;
  const ColorInfo pq{.transfer = Transfer::Pq};
  ExportJob job = graded_job(exporter::Codec::Hevc);
  // The cuts of the interpolation, whatever the source and the grade.
  CHECK(export_reads_shots(job, sdr, twice, false));
  CHECK(export_reads_shots(job, pq, twice, false));
  // Without it, the grade: in HDR10, playback only analyses the shots for the flash limiter.
  CHECK_FALSE(export_reads_shots(job, sdr, still, false));
  job.chain.flash_guard = true;
  CHECK(export_reads_shots(job, sdr, still, false));
  job.chain.flash_guard = false;
  job.codec = exporter::Codec::H264;
  CHECK(export_reads_shots(job, sdr, still, false));
  // Nothing of it reaches the file: an HDR source, or the grade unticked.
  job.chain.flash_guard = true;
  CHECK_FALSE(export_reads_shots(job, pq, still, false));
  job.chain.grade = false;
  CHECK_FALSE(export_reads_shots(job, sdr, still, false));
}

}  // namespace kirari::app::play
