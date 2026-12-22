// The export's anime HDR grade; the contract is in export_grade.h.
#include "app/play/export/export_grade.h"

#include <optional>

#include "app/play/live/chain.h"
#include "app/play/live/chain_shots.h"

namespace kirari::app::play {
namespace {

bool hdr_color(const ColorInfo& source) {
  return source.transfer == Transfer::Pq || source.transfer == Transfer::Hlg;
}

}  // namespace

ExportGraded graded_export(const ExportJob& job, const ColorInfo& source, double series_apl_nits,
                           const std::filesystem::path& luts_dir) {
  const bool source_hdr = hdr_color(source);
  ExportGraded out{.look = export_grade(job.chain, source_hdr, job.codec, job.range)};
  if (out.look == ExportGrade::None) return out;
  PlaySettings s = job.chain;
  s.hdr_native = out.look == ExportGrade::Hdr10;
  s.true_hdr_peak = 0;
  s.grade_values.series_apl_nits = series_apl_nits;
  const render::GradeChoice choice = grade_of(s, kExportPeakNits, std::nullopt, std::nullopt, source_hdr);
  if (out.look == ExportGrade::Hdr10) {
    out.params = choice.pq;
  } else if (choice.sdr_anime) {
    out.params = *choice.sdr_anime;
    out.params->sdr_gamma = 2.4;
  }
  if (!out.params)
    return ExportGraded{.refused = Refusal{RefusalCode::FeatureUnavailable, "no grade for this target"}};
  if (out.look == ExportGrade::Hdr10) out.looks = load_looks(s, luts_dir).luts;  // SDR turns it off
  return out;
}

bool export_reads_shots(const ExportJob& job, const ColorInfo& source, Factor factor, bool shot_plan) {
  if (factor.num > factor.den) return true;
  const bool source_hdr = hdr_color(source);
  const ExportGrade look = export_grade(job.chain, source_hdr, job.codec, job.range);
  return look != ExportGrade::None &&
         wants_shots(job.chain, {.source_hdr = source_hdr, .hdr_output = look == ExportGrade::Hdr10},
                     shot_plan);
}

}  // namespace kirari::app::play
