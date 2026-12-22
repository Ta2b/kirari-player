// The export's anime HDR grade: its parameters for the target, and what it reads of the shot pre-analysis.
// Playback takes the depth of its blacks from the average key of the series (series_apl_of,
// chain/plan/anime_shots.h): the export takes the same, or its blacks would differ from those on screen
// (docs/anime-hdr.md). No per-shot curve: a file has one grade.
#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>

#include "app/play/export/export_job.h"
#include "core/types.h"
#include "render/cube_lut.h"
#include "render/grade_params.h"

namespace kirari::app::play {

// The parameters for the target, and the look's LUT stack in HDR10. At peak kExportPeakNits, without true
// black (the file's screen is not known); in SDR, BT.1886's exponent, as on an SDR screen.
struct ExportGraded {
  ExportGrade look = ExportGrade::None;
  std::optional<render::GradeParams> params;
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> looks{};
  // The grade asked for and refused: the export goes on without it and its notice says why.
  std::optional<Refusal> refused;
  std::string_view label() const { return look == ExportGrade::Hdr10 ? "HDR · " : ""; }
};

// series_apl_nits: series_apl_of the video's shots, 0 if they are not known.
ExportGraded graded_export(const ExportJob& job, const ColorInfo& source, double series_apl_nits,
                           const std::filesystem::path& luts_dir);

// Whether the export reads the shots: its interpolation for the cuts, its grade for the series where playback
// would read them at the same output (wants_shots).
bool export_reads_shots(const ExportJob& job, const ColorInfo& source, Factor factor, bool shot_plan);

}  // namespace kirari::app::play
