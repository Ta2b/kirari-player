// Exporting a file through the playback chain (Export tab of the settings menu): the same engines
// (chain_setup.h) and the same gpu stage, but without a clock, so without a pair skipped for lateness: each
// frame is made, at least as fine as live. Each ring frame is rendered at the export's size and converted to
// YUV by libplacebo (placebo_export.h), or written directly into an encoder frame by the CUDA sink
// (export_sink.h), then encoded by the GPU's hardware encoder and written to MKV, MP4 or MOV with the
// tracks of the source the container takes (export/export_writer.h). The anime HDR grade is applied as during
// playback (export_grade, docs/anime-hdr.md).
//
// Playback is closed during the export (video memory goes to the engines) and the window shows the progress.
// Escape or q, twice within 5 s, cancel (the partial file is deleted); closing the window asks for
// confirmation, then quits. A video dropped or opened by another launch meanwhile plays after it
// (DropCheck::hold).
#pragma once

#include <cstdint>
#include <string>

#include "app/play/export/export_job.h"
#include "app/play/player/player_engines.h"

namespace kirari::app::play {

enum class ExportEnd : std::uint8_t {
  Done,       // file written
  Cancelled,  // Escape or q
  Failed,     // refused or stopped on the way; notice says why
  Quit,       // window closed during the export or its preparation
};

struct ExportOutcome {
  ExportEnd end = ExportEnd::Done;
  i18n::Translated notice;  // to announce when playback resumes
};

ExportOutcome run_export(Player& p, const ExportJob& job);

}  // namespace kirari::app::play
