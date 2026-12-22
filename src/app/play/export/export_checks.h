// What stops an export on the way, besides the encoder and the file: the export replays the requested chain,
// or nothing. A stage the preparation left out (TemporalFix or GMFSS refused or missing, a stage dropped or
// cancelled, an engine the machine does not have) stops it before encoding, and so does any refusal of the
// reading or of the gpu stage during it: hours of encoding would otherwise end in "Export done" on a file
// without that stage, or shorter than the source. A source that itself stops before its announced end is
// exported as far as it goes, and the final notice says so. Pure logic: export_run.cpp applies it.
#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/live/stage_fallback.h"
#include "app/play/player/links.h"
#include "core/types.h"

namespace kirari::app::play {

// --- The prepared chain ---

// The requested chain against what the preparation loaded (ChainEngines).
struct PreparedStages {
  bool temporal_fix_wanted = false;
  bool temporal_fix = false;  // loaded
  bool gmfss_wanted = false;  // with an interpolation the source's rate allows
  bool gmfss = false;
  bool drba_wanted = false;  // the same for DistilDRBA
  bool drba = false;
  std::vector<std::string> left_out;  // within_engines' notes: a requested stage without its engine
  std::vector<StageNote> notes;       // ChainEngines::stage_notes
};

// Why the export stops, as its notice: nothing when the chain is all there. An engine's own fallback
// (StageChange::Fallback of StagePart::Engine: fused network to whole, SPAN variant to the next) still plays
// its stage and does not stop it; export_fallbacks says it.
std::optional<i18n::Translated> export_chain_gap(const PreparedStages& stages);
// For the final notice: " — upscaling ran on a fallback engine", empty without one.
i18n::Translated export_fallbacks(const std::vector<StageNote>& notes);

// --- The gpu thread's mailbox ---

// One message during an export: a ring frame to convert, the end of the stream, or a refusal, which stops
// the export whatever its stage. Without seek or sound, a recoverable refusal of the source is a part of the
// file it could not read and treated as its end (source_loop.cpp): the file would stop there.
void take_export_message(MainInbox::Message& message, std::deque<RingFrame>& waiting,
                         std::optional<StreamEnded>& ended, std::optional<Refusal>& failure);

// For the final notice: where the source stops when it is well before the durations it announces (the file's,
// then its picture and sound's; SessionConfig), as playback says it; empty for a whole file. The user could
// erase it, thinking the export holds the episode.
i18n::Translated export_cut_short(const StreamEnded& ended, std::int64_t duration_us,
                                  std::int64_t played_duration_us);

}  // namespace kirari::app::play
