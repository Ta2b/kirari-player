// What stops an export on the way (export_checks.h).
#include "app/play/export/export_checks.h"

#include <utility>
#include <variant>

#include "app/play/ui/controls.h"
#include "app/play/ui/visible_error.h"
#include "core/log.h"
#include "core/overloaded.h"

namespace kirari::app::play {

// --- The prepared chain ---

namespace {

bool engine_fallback(const StageNote& note) {
  return note.change == StageChange::Fallback && note.part == StagePart::Engine;
}

i18n::Translated temporal_fix_gap() {
  return i18n::ui_tr("Export stopped: temporal stabilization could not be prepared, the file would lack it");
}

i18n::Translated gmfss_gap() {
  return i18n::ui_tr(
      "Export stopped: GMFSS could not be prepared, the export does not put RIFE in its place");
}

i18n::Translated drba_gap() {
  return i18n::ui_tr(
      "Export stopped: DistilDRBA could not be prepared, the export does not put RIFE in its place");
}

}  // namespace

std::optional<i18n::Translated> export_chain_gap(const PreparedStages& stages) {
  if (!stages.left_out.empty()) return i18n::ui_tr_format("Export stopped: {}", stages.left_out.front());
  for (const StageNote& note : stages.notes) {
    if (engine_fallback(note)) continue;
    if (note.part == StagePart::TemporalFix) return temporal_fix_gap();
    if (note.part == StagePart::Gmfss) return gmfss_gap();
    if (note.change == StageChange::Cancelled) {
      return note.stage == ChainStage::Upscale
                 ? i18n::ui_tr("Export stopped: the upscaling engine build was cancelled")
                 : i18n::ui_tr("Export stopped: the interpolation engine build was cancelled");
    }
    return note.stage == ChainStage::Upscale
               ? i18n::ui_tr_format("Export stopped: upscaling could not be prepared ({})",
                                    visible_error(note.refusal))
               : i18n::ui_tr_format("Export stopped: interpolation could not be prepared ({})",
                                    visible_error(note.refusal));
  }
  if (stages.temporal_fix_wanted && !stages.temporal_fix) return temporal_fix_gap();
  if (stages.gmfss_wanted && !stages.gmfss) return gmfss_gap();
  if (stages.drba_wanted && !stages.drba) return drba_gap();
  return std::nullopt;
}

i18n::Translated export_fallbacks(const std::vector<StageNote>& notes) {
  bool upscale = false;
  bool motion = false;
  for (const StageNote& note : notes) {
    if (!engine_fallback(note)) continue;
    (note.stage == ChainStage::Upscale ? upscale : motion) = true;
  }
  i18n::Translated text;
  if (upscale) text = i18n::ui_tr(" — upscaling ran on a fallback engine");
  if (motion) text = text + i18n::ui_tr(" — interpolation ran on a fallback engine");
  return text;
}

// --- The gpu thread's mailbox ---

void take_export_message(MainInbox::Message& message, std::deque<RingFrame>& waiting,
                         std::optional<StreamEnded>& ended, std::optional<Refusal>& failure) {
  std::visit(
      core::Overloaded{[&](RingFrame& frame) { waiting.push_back(frame); }, [](subs::SubtitleFrame&) {},
                       [](const SubtitlesOutdated&) {}, [&](const StreamEnded& end) { ended = end; },
                       [&](const StageRefusal& refusal) {
                         log_channel("app")->warn("export: {}: {}", refusal.stage, refusal.refusal.detail);
                         if (failure) return;
                         failure = refusal.refusal;
                         if (failure->code == RefusalCode::SourceResized) failure->key = kExportResizedKey;
                       }},
      message);
}

i18n::Translated export_cut_short(const StreamEnded& ended, std::int64_t duration_us,
                                  std::int64_t played_duration_us) {
  const auto cut_us = ended.read.cut_short_at(duration_us, played_duration_us);
  if (!cut_us) return {};
  return i18n::ui_tr_format(" — warning: the source stops at {} of {}, it may be incomplete",
                            format_clock(*cut_us, duration_us), format_clock(duration_us, duration_us));
}

}  // namespace kirari::app::play
