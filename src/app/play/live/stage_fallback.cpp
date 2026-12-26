// The stages a refusal retires instead of stopping playback: the contract is in stage_fallback.h.
#include "app/play/live/stage_fallback.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <utility>

#include "app/play/player/links.h"
#include "app/play/player/options.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/pumped_task.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/precision.h"
#include "core/frame.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- Refusals and signatures ---

bool watch_now(const Refusal& refusal) {
  // The window closed during the wait (run_pumped) is also a Cancelled, but not this user choice.
  return refusal.key == kWatchNowKey ||
         (refusal.code == RefusalCode::Cancelled && refusal.key != kWindowClosedKey);
}

bool engine_may_retry(const Refusal& refusal) {
  return refusal.code != RefusalCode::DeviceLost && refusal.code != RefusalCode::Cancelled &&
         !watch_now(refusal) && !preparation_stopped(refusal);
}

std::string temporal_cancel_signature(std::string_view library) {
  return std::format("temporal-fix-cancelled|{}", library);
}

std::string temporal_refusal_signature(std::string_view library, const PlaySettings& settings,
                                       int source_width, int source_height) {
  return std::format("temporal-fix-refused|{}|{}|{}|{}x{}", library, name(settings.temporal_fix),
                     settings.temporal_fix_full ? "full" : "half", source_width, source_height);
}

std::string stage_signature(ChainStage stage, const PlaySettings& s, int source_width, int source_height,
                            std::string_view library, const StageRates& rates) {
  // The work size and the source fix the engines' shape; the model, the level and the module, the graph and
  // its build. Not the reduction filter: it changes live, without touching an engine.
  const std::string common =
      std::format("{}|{}x{}|{}|{}", library, source_width, source_height, work_height_of(s), s.restore_lines);
  if (stage == ChainStage::Upscale)
    return std::format("span|{}|{}|{}", common, s.model, name(s.span_precision));
  // Interpolation also depends on SPAN: the warp order, which the highest factor and the output fix, computed
  // as the chain computes it (order_factor). Not the raw factor, which Auto rewrites according to the screen:
  // a refusal remembered at ×5 holds at ×4 (same order), and ×5 and ×2.5 are not confused. The key keeps the
  // logical dimensions (common); the effective order follows the work really decoded.
  const int output_height =
      chain_work_size(s, chain_dimension(source_width), chain_dimension(source_height)).height * kSpanFactor;
  const bool after = s.upscale && warp_after_span(s.span_order, output_height,
                                                  order_factor(s, rates.display_hz, rates.source_fps));
  // The cubic warp and the smoothed drawings change what is built and its memory: lightening the chain with
  // them tries it again.
  return std::format("motion|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}", common, name(s.motion_engine), s.rife_model,
                     name(s.gmfss_version), s.rife_fused, s.drba_fused, s.cubic_warp ? "cubic" : "linear",
                     s.smooth_drawings, s.upscale, name(s.span_order), after ? "warp-after" : "warp-before");
}

// --- Session memory ---

const StageMemory::Entry* StageMemory::find(ChainStage stage, std::string_view signature,
                                            const std::filesystem::path& file) const {
  const auto found = std::ranges::find_if(entries_, [&](const Entry& e) {
    return e.stage == stage && e.signature == signature && (!e.for_file_only() || e.file == file);
  });
  return found == entries_.end() ? nullptr : &*found;
}

void StageMemory::remember(Entry entry) {
  const auto same = [&](const Entry& e) { return e.stage == entry.stage && e.signature == entry.signature; };
  if (entry.for_file_only()) {
    // A cancellation (or a passing full memory) only holds for its video: it replaces neither the real
    // refusal of the same signature, which holds for all videos, nor another video's entry.
    if (std::ranges::any_of(entries_, [&](const Entry& e) { return same(e) && !e.for_file_only(); })) return;
    std::erase_if(entries_, [&](const Entry& e) { return same(e) && e.file == entry.file; });
    // They do not pile up endlessly over a long session: the oldest go.
    constexpr std::ptrdiff_t kMaxCancelled = 32;
    const auto per_file = [](const Entry& e) { return e.for_file_only(); };
    while (std::ranges::count_if(entries_, per_file) >= kMaxCancelled)
      entries_.erase(std::ranges::find_if(entries_, per_file));
  } else {
    // A real refusal covers any cancellation of the same signature.
    std::erase_if(entries_, same);
  }
  entries_.push_back(std::move(entry));
}

const StageMemory::Inner* StageMemory::find_inner(std::string_view key,
                                                  const std::filesystem::path& file) const {
  const auto found = std::ranges::find_if(
      inner_, [&](const Inner& i) { return i.key == key && (!passing(i.refusal) || i.file == file); });
  return found == inner_.end() ? nullptr : &*found;
}

void StageMemory::remember_inner(Inner inner) {
  std::erase_if(inner_, [&](const Inner& i) { return i.key == inner.key; });
  inner_.push_back(std::move(inner));
}

std::string inner_key(std::string_view what, std::string_view library, const std::filesystem::path& model,
                      int width, int height) {
  return std::format("{}|{}|{}|{}x{}", what, library, core::to_utf8(model), width, height);
}

void InnerFallbacks::note(ChainStage stage, const Refusal& refusal, StagePart part, bool fresh) {
  // One note per stage and part: the panel says a fallback is playing, with the first reason.
  if (std::ranges::any_of(notes_, [&](const StageNote& n) {
        return n.stage == stage && n.part == part && n.change == StageChange::Fallback;
      }))
    return;
  notes_.push_back(
      {.stage = stage, .change = StageChange::Fallback, .refusal = refusal, .part = part, .fresh = fresh});
}

const Refusal* InnerFallbacks::refused(ChainStage stage, const std::string& key, StagePart part) {
  if (memory_ == nullptr) return nullptr;
  const StageMemory::Inner* found = memory_->find_inner(key, file_);
  if (found == nullptr) return nullptr;
  log_channel("app")->info("fallback kept for the session ({}): {}", found->refusal.detail, key);
  note(stage, found->refusal, part, false);
  return &found->refusal;
}

void InnerFallbacks::failed(ChainStage stage, std::string key, const Refusal& refusal, StagePart part) {
  // "Cancel and watch", a dropped video or a lost device are not engine refusals: nothing is remembered.
  if (!engine_may_retry(refusal)) return;
  fresh_ = true;
  note(stage, refusal, part, true);
  if (memory_ != nullptr)
    memory_->remember_inner({.stage = stage, .key = std::move(key), .refusal = refusal, .file = file_});
}

// --- Retiring a stage during playback ---

bool display_retreats(const Refusal& refusal) {
  return refusal.key.empty() &&
         (refusal.code == RefusalCode::GpuMemoryExhausted || refusal.code == RefusalCode::VendorCallFailed ||
          refusal.code == RefusalCode::VulkanCallFailed);
}

std::optional<ChainStage> retreat_stage(StageMemory* memory, const Refusal& refusal,
                                        const PlaySettings& played, bool motion, bool upscale,
                                        int source_width, int source_height, std::string_view library,
                                        const std::filesystem::path& file, const StageRates& rates) {
  if (memory == nullptr || !engine_may_retry(refusal) || refusal.code == RefusalCode::SourceResized)
    return std::nullopt;
  const bool motion_on = motion && played.rife_factor >= 2;
  const bool upscale_on = upscale && played.upscale;
  // Only the stage the refusal names goes; the ring or the display, interpolation first.
  const std::string_view blamed = blamed_stage_key(refusal.key);
  const bool whole_chain = blamed == kRingRefusalKey || display_retreats(refusal);
  // TemporalFix refused: it alone goes, SPAN stays (plan_stages turns it off at the reopening). Last to go
  // for a refusal that names no stage: without SPAN, it runs at the source's size.
  if (played.temporal_fix != TemporalFix::Off &&
      (blamed == kTemporalRefusalKey || (whole_chain && !motion_on && !upscale_on))) {
    memory->remember({.stage = ChainStage::Upscale,
                      .signature = temporal_refusal_signature(library, played, source_width, source_height),
                      .refusal = refusal,
                      .file = file});
    log_channel("app")->warn(
        "temporal stabilization refused after preparation ({}): the chain "
        "reopens without it",
        refusal.detail);
    return ChainStage::Upscale;
  }
  std::optional<ChainStage> stage;
  if (blamed == kMotionRefusalKey && motion_on) {
    stage = ChainStage::Motion;
  } else if (blamed == kSpanRefusalKey && upscale_on) {
    stage = ChainStage::Upscale;
  } else if (whole_chain) {
    if (motion_on)
      stage = ChainStage::Motion;
    else if (upscale_on)
      stage = ChainStage::Upscale;
  }
  if (!stage) return std::nullopt;
  memory->remember({.stage = *stage,
                    .signature = stage_signature(*stage, played, source_width, source_height, library, rates),
                    .refusal = refusal,
                    .file = file});
  log_channel("app")->warn("{} refused after preparation ({}): the chain reopens without it",
                           *stage == ChainStage::Upscale ? "SPAN" : "interpolation", refusal.detail);
  return stage;
}

// --- Settings to try ---

namespace {

bool stage_on(ChainStage stage, const PlaySettings& s) {
  return stage == ChainStage::Upscale ? s.upscale : s.rife_factor >= 2;
}

// The stage retired for this playback. Without SPAN, the source keeps its size, unless a working height was
// chosen for that case (work_height_off).
void drop(ChainStage stage, PlaySettings& s) {
  if (stage == ChainStage::Upscale) {
    s.upscale = false;
  } else {
    s.rife_factor = 0;
    s.rife_auto = false;
  }
}

}  // namespace

std::optional<StagePlan> plan_stages(const PlaySettings& wanted, const StageMemory& memory, int source_width,
                                     int source_height, std::string_view library,
                                     const std::filesystem::path& file, bool allow_drop,
                                     const StageRates& rates) {
  StagePlan plan{.settings = wanted, .notes = {}};
  // TemporalFix refused in playback: it goes alone, before the SPAN signature that could count it.
  if (plan.settings.temporal_fix != TemporalFix::Off) {
    const auto* refused =
        memory.find(ChainStage::Upscale,
                    temporal_refusal_signature(library, plan.settings, source_width, source_height), file);
    if (refused != nullptr) {
      if (!allow_drop) return std::nullopt;
      plan.settings.temporal_fix = TemporalFix::Off;
      // Said on screen at the reopening that follows the refusal, in the panel afterwards: SPAN plays intact.
      plan.notes.push_back({.stage = ChainStage::Upscale,
                            .change = StageChange::Fallback,
                            .refusal = refused->refusal,
                            .part = StagePart::TemporalFix,
                            .fresh = refused->file == file && !refused->said});
    }
  }
  // SPAN first: retiring it changes the work size, hence interpolation's signature.
  for (const ChainStage stage : {ChainStage::Upscale, ChainStage::Motion}) {
    // TemporalFix can run after a permanent refusal of SPAN that changed the work size. Its own cancellation
    // applies after this fallback, before any new motion model. It retires TemporalFix alone: SPAN loads
    // before it (chain_setup.cpp), its engine already built.
    if (stage == ChainStage::Motion && plan.settings.temporal_fix != TemporalFix::Off) {
      const auto* refused = memory.find(ChainStage::Upscale, temporal_cancel_signature(library), file);
      if (refused != nullptr && refused->cancelled) {
        if (!allow_drop) return std::nullopt;
        plan.settings.temporal_fix = TemporalFix::Off;
        plan.notes.push_back({.stage = ChainStage::Upscale,
                              .change = StageChange::Cancelled,
                              .refusal = refused->refusal,
                              .part = StagePart::TemporalFix});
      }
    }
    // "Cancel and watch" holds for the whole preparation of this video: SPAN cancelled, the work size changes
    // and interpolation would ask for one more build, with a second preparation screen and a second button.
    // It goes with it.
    const auto cancelled = std::ranges::find(plan.notes, StageChange::Cancelled, &StageNote::change);
    if (cancelled != plan.notes.end() && stage_on(stage, plan.settings)) {
      if (!allow_drop) return std::nullopt;
      drop(stage, plan.settings);
      plan.notes.push_back({.stage = stage, .change = StageChange::Cancelled, .refusal = cancelled->refusal});
      continue;
    }
    // SPAN already tries its variants then the shipped FP16 (chain_setup.cpp): a remembered refusal retires
    // the stage.
    if (!stage_on(stage, plan.settings)) continue;
    const StageMemory::Entry* refused = memory.find(
        stage, stage_signature(stage, plan.settings, source_width, source_height, library, rates), file);
    if (refused == nullptr) continue;
    if (!allow_drop) return std::nullopt;
    if (stage == ChainStage::Upscale && refused->cancelled) plan.settings.temporal_fix = TemporalFix::Off;
    drop(stage, plan.settings);
    plan.notes.push_back({.stage = stage,
                          .change = refused->cancelled ? StageChange::Cancelled : StageChange::Dropped,
                          .refusal = refused->refusal});
  }
  return plan;
}

bool motion_refused(const PlaySettings& wanted, const StageMemory& memory, int source_width,
                    int source_height, std::string_view library, const std::filesystem::path& file,
                    const StageRates& rates) {
  const auto plan = plan_stages(wanted, memory, source_width, source_height, library, file, true, rates);
  return plan && plan->settings.rife_factor < 2;
}

// --- Notices ---

namespace {

i18n::Translated note_text(const StageNote& note) {
  if (note.part == StagePart::TemporalFix)
    return note.change == StageChange::Cancelled
               ? i18n::ui_tr("Engine build cancelled: playing without temporal stabilization")
               : i18n::ui_tr("Temporal stabilization unavailable: playing without it");
  if (note.part == StagePart::Gmfss) return i18n::ui_tr("GMFSS unavailable: RIFE plays instead");
  const bool span = note.stage == ChainStage::Upscale;
  switch (note.change) {
    case StageChange::Cancelled:
      return span ? i18n::ui_tr("Engine build cancelled: playing without upscaling")
                  : i18n::ui_tr("Engine build cancelled: playing without interpolation");
    case StageChange::Dropped:
      return span ? i18n::ui_tr("Upscaling unavailable: playing without it")
                  : i18n::ui_tr("Interpolation unavailable: playing without it");
    case StageChange::Fallback:
      return span ? i18n::ui_tr("Upscaling: a fallback engine runs")
                  : i18n::ui_tr("Interpolation: a fallback engine runs");
  }
  return {};
}

}  // namespace

i18n::Translated stage_notice(const std::vector<StageNote>& notes) {
  i18n::Translated text;
  for (const StageNote& note : notes) {
    // The engine's own fallback is announced at its first refusal (chain_setup.cpp); a part left aside is
    // said here at its refusal; both only in the panel afterwards.
    if (note.change == StageChange::Fallback && (note.part == StagePart::Engine || !note.fresh)) continue;
    text = text.empty() ? note_text(note) : text + i18n::Translated::data(" · ") + note_text(note);
  }
  if (!text.empty()) text = text + i18n::Translated::data(" ") + i18n::ui_tr("(Video > General: Retry)");
  return text;
}

std::string stage_panel_note(const std::vector<StageNote>& notes) {
  std::string text;
  for (const StageNote& note : notes) {
    if (!text.empty()) text += "\n";
    text += note_text(note).str();
    if (note.change != StageChange::Cancelled) text += std::format(" ({})", visible_error(note.refusal));
  }
  return text;
}

}  // namespace kirari::app::play
