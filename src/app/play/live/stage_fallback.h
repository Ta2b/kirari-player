// The chain's stages that a refusal does not stop: a SPAN or an interpolation that does not build, does not
// load or whose build is cancelled ("Cancel and watch") lets the video play without it, with a notice and
// "Retry".
//
// The session memory (StageMemory) remembers each refusal by the stage's signature (model, level, size,
// engine): the next video, or a reopening, does not restart a 20-minute build already refused. A refusal
// retires its stage (SPAN's precision variants fall back inside its loading, chain_setup.cpp); a cancellation
// retires the cancelled stage, for the current video, and the interpolation that would build after it; never
// a stage loaded before it (SPAN under a cancelled TemporalFix).
#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "core/types.h"

namespace kirari::app::play {

enum class ChainStage : std::uint8_t { Upscale, Motion };

// A refusal from the chain's preparation, with the stage that returned it; nothing: the whole chain (backend
// refused), which stops playback.
struct StageFailure {
  Refusal refusal;
  std::optional<ChainStage> stage;
  bool temporal_fix = false;  // cancellation of the sub-stage, even if SPAN has already been retired
};

// "Cancel and watch": never an engine refusal, no fallback must take it for a failure.
bool watch_now(const Refusal& refusal);
// A local refusal can try another network; an interruption or a lost device, never.
bool engine_may_retry(const Refusal& refusal);
// For the video only, without colliding with the permanent refusal of a SPAN at the same size.
std::string temporal_cancel_signature(std::string_view library);
// A TemporalFix refusal during playback (kTemporalRefusalKey): it retires TemporalFix alone, SPAN stays. Its
// size and its strength change what is built and its memory: another one is tried.
std::string temporal_refusal_signature(std::string_view library, const PlaySettings& settings,
                                       int source_width, int source_height);

// The screen and the source frame rate of an opening: in Auto, they fix the warp order (order_factor,
// chain_shape.h). 0: unknown.
struct StageRates {
  double display_hz = 0.0;
  double source_fps = 0.0;
};

// What distinguishes one engine from another for this stage: a refusal remembered under this signature holds
// for the same video reopened as for the next one of the same size. source: width and height of the video;
// library: the engine's module (CUDA, Vulkan); rates: those of the opening, for the warp order the chain
// takes.
std::string stage_signature(ChainStage stage, const PlaySettings& settings, int source_width,
                            int source_height, std::string_view library, const StageRates& rates = {});

// What the preparation retired or brought back to play: shown once on screen and in the panel. Fallback: an
// internal fallback within the stage (fused RIFE → whole, SPAN variant → the next, motion RIFE → image,
// DistilDRBA → RIFE, fused DistilDRBA → whole); the stage still plays.
enum class StageChange : std::uint8_t { Cancelled, Dropped, Fallback };
// What a fallback leaves aside within its stage: the stage's own engine, TemporalFix (SPAN plays without
// it) or GMFSS (RIFE plays in its place). Their notes have their own text, said on screen at the refusal.
enum class StagePart : std::uint8_t { Engine, TemporalFix, Gmfss };
// The part a refusal of the fused TemporalFix leaves aside: nothing but an engine as long as the graph with
// the encoder's cache plays in its place (Vulkan), TemporalFix itself without one (native CUDA).
constexpr StagePart fused_temporal_part(bool graph_follows) {
  return graph_follows ? StagePart::Engine : StagePart::TemporalFix;
}
struct StageNote {
  ChainStage stage = ChainStage::Upscale;
  StageChange change = StageChange::Dropped;
  Refusal refusal;
  StagePart part = StagePart::Engine;
  bool fresh = false;  // a fallback refused at this opening, not remembered from before
};

class StageMemory {
 public:
  // A full video memory passes (a game open for a while), and a full disk too: they only hold for their
  // video, the next one tries again, whose engine loads in a few seconds.
  static bool passing(const Refusal& refusal) {
    return refusal.code == RefusalCode::GpuMemoryExhausted || refusal.code == RefusalCode::InsufficientSpace;
  }
  struct Entry {
    ChainStage stage = ChainStage::Upscale;
    std::string signature;
    Refusal refusal;
    bool cancelled = false;      // "Cancel and watch": for this video only
    std::filesystem::path file;  // the video of the cancellation or of the passing refusal
    bool said = false;           // note_said
    // Only holds for its video, like a passing refusal.
    bool for_file_only() const { return cancelled || passing(refusal); }
  };

  // The refusal remembered for this stage and this signature; a cancellation only holds for its video.
  const Entry* find(ChainStage stage, std::string_view signature, const std::filesystem::path& file) const;
  void remember(Entry entry);
  // The screen has said the refusals kept so far (stage_notice): the panel alone repeats them.
  void note_said() {
    for (Entry& e : entries_) e.said = true;
  }
  // An internal fallback remembered under its key (inner_key); the next reopening does not redo the refused
  // build, it takes the fallback at once.
  struct Inner {
    ChainStage stage = ChainStage::Upscale;
    std::string key;
    Refusal refusal;
    std::filesystem::path file;  // the video of the passing refusal
  };
  const Inner* find_inner(std::string_view key, const std::filesystem::path& file) const;
  void remember_inner(Inner inner);
  // "Retry": everything is forgotten, the chain reopens as it is requested.
  void forget() {
    entries_.clear();
    inner_.clear();
  }
  bool empty() const { return entries_.empty() && inner_.empty(); }

 private:
  std::vector<Entry> entries_;
  std::vector<Inner> inner_;
};

// The key of an internal fallback: what was refused ("rife-fused", "span-variant FP32 native"…), the engine's
// module, the model and the shape. Two reopenings with the same key would build the same engine.
std::string inner_key(std::string_view what, std::string_view library, const std::filesystem::path& model,
                      int width, int height);

// The internal fallbacks of a preparation, remembered in the session memory when there is one (the player):
// refused says whether the key is already refused (the build is skipped), failed remembers a new refusal, for
// file only if it is a passing one.
// notes receives one note per fallback, for the panel and "Retry"; fresh becomes true on a new refusal (the
// on-screen notice is not repeated at the following reopenings).
class InnerFallbacks {
 public:
  InnerFallbacks(StageMemory* memory, std::filesystem::path file, std::vector<StageNote>& notes, bool& fresh)
      : memory_(memory), file_(std::move(file)), notes_(notes), fresh_(fresh) {}
  const Refusal* refused(ChainStage stage, const std::string& key, StagePart part = StagePart::Engine);
  void failed(ChainStage stage, std::string key, const Refusal& refusal, StagePart part = StagePart::Engine);

 private:
  void note(ChainStage stage, const Refusal& refusal, StagePart part, bool fresh);
  StageMemory* memory_;
  std::filesystem::path file_;
  std::vector<StageNote>& notes_;
  bool& fresh_;
};

// The settings to try: wanted without the stages the memory refuses. allow_drop false (export, benchmark): a
// refused stage stays a refusal (nothing). notes receives what changed.
struct StagePlan {
  PlaySettings settings;
  std::vector<StageNote> notes;
};
std::optional<StagePlan> plan_stages(const PlaySettings& wanted, const StageMemory& memory, int source_width,
                                     int source_height, std::string_view library,
                                     const std::filesystem::path& file, bool allow_drop,
                                     const StageRates& rates = {});

// Would a chain reopened with these settings, which interpolate, play without interpolation because of a kept
// refusal (plan_stages)?
bool motion_refused(const PlaySettings& wanted, const StageMemory& memory, int source_width,
                    int source_height, std::string_view library, const std::filesystem::path& file,
                    const StageRates& rates = {});

// A display refusal that can come from the video memory taken by the stages (allocation or call refused by
// libplacebo, Vulkan or the driver), without a stage key: it retires a stage like the refused ring
// (interpolation first) when the device stays healthy.
bool display_retreats(const Refusal& refusal);
// A refusal that comes after the preparation retires a stage like a preparation refusal, if it names one
// (links.h): the ring refused when the pipeline opens (kRingRefusalKey: interpolation first, the deepest ring
// and the heaviest engine, then SPAN, then TemporalFix), or a network's refusal during playback
// (kSpanRefusalKey, kMotionRefusalKey: this stage alone; kTemporalRefusalKey: TemporalFix alone, SPAN stays).
// A refusal that names no stage (ingestion of a refused format, measurement) retires nothing: it stops the
// video, and the following ones play their chain. played: the settings the chain was playing; motion and
// upscale: the loaded stages. Returns the stage remembered in memory, nothing when there is nothing to retire
// or the refusal is not a stage's (lost device, source that changes size, cancellation).
std::optional<ChainStage> retreat_stage(StageMemory* memory, const Refusal& refusal,
                                        const PlaySettings& played, bool motion, bool upscale,
                                        int source_width, int source_height, std::string_view library,
                                        const std::filesystem::path& file, const StageRates& rates = {});

// The on-screen notice for these changes, empty if there are none: "Upscaling unavailable: playing without it
// (Video > General: Retry)". A fallback of the stage's own engine is said at its refusal by the fused notice
// (chain_notices.h); TemporalFix or GMFSS left aside are said here, at their refusal only.
i18n::Translated stage_notice(const std::vector<StageNote>& notes);
// The panel's line, with the log's reason.
std::string stage_panel_note(const std::vector<StageNote>& notes);

}  // namespace kirari::app::play
