// The refusals of the per-frame stages and the stage they name: the fallback during playback
// (app/play/live/stage_fallback.h, retreat_stage) only removes the named stage.
#pragma once

#include <algorithm>
#include <expected>
#include <string>
#include <string_view>
#include <utility>

#include "core/types.h"

namespace kirari::app::play {

// The key of a refusal that stops playback without losing its code: a gpu stage that refuses a frame keeps
// DeviceLost, GpuMemoryExhausted… instead of rewriting them into ThreadFailed, and the message says them.
inline constexpr std::string_view kFatalStageKey = "stage.fatal";
// The key of a refusal returned by a chain network (enqueue of SPAN, RIFE or DistilDRBA), or the ring refused
// at opening (video memory): the fallback during playback (stage_fallback.h, retreat_stage) only removes the
// named stage, and a refusal that names none (ingestion, measurement) stays fatal without removing anything.
inline constexpr std::string_view kSpanRefusalKey = "stage.span";
inline constexpr std::string_view kMotionRefusalKey = "stage.motion";
inline constexpr std::string_view kRingRefusalKey = "stage.ring";
// TemporalFix, a sub-stage of SPAN: its refusal removes it alone, SPAN stays.
inline constexpr std::string_view kTemporalRefusalKey = "stage.temporal";
// The fatal key of a refusal of the gpu stage, which keeps the named stage (the ring's too): "stage.fatal" or
// "stage.fatal|stage.span".
inline std::string fatal_stage_key(std::string_view blamed) {
  std::string key(kFatalStageKey);
  if (blamed == kSpanRefusalKey || blamed == kMotionRefusalKey || blamed == kTemporalRefusalKey ||
      blamed == kRingRefusalKey)
    (key += '|') += blamed;
  return key;
}
inline bool is_fatal_stage_key(std::string_view key) {
  return key == kFatalStageKey || (key.starts_with(kFatalStageKey) && key.size() > kFatalStageKey.size() &&
                                   key[kFatalStageKey.size()] == '|');
}
// The stage a key names (kSpanRefusalKey, kMotionRefusalKey, kTemporalRefusalKey or kRingRefusalKey), fatal
// or not; empty: none.
inline std::string_view blamed_stage_key(std::string_view key) {
  if (is_fatal_stage_key(key)) key.remove_prefix(std::min(key.size(), kFatalStageKey.size() + 1));
  if (key == kSpanRefusalKey || key == kMotionRefusalKey || key == kTemporalRefusalKey ||
      key == kRingRefusalKey)
    return key;
  return {};
}
// The refusal of a network, with the stage that returned it (a key already set stays).
inline std::expected<void, Refusal> blame_stage(std::expected<void, Refusal> ok, std::string_view key) {
  if (!ok && ok.error().key.empty()) ok.error().key = key;
  return ok;
}
// An interpolation step: its networks and its own kernels (warp, RIFE input and crop, GMFSS splats, a held
// side of DistilDRBA), whose refusal only removes interpolation; the measurements they read stay with them.
inline std::expected<void, Refusal> blame_motion(std::expected<void, Refusal> ok) {
  return blame_stage(std::move(ok), kMotionRefusalKey);
}

}  // namespace kirari::app::play
