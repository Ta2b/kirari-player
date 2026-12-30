// SDL3 keys to the player's commands: the map of core/keys.h (space, arrows…), plus the keys of the vertical
// slice that core::Action does not carry yet: "f" (full screen), Escape (leave full screen), "q" (quit), "m"
// (mute), up and down (volume), "j" (next subtitles), "a" (next audio track), "p" (settings), Page Up and
// Page Down (next and previous chapter, as in mpv). The interface (ui.h) returns the same actions.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <variant>

#include <SDL3/SDL_events.h>

#include "app/play/export/export_job.h"
#include "app/play/settings/settings.h"
#include "core/engines.h"
#include "core/keys.h"
#include "core/messages.h"

namespace kirari::app::play {

struct ToggleFullscreen {};
struct LeaveFullscreen {};
struct ToggleMute {};
struct VolumeStep {
  float delta = 0.0F;
};
struct SelectAudio {
  int track = -1;  // stream index
};
struct SelectSubtitles {
  std::optional<int> track;  // nothing: subtitles off
};
// Subtitles added from the bar's menu (player/subtitle_add.h): the system's dialog, or an https address
// (subtitle_link).
struct AddSubtitles {
  std::optional<std::string> link;  // nothing: a file to choose
};
struct CycleAudio {};
// Next (+1) or previous (−1) chapter: Page Up and Page Down, as in mpv.
struct StepChapter {
  int direction = 1;
};
struct CycleSubtitles {};
// A file dropped on the window: a video (video_extensions(), the only table of extensions), subtitles
// (subs::external_script) or something else.
enum class DropKind : std::uint8_t { Video, Subtitles, Other };
struct Dropped {
  std::filesystem::path path;
  DropKind kind = DropKind::Other;
};
// Subtitle offset: "z" −100 ms, "x" +100 ms, like mpv; the sound with audio.
struct SubtitleDelayStep {
  int delta_ms = 0;
  bool audio = false;
};
// The settings menu; at a page: opened on it from a menu of the bar, without closing it.
enum class SettingsSpot : std::uint8_t { Anywhere, Subtitles, Video, Upscaling, Interpolation, Image, Audio };
struct ToggleSettings {
  SettingsSpot at = SettingsSpot::Anywhere;
};
// The console (ui/log_console.h): the key under Escape, whatever the layout writes on it ("`", "²", "^"), as
// in mpv, when no key of [keys] has taken it.
struct ToggleConsole {};
// Next (+1) or previous (−1) episode of the folder (episodes.h): "n" and Shift + "n".
struct StepEpisode {
  int direction = 1;
  bool restart_first = false;  // the "previous" button: first the start of the episode (after 3 s)
};
// The bar's time: total duration or remaining time, on click (kept in play.toml).
struct ToggleRemainingTime {};
// Skip the theme (opening or ending): "o".
struct SkipCredits {};
// Screenshot as PNG, like mpv: "s" with subtitles, Shift + "s" without.
struct TakeScreenshot {
  bool subtitles = true;
};
// Settings menu adjustments: live, or confirmed to reopen the chain.
struct ApplySettings {
  PlaySettings settings;
  bool reopen = false;
};
// "Apply (restarts the player)": a setting set at launch (settings.h: ChangeCost::Restart). The settings are
// written to play.toml, then the player restarts on the video, at the same place.
struct RestartPlayer {
  PlaySettings settings;
};
// Video > General, engine: the chain on another installed engine (engine_switch.h), or the engines screen
// reopened; the chain then reopens at the same place.
struct UseEngine {
  core::EngineId id = core::EngineId::Vulkan;
};
// General > "Run the setup assistant again".
struct OpenWizard {};
using EngineChange = std::variant<UseEngine, OpenWizard>;
// Export tab: playback closes, the export runs (export_run.h), then playback resumes.
struct StartExport {
  ExportJob job;
};
// "Run calibration" during playback: playback closes and frees video memory, calibration measures, then
// playback resumes with the chain found.
struct StartCalibration {};
// "Retry": the refused or cancelled stages are forgotten, the chain reopens at the same place as it is
// requested (stage_fallback.h).
struct RetryStages {};
using Input = std::variant<Command, ToggleFullscreen, LeaveFullscreen, ToggleMute, VolumeStep, SelectAudio,
                           SelectSubtitles, AddSubtitles, CycleAudio, CycleSubtitles, SubtitleDelayStep,
                           StepChapter, StepEpisode, SkipCredits, TakeScreenshot, ToggleRemainingTime,
                           ToggleSettings, ToggleConsole, ApplySettings, RestartPlayer, UseEngine, OpenWizard,
                           StartExport, StartCalibration, RetryStages>;

// The action of an SDL event, or nothing. Closing the window means cmd::Quit.
std::optional<Input> input_of(const SDL_Event& event, const core::KeyMap& keys);

// The neutral core key of an SDL key code, or nothing for a key without an equivalent.
std::optional<core::Key> key_of(SDL_Keycode key);

}  // namespace kirari::app::play
