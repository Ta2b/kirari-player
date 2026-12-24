// The decisions taken when an opening of the chain ends (player_run.cpp) and when playback moves to another
// engine (player.cpp), apart from the window and the threads they act on.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "app/play/i18n/i18n.h"
#include "app/play/player/player_run.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/session/input.h"
#include "app/play/session/session.h"
#include "core/engines.h"

namespace kirari::app::play {

// What follows the end of an opening of the chain, known before its teardown, which takes seconds.
enum class AfterChain : std::uint8_t {
  Reopens,  // this video again, or the next one: "Loading" replaces the frame that no longer responds
  Home,     // the video is over, the home screen comes back: "Loading" too
  Leaves,   // the player closes: the window hides, the files of other launches are no longer taken
  Fails,    // play() says the failure, or relaunches: the window stays as it is
};

// Whether the end of a video brings back to the home screen: a double-click does not make the player go away
// without being asked. Only a driven launch on a file (trials, snapshots, benchmark, separate settings
// folder) closes there.
constexpr bool ends_at_home(bool from_home, bool scripted) {
  return from_home || !scripted;
}

// quit: the user asked for it; back_home: ends_at_home.
constexpr AfterChain after_chain(bool reopens, bool quit, bool failed, bool back_home) {
  if (reopens) return AfterChain::Reopens;
  if (quit) return AfterChain::Leaves;
  if (failed) return AfterChain::Fails;
  // The end of a driven launch is as if q had been pressed.
  return back_home ? AfterChain::Home : AfterChain::Leaves;
}

// A reopening asked for (the next episode, a setting, another engine) in the round where the user quits: the
// player closes.
constexpr bool chain_reopens(bool asked, bool quit) {
  return asked && !quit;
}

// What a teardown that never ends relaunches the player on: the video asked for in place of this one, or the
// home screen, which would be lost with the process. Nothing when this video reopens: its file may be what
// holds the teardown; only a video received meanwhile then relaunches (ask_stuck_relaunch).
inline std::optional<RelaunchTarget> relaunch_from_stuck(const std::optional<Reopen>& reopen,
                                                         const RelaunchTracks& tracks) {
  if (!reopen || !reopen->next_file) return std::nullopt;
  // Settings: the reason that says nothing on screen, neither the card nor the display being known at fault.
  return RelaunchTarget{.file = *reopen->next_file,
                        .start_us = reopen->next_start_us,
                        .paused = reopen->next_paused,
                        .reason = RelaunchReason::Settings,
                        .tracks = session_tracks(tracks)};
}

// The end of an export, as the end of a chain. The window closed during it: the player closes, and opens
// nothing. Otherwise playback comes back, on the video that waited for the end of the export (held, null
// without one) or on the exported one.
struct ExportClosing {
  AfterChain after = AfterChain::Reopens;
  std::optional<Reopen> reopen;
};
inline ExportClosing export_closing(bool quit, const std::filesystem::path* held) {
  if (quit) return {.after = AfterChain::Leaves, .reopen = std::nullopt};
  ExportClosing closing{.after = AfterChain::Reopens, .reopen = Reopen{}};
  if (held != nullptr) closing.reopen->next_file = *held;
  return closing;
}

// Where the chain that reopens starts: at asked (a change of size), otherwise on the source on screen.
// Inverse telecine does not give it the same start again: aimed at there, the source before it could come
// back.
inline std::int64_t reopen_start_us(const Session& session, std::optional<std::int64_t> asked) {
  return asked ? *asked : session.shown_target_us();
}

// A video that is over, for play().
struct VideoOver {
  std::string failed;                         // it stopped on this error
  i18n::Translated cut_short;                 // its file ends before the duration it announces
  std::optional<std::filesystem::path> next;  // the one that follows; empty: the home screen
  bool back_home = false;
  bool quit = false;
};

// What plays after it: file, empty for the home screen, which shows problem. A cut file is said on whichever
// follows, notice being for the next video. False: the player closes.
inline bool follow_video(VideoOver over, std::filesystem::path& file, std::string& problem,
                         i18n::Translated& notice) {
  if (over.failed.empty() && !over.next && (over.quit || !over.back_home)) return false;
  file = over.failed.empty() && over.next ? std::move(*over.next) : std::filesystem::path();
  if (!over.failed.empty()) {
    problem = std::move(over.failed);
  } else if (!over.cut_short.empty()) {
    if (file.empty())
      problem = over.cut_short.str();
    else
      notice = std::move(over.cut_short);
  }
  return true;
}

// --start for the video that opens: it places the one named at launch, or the first one opened without a
// name, and only once; the ones that follow start at their resume point. named: the launch's file.
inline std::int64_t take_launch_start(std::int64_t& start_us, const std::filesystem::path& named,
                                      const std::filesystem::path& opening) {
  const std::int64_t given_us = std::exchange(start_us, 0);
  return named.empty() || named == opening ? given_us : 0;
}

// The engine chosen during playback plays now: a preset's chain, built for the other one (its tier, its
// models), is built again. The wizard does not come here, its video is opened from the start.
inline bool rebuilds_preset(const EngineChange& request, std::optional<core::EngineId> before,
                            std::optional<core::EngineId> now) {
  return std::holds_alternative<UseEngine>(request) && before != now;
}

}  // namespace kirari::app::play
