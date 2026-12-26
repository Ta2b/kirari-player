// The window's screen followed during playback: its refresh rate, its peak and its HDR, its armed VRR, and
// moving from one screen to another, for run_chain. The costly samples are taken on DisplayProbe's thread;
// here, on the main thread, what follows from them.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

#include <SDL3/SDL_video.h>

#include "app/play/live/chain.h"
#include "app/play/player/player_engines.h"
#include "app/play/screen/display_contract.h"
#include "app/play/screen/display_probe.h"
#include "app/play/screen/vrr_watch.h"
#include "app/play/session/session.h"
#include "chain/plan/auto_config.h"

namespace spdlog {
class logger;
}

namespace kirari::app::play {

// The window's screen read again before a chain opens, when the window is no longer on the screen display was
// read on (read_on): a move to another screen reopens the chain, which must not keep the first screen's OLED,
// black, primaries and VRR. read gives the new screen's facts. True if it was read again. Pure but for read.
bool reread_display(std::optional<DisplayFacts>& display, std::uint32_t& read_on, std::uint32_t window_on,
                    const std::function<std::optional<DisplayFacts>()>& read);
// The same for the player's window (SDL, EDID, NVAPI), said in the log.
void follow_window_display(Player& p);

// What the periodic sample reads besides the refresh rate. due: kPeakPollUs has passed, or the system
// announced a change. known: the screen's EDID was read; until then it is asked again, for its OLED care and
// its VRR. No peak for --sdr: the graded SDR picture does not depend on the screen's. Pure.
struct PeriodicReads {
  bool peak = false;
  bool display = false;
};
constexpr PeriodicReads periodic_reads(bool due, bool sdr, bool known) {
  return {.peak = due && !sdr, .display = due && !known};
}

// What Auto mode reads from the screen (run_chain: apply_auto).
struct DisplayState {
  // The screen's refresh rate, kept when the system no longer gives it: a screen turned back on spends a
  // moment without a current mode (0 Hz), and Auto's ceiling would otherwise fall back to the source's pace.
  double known_hz = 0.0;
  std::int64_t known_period_us = 0;
  bool vrr_armed = false;
};

class DisplayFollow {
 public:
  struct Hooks {
    std::function<void()> apply_auto;   // Auto's ceiling and mode follow the screen
    std::function<void()> apply_floor;  // the VRR floor follows its arming
  };
  DisplayFollow(Player& p, Chain& chain, Session& session, DisplayState& state, Hooks hooks,
                std::shared_ptr<spdlog::logger> log, void (*wake)(void*), void* context);

  // Every kDisplayPollUs (or when VRR changes): the screen contract, a sample requested from the thread, and
  // the screen change.
  void poll();
  // At each round: the finished sample, if there is one (refresh rate, peak and HDR, armed VRR).
  void take();

 private:
  void follow_peak(std::optional<double> peak_now);
  void follow_vrr(std::optional<bool> reading);
  void follow_window(const DisplaySdl& sdl, bool display_changed);
  void follow_display_facts(const std::optional<DisplayFacts>& display, std::uint64_t serial);
  // What the settings menu says of the screen, and builds "Auto" for.
  void show_in_menu();
  // The system's HDR for the duration of playback (playback_hdr.h): reviewed on the first round, when the
  // option or the HDR output change, and when the window changes screen.
  void follow_playback_hdr(bool display_changed);
  // The preset gives another chain on the window's screen: its height, its refresh rate or its calibration.
  // After show_in_menu, which reads that calibration.
  bool chain_moves() const;

  Player& p_;
  Chain& chain_;
  Session& session_;
  DisplayState& state_;
  Hooks hooks_;
  std::shared_ptr<spdlog::logger> log_;
  SDL_DisplayID known_display_ = 0;
  double session_hz_seen_ = 0.0;
  ContractWatch contract_watch_;
  VrrWatch vrr_watch_;
  bool vrr_fullscreen_ = true;  // read again at the first sample: VRR, compositor
  std::int64_t hdr_polled_at_ = 0;
  // The last peak read and the setting's HDR mode when it was: a mode changed in the menu switches the output
  // on the next round, without waiting for the next sample (up to 10 s).
  std::optional<double> last_peak_;
  bool peak_known_ = false;
  HdrMode mode_seen_ = HdrMode::Auto;
  std::optional<bool> playback_hdr_asked_;  // what follow_playback_hdr asked for last time
  bool display_moved_ = false;      // the window has changed screen: the requested screen sample follows it
  std::uint64_t moved_serial_ = 0;  // the probe's ask made for that move
  DisplayProbe probe_;              // last: its thread stops before the rest
};

}  // namespace kirari::app::play
