// Following the screen during playback (interface in display_follow.h): what follows from each probe sample,
// on the main thread.
#include "app/play/screen/display_follow.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <utility>

#include <spdlog/spdlog.h>

#include "app/play/i18n/i18n.h"
#include "app/play/screen/host_facts.h"
#include "app/play/ui/menu/host_choices.h"
#include "chain/plan/auto_config.h"
#include "core/clock.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

// The system's peak and HDR are read again on an event (ContractWatch::take_peak_change); this polling is
// only the safety net, for a system that says nothing. Under Windows, SDL does not always see HDR with
// Vulkan: the Win+Alt+B toggle is only seen there by polling, and 10 s would leave an HDR10 output on an SDR
// desktop for as long. The sampling runs on the probe's thread: 2 s cost the presenting thread nothing.
#if defined(_WIN32)
constexpr std::int64_t kHdrPollUs = 2'000'000;
#else
constexpr std::int64_t kHdrPollUs = 10'000'000;
#endif
// A screen sample longer than this is reported to the log (it does not hold up presentation, but it says what
// QueryDisplayConfig, DXGI or NVAPI cost on the machine).
constexpr std::int64_t kSlowReadingUs = 5'000;

bool fullscreen_of(SDL_Window* window) {
  return (SDL_GetWindowFlags(window) & SDL_WINDOW_FULLSCREEN) != 0;
}

}  // namespace

bool reread_display(std::optional<DisplayFacts>& display, std::uint32_t& read_on, std::uint32_t window_on,
                    const std::function<std::optional<DisplayFacts>()>& read) {
  if (window_on == 0 || window_on == read_on) return false;
  display = read();
  read_on = window_on;
  return true;
}

void follow_window_display(Player& p) {
  SDL_Window* window = p.screen.window();
  if (!reread_display(p.display, p.display_of, SDL_GetDisplayForWindow(window),
                      [window] { return window_display(window); }))
    return;
  const auto log = log_channel("app");
  if (p.display) {
    log->info("screen {} (window moved): {}", p.display->connector, describe_for_log(*p.display));
  } else {
    log->info("screen (window moved): EDID unreadable, OLED unknown");
  }
}

DisplayFollow::DisplayFollow(Player& p, Chain& chain, Session& session, DisplayState& state,
                             double source_fps, Hooks hooks, std::shared_ptr<spdlog::logger> log,
                             void (*wake)(void*), void* context)
    : p_(p),
      chain_(chain),
      session_(session),
      state_(state),
      hooks_(std::move(hooks)),
      log_(std::move(log)),
      known_display_(SDL_GetDisplayForWindow(p.screen.window())),
      session_hz_seen_(state.known_hz),
      opened_{.opened_height = display_height(p.screen.window()),
              .opened_hz = state.known_hz,
              .source_fps = source_fps,
              .opened_width = display_width(p.screen.window())},
      contract_watch_(p.screen.window(), p.display, log_),  // read again on HDR_STATE_CHANGED and KWin
      vrr_watch_(state.vrr_armed, p.display && p.display->vrr_armed.has_value()),
      hdr_polled_at_(host_now_us() - kHdrPollUs),  // the first round reads the peak again, for the contract
      mode_seen_(chain.running.hdr_mode),
      probe_(p.screen.window(), system_display_readers(), wake, context) {}

void DisplayFollow::poll() {
  PlaceboScreen& out = p_.screen;
  if (const auto contract = contract_watch_.tick()) out.set_contract(*contract);
  // HDR and peak follow the system and the screen (Windows, KDE): read again on an event, otherwise by
  // polling (kHdrPollUs).
  const bool changed = contract_watch_.take_peak_change();
  const bool peak = !p_.options.sdr && (changed || host_now_us() - hdr_polled_at_ >= kHdrPollUs);
  if (peak) hdr_polled_at_ = host_now_us();
  // Read again even without a connector (window_vrr_armed can read it another way).
  const bool vrr = p_.display.has_value();
  const DisplaySdl sdl = display_sdl(out.window());
  probe_.ask(sdl, peak, vrr, vrr ? p_.display->connector : std::string());
  // The screen changes (off, another output, new mode): its refresh rate (the last sample), its VRR and its
  // state are read again.
  const SDL_DisplayID display_id = SDL_GetDisplayForWindow(out.window());
  const bool display_changed = display_id != known_display_ || (display_id != 0 && state_.known_hz > 0.0 &&
                                                                state_.known_hz != session_hz_seen_);
  known_display_ = display_id;
  session_hz_seen_ = state_.known_hz;
  follow_windows_hdr(display_changed);
  session_.set_display(state_.known_period_us, state_.known_hz);
  hooks_.apply_auto();
  follow_window(sdl, display_changed);
}

void DisplayFollow::take() {
  if (chain_.running.hdr_mode != mode_seen_) {
    mode_seen_ = chain_.running.hdr_mode;
    if (peak_known_ && !p_.options.sdr) follow_peak(last_peak_);
  }
  const std::optional<DisplayReading> reading = probe_.take();
  if (!reading) return;
  if (reading->took_us > kSlowReadingUs)
    log_->debug("screen readout: {:.1f} ms, off the presentation thread",
                static_cast<double>(reading->took_us) / 1000.0);
  if (reading->hz > 1.0) {
    state_.known_hz = reading->hz;
    state_.known_period_us = std::llround(1e6 / reading->hz);
  }
  // The screen first: its contract and its OLED care before the peak that follows them.
  if (reading->display_read) follow_display_facts(reading->display, reading->display_serial);
  if (reading->peak_read) {
    contract_watch_.set_system_peak(reading->peak);
    const std::optional<double> nits = reading->peak ? std::optional(reading->peak->nits) : std::nullopt;
    // --sdr: the peak is only read again on a screen change, for the grade, without turning HDR back on.
    if (p_.options.sdr) {
      follow_display(chain_, nits);
    } else {
      follow_peak(nits);
    }
  }
  if (reading->vrr_read) follow_vrr(reading->vrr_armed);
}

void DisplayFollow::follow_peak(std::optional<double> peak_now) {
  last_peak_ = peak_now;
  peak_known_ = true;
  if (hdr_wanted(chain_.running.hdr_mode, false, peak_now) != chain_.running.hdr_native) {
    PlaySettings switched = chain_.running;
    switched.hdr_native = !switched.hdr_native;
    chain_.auto_peak = auto_peak_nits(peak_now);
    log_->info("HDR {} (setting {}): output {}", switched.hdr_native ? "on" : "off",
               name(chain_.running.hdr_mode), switched.hdr_native ? "HDR10" : "graded SDR");
    apply(Input{ApplySettings{.settings = switched}}, chain_, host_now_us());
  } else {
    follow_display(chain_, peak_now);
  }
  // The menu's Output section follows the system's HDR and the screen's peak; unticking "peak: auto" does not
  // freeze the opening's peak.
  p_.ui.set_display_output(p_.screen.hdr_output(), chain_.auto_peak);
}

void DisplayFollow::follow_windows_hdr(bool display_changed) {
  // Turned on, HDR is seen by the next sample (at most kHdrPollUs): follow_peak then moves the chain to
  // HDR10, as for a toggle made by hand.
  const bool wanted = chain_.running.system_hdr && chain_.running.hdr_mode != HdrMode::Off &&
                      !p_.options.sdr && !p_.options.bench_out;
  if (!display_changed && windows_hdr_asked_ == wanted) return;
  windows_hdr_asked_ = wanted;
  p_.windows_hdr.follow(p_.screen.window(), wanted, p_.settings_path.parent_path());
}

void DisplayFollow::follow_vrr(std::optional<bool> reading) {
  // KDE arms and disarms VRR according to the active window: read again at each sample, even without a
  // connector.
  if (!p_.display) return;
  const std::optional<bool> now = vrr_watch_.observe(p_.screen.vrr_armed(), reading);
  if (!now) return;
  if (*now) p_.display->vrr = true;  // armed: capable, even without a range in the EDID
  const bool armed = !p_.options.no_vrr && p_.display->vrr.value_or(false) && *now;
  // The floor read in the EDID: below it, main presents the held frame again (core/vrr_floor.h).
  const int floor_hz = p_.display->vrr_floor_hz();
  log_->info("VRR: {}{}", *now ? "armed" : "not armed",
             *now && floor_hz > 0 ? std::format(" · floor {} Hz (EDID)", floor_hz) : std::string());
  p_.ui.set_display_vrr(p_.display->vrr.value_or(false), now, fullscreen_of(p_.screen.window()));
  if (armed != state_.vrr_armed) {
    state_.vrr_armed = armed;
    hooks_.apply_floor();
    hooks_.apply_auto();
  }
}

DisplayMove DisplayFollow::moved_to(int height, int width) const {
  DisplayMove move = opened_.now(height, state_.known_hz, width);
  move.level = static_cast<Tier>(std::clamp(p_.ui.machine_tier(), 0, kTierCount - 1));
  move.source_height = p_.video.height;
  move.source_width = p_.video.width;
  return move;
}

void DisplayFollow::show_in_menu() {
  SDL_Window* window = p_.screen.window();
  p_.ui.set_screen({.hz = state_.known_hz,
                    .height = display_height(window),
                    .width = display_width(window),
                    .facts = p_.display});
}

void DisplayFollow::follow_window(const DisplaySdl& sdl, bool display_changed) {
  // KDE only arms VRR in full screen: it is read again when the window changes state.
  const PlaceboScreen& out = p_.screen;
  const bool fullscreen = fullscreen_of(out.window());
  if (fullscreen == vrr_fullscreen_ && !display_changed) return;
  if (display_changed) log_->info("screen: change detected ({} Hz), reading VRR again", state_.known_hz);
  if (display_changed && !p_.options.bench_out && !p_.options.file.empty() &&
      display_moves_chain(chain_.running.preset,
                          moved_to(display_height(out.window()), display_width(out.window())))) {
    chain_.reopen = chain_.running;  // the chain, not the player; tracks and subtitles kept
    chain_.rederive = true;          // rebuilt for the new screen, not copied
  }
  if (display_changed && !chain_.reopen && chain_.opened.rife_loaded) {
    // The Fast ring is sized on the opening's screen; a faster screen asks for a deeper one, the chain
    // reopens as is for it.
    OpenedChain now = chain_.opened;
    now.display_hz = state_.known_hz;
    if (chain_shape(chain_.running, now).ring > chain_.opened.shape.ring) {
      log_->info("faster screen: the Fast mode ring is rebuilt to fit it");
      chain_.reopen = chain_.running;
    }
  }
  // Its size and refresh rate now; what its EDID says comes with the sample asked below.
  if (display_changed) show_in_menu();
  vrr_fullscreen_ = fullscreen;
  session_.set_composited(!fullscreen);
  // The EDID, the registry and NVAPI are read on the probe's thread: under Windows, at each full-screen
  // toggle, they would otherwise hold up the presenting thread. On a screen change, its peak with it, in SDR
  // too.
  display_moved_ = display_moved_ || display_changed;
  const bool vrr = p_.display.has_value();
  const std::uint64_t serial =
      probe_.ask(sdl, display_changed, vrr, vrr ? p_.display->connector : std::string(), true);
  if (display_changed) moved_serial_ = serial;
}

void DisplayFollow::follow_display_facts(const std::optional<DisplayFacts>& display, std::uint64_t serial) {
  // Only a read asked after the move describes the new screen: one already running keeps the flag.
  const bool moved = display_moved_ && serial >= moved_serial_;
  if (moved) display_moved_ = false;
  if (!display) {
    // The new screen does not read (dock, virtual screen): unknown rather than the previous screen's black,
    // OLED and primaries.
    if (moved) {
      contract_watch_.set_display(p_.display = std::nullopt);
      p_.display_of = known_display_;
      // Nothing to read VRR from any more (follow_vrr needs the screen): the previous screen's arming goes.
      if (state_.vrr_armed) {
        state_.vrr_armed = false;
        hooks_.apply_floor();
        hooks_.apply_auto();
      }
      p_.ui.set_display_vrr(false, std::nullopt, fullscreen_of(p_.screen.window()));
      show_in_menu();
    }
    return;
  }
  // The new screen: its contract; its peak, its OLED care and its true black follow with the peak read in the
  // same sample. An EDID that did not read at the opening (dock, screen waking slowly) is taken as soon as it
  // reads, without waiting for the window to move.
  const bool replaced = moved || !p_.display;
  if (replaced) {
    contract_watch_.set_display(p_.display = display);
    p_.display_of = known_display_;
    hooks_.apply_floor();  // the new screen's VRR floor, even when the arming does not change
  }
  if (p_.display && display->vrr.value_or(false)) p_.display->vrr = true;  // capable
  log_->info("VRR: {}", display->vrr.value_or(false) ? "capable" : "not capable");
  // Arming goes through VrrWatch: an isolated NVAPI or DRM read does not switch the floor and Auto, timed
  // presentation stays the priority.
  p_.ui.set_display_vrr(display->vrr.value_or(false), vrr_watch_.known_armed(),
                        fullscreen_of(p_.screen.window()));
  if (replaced) show_in_menu();
  follow_vrr(display->vrr_armed);
}

}  // namespace kirari::app::play
