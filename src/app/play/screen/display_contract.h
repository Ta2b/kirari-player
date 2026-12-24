// The screen contract read and read again (render::DisplayContract): KWin's reference white and peak, SDL's
// HDR headroom, the EDID (primaries, black, OLED, full field) and Windows's peak. Read again when SDL signals
// an HDR state change (SDL_EVENT_WINDOW_HDR_STATE_CHANGED) or when KDE rewrites kwinoutputconfig.json: KDE's
// brightness slider lowers the reference white. The contract is logged; the grade takes KDE's reference white
// from it, and an HDR10 output without a grade announces its peak (placebo_grade.cpp).
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <spdlog/logger.h>

#include "app/play/screen/display_edid.h"
#include "app/play/screen/system_peak.h"
#include "render/display_model.h"

struct SDL_Window;

namespace kirari::app::play {

// sdr_white_nits: the SDR white the system reports, when it does (under Windows, the "SDR content brightness"
// slider). SDL's headroom is relative to it: the peak is headroom × this white; headroom × 203 would be wrong
// as soon as the slider leaves its default value. 0: unknown. system_peak: under Windows, the peak the grade
// aims at (content_peak, DXGI's MaxLuminance set by the "HDR Calibration" app, otherwise its estimate), with
// its source; it goes before headroom × white, so that a single source states the screen's peak. Elsewhere,
// only what replaces PQ's ceiling (pq_ceiling_peak). The limiter's curve goes from the peak to the full field
// the screen reports, in order: DXGI (MaxFullFrameLuminance, with the calibrated peak), DisplayID, the EDID's
// MaxFALL; otherwise the QD-OLED table.
render::DisplayContract contract_of(const DisplayFacts& facts, const std::optional<KwinOutput>& kwin,
                                    double headroom, double sdr_white_nits = 0.0,
                                    const std::optional<ContentPeak>& system_peak = {});
// The SDR white Windows adds to the contract, from SDL's property; 0 when SDL says nothing, and elsewhere:
// Wayland's reference white is not needed there, the peak is wanted in content units (white of 203). Pure.
constexpr double sdr_white_nits_of(float sdl_white_level, bool windows) {
  return windows && sdl_white_level > 0.0F ? static_cast<double>(sdl_white_level) * kNitsPerSdlWhite : 0.0;
}

// "reference 265 nits (k 1.305), peak 1000 nits (766 for content), MaxFALL 261 (200 for content), black
// 0.0006, OLED, primaries R 0.684/0.305 G 0.250/0.715 B 0.147/0.062"
std::string describe(const render::DisplayContract& contract);

// Reading again: tick() at each round of the display loop (or every 500 ms), which returns the contract when
// it has changed (and logs it).
class ContractWatch {
 public:
  ContractWatch(SDL_Window* window, std::optional<DisplayFacts> facts, std::shared_ptr<spdlog::logger> log);
  ~ContractWatch();
  ContractWatch(const ContractWatch&) = delete;
  ContractWatch& operator=(const ContractWatch&) = delete;

  // What SDL's event filter sets (display_contract.cpp).
  struct Flags {
    std::atomic<bool>* hdr;
    std::atomic<bool>* peak;
  };
  std::optional<render::DisplayContract> tick();
  // The window has moved to another screen: its connector and its EDID replace those of the opening, and the
  // contract is read again at the next tick. Without this, KWin would be read for the old connector, with the
  // old screen's primaries, black, OLED and fallback peak.
  void set_display(std::optional<DisplayFacts> facts) {
    facts_ = std::move(facts);
    hdr_changed_.store(true, std::memory_order_relaxed);
    peak_changed_.store(true, std::memory_order_relaxed);
  }
  // True once after an event that can change the system's HDR or peak: HDR turned on or off, window moved to
  // another screen, KDE settings rewritten. Reading the peak (screen enumerations that are costly under
  // Windows) then happens at once, instead of polling every 2 s.
  bool take_peak_change() { return peak_changed_.exchange(false, std::memory_order_relaxed); }
  const std::optional<render::DisplayContract>& current() const { return contract_; }
  // Under Windows, the peak read again by the screen probe (display_probe.h): the contract does not itself do
  // the DXGI enumeration and the registry read on the presenting thread. Read again if it changes.
  void set_system_peak(std::optional<ContentPeak> peak);

 private:
  render::DisplayContract read() const;

  SDL_Window* window_;
  std::optional<DisplayFacts> facts_;
  std::shared_ptr<spdlog::logger> log_;
  std::optional<render::DisplayContract> contract_;
  std::optional<std::int64_t> kwin_stamp_;
  std::optional<ContentPeak> system_peak_;  // set_system_peak
  std::atomic<bool> hdr_changed_{true};     // set by the SDL event filter; true: first read
  std::atomic<bool> peak_changed_{false};   // the same events, for take_peak_change
  Flags flags_{&hdr_changed_, &peak_changed_};
};

}  // namespace kirari::app::play
