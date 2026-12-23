// Windows HDR for the duration of playback (windows_hdr.h).
#include "app/play/screen/windows_hdr.h"

#include <chrono>
#include <fstream>
#include <span>
#include <system_error>
#include <utility>

#include "app/play/system/background_thread.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/utf8_path.h"

#if defined(_WIN32)
#include "app/play/screen/windows_display.h"
#endif

namespace kirari::app::play {

// --- The rule ---

bool hdr_state_unknown(long refused) {
  constexpr long kInvalidParameter = 87;  // ERROR_INVALID_PARAMETER
  constexpr long kNotSupported = 50;      // ERROR_NOT_SUPPORTED
  return refused == kInvalidParameter || refused == kNotSupported;
}

HdrMove hdr_move(bool wanted, const std::optional<std::string>& switched,
                 const std::optional<HdrScreen>& here) {
  // An unread screen (QueryDisplayConfig failing while a dock reconnects) is unknown, not another screen:
  // nothing would turn HDR back on afterwards.
  const bool elsewhere = switched && here && here->monitor != *switched;
  const bool turn_on = wanted && here && here->supported && !here->active && (!switched || elsewhere);
  if (switched && (!wanted || elsewhere)) return turn_on ? HdrMove::Swap : HdrMove::Restore;
  return turn_on ? HdrMove::TurnOn : HdrMove::None;
}

std::filesystem::path hdr_marker(const std::filesystem::path& settings_dir) {
  return settings_dir / "windows-hdr.txt";
}

// --- Windows ---

namespace {

#if defined(_WIN32)

// The Windows 11 24H2 HDR toggle (wingdi.h, SDK 10.0.26100), restated here: an older SDK does not have it,
// and the player tries it before the old toggle.
constexpr auto kSetHdrState = static_cast<DISPLAYCONFIG_DEVICE_INFO_TYPE>(16);
struct SetHdrState {
  DISPLAYCONFIG_DEVICE_INFO_HEADER header;
  UINT32 value;  // bit 0: enableHdr
};

std::string monitor_of(const DISPLAYCONFIG_PATH_INFO& path) {
  DISPLAYCONFIG_TARGET_DEVICE_NAME target{};
  target.header = {DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME, sizeof(target), path.targetInfo.adapterId,
                   path.targetInfo.id};
  if (DisplayConfigGetDeviceInfo(&target.header) != ERROR_SUCCESS) return {};
  return core::to_utf8(std::filesystem::path(std::wstring(target.monitorDevicePath)));
}

// The target's HDR, by the rule the screen facts share (hdr_of).
HdrScreen screen_of(const DISPLAYCONFIG_PATH_INFO& path) {
  HdrScreen out{.monitor = monitor_of(path)};
  if (const auto color = advanced_color(path)) {
    const HdrState hdr = hdr_of(*color);
    out.supported = hdr.supported;
    out.active = hdr.active;
  }
  return out;
}

std::optional<HdrScreen> window_screen(SDL_Window* window) {
  const auto monitor = window_monitor(window);
  const auto active = active_paths();
  if (!monitor || !active) return std::nullopt;
  for (const DISPLAYCONFIG_PATH_INFO& path : active->paths) {
    if (path_on(path, monitor->info.szDevice)) return screen_of(path);
  }
  return std::nullopt;
}

// 24H2's HDR toggle first; the advanced colour toggle only when Windows does not know the first (older
// system): under 24H2 it turns on automatic colour management, not HDR, and a passing refusal of the first
// must not leave it on. `only`: the API that turned the screen on, to give it back with the same one.
std::optional<HdrApi> set_hdr(const std::string& monitor, bool on,
                              std::optional<HdrApi> only = std::nullopt) {
  const auto active = active_paths();
  if (!active) return std::nullopt;
  for (const DISPLAYCONFIG_PATH_INFO& path : active->paths) {
    if (monitor_of(path) != monitor) continue;
    LONG refused = ERROR_NOT_SUPPORTED;
    if (only != HdrApi::AdvancedColor) {
      SetHdrState state{};
      state.header = {kSetHdrState, sizeof(state), path.targetInfo.adapterId, path.targetInfo.id};
      state.value = on ? 1U : 0U;
      refused = DisplayConfigSetDeviceInfo(&state.header);
      if (refused == ERROR_SUCCESS) return HdrApi::HdrState;
    }
    if (only == HdrApi::HdrState || !hdr_state_unknown(refused)) return std::nullopt;
    DISPLAYCONFIG_SET_ADVANCED_COLOR_STATE color{};
    color.header = {DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE, sizeof(color),
                    path.targetInfo.adapterId, path.targetInfo.id};
    color.enableAdvancedColor = on ? 1U : 0U;
    if (DisplayConfigSetDeviceInfo(&color.header) != ERROR_SUCCESS) return std::nullopt;
    return HdrApi::AdvancedColor;
  }
  return std::nullopt;
}

#endif

// The screens the player turned on and has not set back, one per line.
std::vector<std::string> marked_screens(const std::filesystem::path& marker) {
  std::ifstream in(marker, std::ios::binary);
  std::vector<std::string> screens;
  for (std::string line; std::getline(in, line);) {
    if (!line.empty()) screens.push_back(line);
  }
  return screens;
}

// Adds or removes this screen's line; a file without a line goes. It keeps its date for the other screens,
// which are waiting since then (marker_expired).
void mark_screen(const std::filesystem::path& marker, const std::string& monitor, bool on) {
  std::error_code ignored;
  std::vector<std::string> screens = marked_screens(marker);
  std::erase(screens, monitor);
  const bool others = !screens.empty();
  if (on) screens.push_back(monitor);
  if (screens.empty()) {
    std::filesystem::remove(marker, ignored);
    return;
  }
  const auto date = std::filesystem::last_write_time(marker, ignored);
  std::string text;
  for (const std::string& screen : screens) text += screen + "\n";
  if (auto written = core::write_atomic(marker, std::as_bytes(std::span(text))); !written) {
    log_channel("app")->warn("Windows HDR: {} not written ({})", core::to_utf8(marker.filename()),
                             written.error().detail);
  } else if (others) {
    std::filesystem::last_write_time(marker, date, ignored);
  }
}

// A screen that was not set back (unplugged, TV off) is tried again at each launch, for kMarkerKept at most:
// a screen gone for good does not keep a file forever.
constexpr auto kMarkerKept = std::chrono::days(30);
bool marker_expired(const std::filesystem::path& marker) {
  std::error_code error;
  const auto written = std::filesystem::last_write_time(marker, error);
  return !error && std::filesystem::file_time_type::clock::now() - written > kMarkerKept;
}

}  // namespace

// --- The toggle ---

HdrSystem windows_hdr_system() {
#if defined(_WIN32)
  return {.screen = [](SDL_Window* window) { return window_screen(window); },
          .set = [](const std::string& monitor, bool on,
                    std::optional<HdrApi> only) { return set_hdr(monitor, on, only); }};
#else
  return {};  // nothing to switch: no thread for a stub
#endif
}

WindowsHdr::~WindowsHdr() {
  thread_ = {};  // stopped and joined: the toggle in progress finishes, the pending one is dropped
  restore();
}

void WindowsHdr::follow(SDL_Window* window, bool wanted, const std::filesystem::path& settings_dir) {
  if (!system_.screen || !system_.set) return;
  if (!wanted && !thread_.joinable()) return;  // never started: nothing turned on to give back
  {
    const std::scoped_lock lock(mutex_);
    pending_ = Request{.window = window, .wanted = wanted, .settings_dir = settings_dir};
  }
  if (!thread_.joinable())
    thread_ = background_thread("hdr windows", [this](const std::stop_token& stop) { run(stop); });
  wake_.notify_one();
}

void WindowsHdr::settle() {
  std::unique_lock lock(mutex_);
  idle_.wait(lock, [&] { return !pending_ && !busy_; });
}

void WindowsHdr::run(const std::stop_token& stop) {
  while (true) {
    std::unique_lock lock(mutex_);
    wake_.wait(lock, stop, [&] { return pending_.has_value(); });
    if (stop.stop_requested()) return;
    const std::optional<Request> request = std::exchange(pending_, std::nullopt);
    busy_ = true;
    lock.unlock();
    if (request) apply(*request);
    lock.lock();
    busy_ = false;
    lock.unlock();
    idle_.notify_all();
  }
}

void WindowsHdr::apply(const Request& request) {
  marker_ = hdr_marker(request.settings_dir);
  const std::optional<HdrScreen> here =
      request.window != nullptr ? system_.screen(request.window) : std::nullopt;
  const HdrMove move = hdr_move(request.wanted, switched_, here);
  if (move == HdrMove::Restore || move == HdrMove::Swap) restore();
  if ((move != HdrMove::TurnOn && move != HdrMove::Swap) || !here) return;
  // The file first: a crash during the toggle leaves enough to restore the screen at the next launch.
  mark_screen(marker_, here->monitor, true);
  const std::optional<HdrApi> api = system_.set(here->monitor, true, std::nullopt);
  if (!api) {
    log_channel("app")->warn("Windows HDR: screen {} refuses the switch", here->monitor);
    mark_screen(marker_, here->monitor, false);
    return;
  }
  log_channel("app")->info("Windows HDR on for the playback ({})", here->monitor);
  switched_ = here->monitor;
  switched_api_ = api;
}

void WindowsHdr::restore() {
  if (!switched_) return;
  // Not set back: its line stays, the next launch tries again (restore_left_hdr).
  if (system_.set(*switched_, false, switched_api_)) {
    log_channel("app")->info("Windows HDR set back as it was ({})", *switched_);
    mark_screen(marker_, *switched_, false);
  } else {
    log_channel("app")->warn(
        "Windows HDR: screen {} could not be set back to SDR, tried again at the next launch", *switched_);
  }
  switched_.reset();
  switched_api_.reset();
}

void restore_left_hdr(const std::filesystem::path& settings_dir, const HdrSystem& system) {
  const std::filesystem::path marker = hdr_marker(settings_dir);
  const std::vector<std::string> screens = marked_screens(marker);
  // Without a system to switch, or once the screens have waited too long, the file only goes.
  const bool last_try = !system.set || marker_expired(marker);
  for (const std::string& monitor : screens) {
    if (system.set && system.set(monitor, false, std::nullopt)) {
      log_channel("app")->info("Windows HDR left on by the previous session: set back ({})", monitor);
      mark_screen(marker, monitor, false);
    } else if (!last_try) {
      log_channel("app")->warn(
          "Windows HDR left on by the previous session: screen {} not set back, tried again "
          "at the next launch",
          monitor);
    }
  }
  std::error_code ignored;
  if (last_try || screens.empty()) std::filesystem::remove(marker, ignored);
}

}  // namespace kirari::app::play
