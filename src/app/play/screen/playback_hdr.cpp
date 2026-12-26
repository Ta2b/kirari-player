// The system's HDR for the duration of playback (playback_hdr.h).
#include "app/play/screen/playback_hdr.h"

#include <chrono>
#include <fstream>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "app/play/system/background_thread.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/utf8_path.h"

#if defined(_WIN32)
#include "app/play/screen/windows_hdr.h"
#elif defined(__linux__)
#include "app/play/screen/kwin_hdr.h"
#include "app/play/screen/mutter_hdr.h"
#include "app/play/screen/system_peak.h"
#endif

namespace kirari::app::play {

// --- The rule ---

HdrMove hdr_move(bool wanted, const std::optional<std::string>& switched,
                 const std::optional<HdrScreen>& here) {
  // An unread screen (the system not answering while a dock reconnects) is unknown, not another screen:
  // nothing would turn HDR back on afterwards.
  const bool elsewhere = switched && here && here->monitor != *switched;
  const bool turn_on = wanted && here && here->supported && !here->active && (!switched || elsewhere);
  if (switched && (!wanted || elsewhere)) return turn_on ? HdrMove::Swap : HdrMove::Restore;
  return turn_on ? HdrMove::TurnOn : HdrMove::None;
}

std::filesystem::path hdr_marker(const std::filesystem::path& settings_dir) {
#if defined(_WIN32)
  return settings_dir / "windows-hdr.txt";
#else
  return settings_dir / "system-hdr.txt";
#endif
}

// --- The marker file ---

namespace {

// The screens the player turned on and has not set back, one per line: the monitor, then what it had before
// after a tab when there is something to say.
std::vector<HdrScreen> marked_screens(const std::filesystem::path& marker) {
  std::ifstream in(marker, std::ios::binary);
  std::vector<HdrScreen> screens;
  for (std::string line; std::getline(in, line);) {
    if (line.empty()) continue;
    const std::size_t tab = line.find('\t');
    HdrScreen screen{.monitor = line.substr(0, tab)};
    if (tab != std::string::npos) screen.before = line.substr(tab + 1);
    screens.push_back(std::move(screen));
  }
  return screens;
}

// Adds or removes this screen's line; a file without a line goes. It keeps its date for the other screens,
// which are waiting since then (marker_expired).
void mark_screen(const std::filesystem::path& marker, const HdrScreen& screen, bool on) {
  std::error_code ignored;
  std::vector<HdrScreen> screens = marked_screens(marker);
  std::erase_if(screens, [&](const HdrScreen& marked) { return marked.monitor == screen.monitor; });
  const bool others = !screens.empty();
  if (on) screens.push_back(screen);
  if (screens.empty()) {
    std::filesystem::remove(marker, ignored);
    return;
  }
  const auto date = std::filesystem::last_write_time(marker, ignored);
  std::string text;
  for (const HdrScreen& marked : screens) {
    text += marked.monitor;
    if (!marked.before.empty()) text += "\t" + marked.before;
    text += "\n";
  }
  if (auto written = core::write_atomic(marker, std::as_bytes(std::span(text))); !written) {
    log_channel("app")->warn("system HDR: {} not written ({})", core::to_utf8(marker.filename()),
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

HdrSystem desktop_hdr_system() {
#if defined(_WIN32)
  return windows_hdr_system();
#elif defined(__linux__)
  if (kde_session()) return kwin_hdr_system();
  if (gnome_session()) return mutter_hdr_system();
  return {};
#else
  return {};  // nothing to switch: no thread for a stub
#endif
}

bool hdr_switch_here() {
  if (!desktop_hdr_system().set) return false;
#if defined(__linux__)
  const char* driver = SDL_GetCurrentVideoDriver();
  return driver != nullptr && std::string_view(driver) == "wayland";
#else
  return true;
#endif
}

PlaybackHdr::~PlaybackHdr() {
  thread_ = {};  // stopped and joined: the toggle in progress finishes, the pending one is dropped
  restore();
}

void PlaybackHdr::follow(SDL_Window* window, bool wanted, const std::filesystem::path& settings_dir) {
  if (!system_.screen || !system_.set) return;
  if (!wanted && !thread_.joinable()) return;  // never started: nothing turned on to give back
  std::string connector = wanted && system_.connector ? system_.connector(window) : std::string();
  {
    const std::scoped_lock lock(mutex_);
    pending_ = Request{
        .window = window, .connector = std::move(connector), .wanted = wanted, .settings_dir = settings_dir};
  }
  if (!thread_.joinable())
    thread_ = background_thread("system hdr", [this](const std::stop_token& stop) { run(stop); });
  wake_.notify_one();
}

void PlaybackHdr::settle() {
  std::unique_lock lock(mutex_);
  idle_.wait(lock, [&] { return !pending_ && !busy_; });
}

void PlaybackHdr::run(const std::stop_token& stop) {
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

void PlaybackHdr::apply(const Request& request) {
  marker_ = hdr_marker(request.settings_dir);
  const std::optional<HdrScreen> here =
      request.window != nullptr ? system_.screen(request.window, request.connector) : std::nullopt;
  const HdrMove move =
      hdr_move(request.wanted, switched_ ? std::optional(switched_->monitor) : std::nullopt, here);
  if (move == HdrMove::Restore || move == HdrMove::Swap) restore();
  if ((move != HdrMove::TurnOn && move != HdrMove::Swap) || !here) return;
  // The file first: a crash during the toggle leaves enough to restore the screen at the next launch.
  mark_screen(marker_, *here, true);
  const std::optional<HdrApi> api = system_.set(*here, true, std::nullopt);
  if (!api) {
    log_channel("app")->warn("system HDR: screen {} refuses the switch", here->monitor);
    mark_screen(marker_, *here, false);
    return;
  }
  log_channel("app")->info("system HDR on for the playback ({})", here->monitor);
  switched_ = here;
  switched_api_ = api;
}

void PlaybackHdr::restore() {
  if (!switched_) return;
  // Not set back: its line stays, the next launch tries again (restore_left_hdr).
  if (system_.set(*switched_, false, switched_api_)) {
    log_channel("app")->info("system HDR set back as it was ({})", switched_->monitor);
    mark_screen(marker_, *switched_, false);
  } else {
    log_channel("app")->warn(
        "system HDR: screen {} could not be set back to SDR, tried again at the next launch",
        switched_->monitor);
  }
  switched_.reset();
  switched_api_.reset();
}

void restore_left_hdr(const std::filesystem::path& settings_dir, const HdrSystem& system) {
  const std::filesystem::path marker = hdr_marker(settings_dir);
  const std::vector<HdrScreen> screens = marked_screens(marker);
  const bool last_try = marker_expired(marker);
  for (const HdrScreen& screen : screens) {
    if (system.set && system.set(screen, false, std::nullopt)) {
      log_channel("app")->info("system HDR left on by the previous session: set back ({})", screen.monitor);
      mark_screen(marker, screen, false);
    } else if (!last_try) {
      log_channel("app")->warn(
          "system HDR left on by the previous session: screen {} not set back, tried again "
          "at the next launch",
          screen.monitor);
    }
  }
  std::error_code ignored;
  if (last_try || screens.empty()) std::filesystem::remove(marker, ignored);
}

}  // namespace kirari::app::play
