// The system's HDR for the duration of playback: an option, off by default, turns on HDR on the window's
// screen only when a video starts, then restores it as it was: back to the home screen or when the player
// closes, when the window moves to another screen, when the option or the HDR output are turned off, and at
// the next launch after a crash (a file in the settings folder keeps the screen turned on as long as it is
// not restored). It stays on from one episode to the next: play() owns it, above the Player of each video,
// otherwise each episode change turned the screen off then on again (two resyncs, a black screen, the next
// episode opened in SDR). Requested on r/OLED_Gaming: a desktop left in HDR wears the panel.
//
// The rule, the thread and the file are here; the switch itself belongs to each system: Windows
// (windows_hdr.h), KDE Plasma (kwin_hdr.h), GNOME (mutter_hdr.h). Elsewhere, nothing toggles.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>

#include <SDL3/SDL_video.h>

namespace kirari::app::play {

// The window's screen according to the system: its name (Windows: the monitor path, stable from one boot to
// the next; Linux: the desktop and the connector, "kwin:DP-2"), whether it can do HDR and whether it has it.
struct HdrScreen {
  std::string monitor;
  bool supported = false;
  bool active = false;
  std::string before;  // what only this system knows how to give back with HDR (kwin_hdr.h, mutter_hdr.h)
};

// What to do, the rule alone (tested without a system). switched: the screen the player turned on.
enum class HdrMove : std::uint8_t {
  None,
  TurnOn,   // turn on the window's screen
  Restore,  // turn off the one the player had turned on
  Swap,     // both: the window has changed screen
};
HdrMove hdr_move(bool wanted, const std::optional<std::string>& switched,
                 const std::optional<HdrScreen>& here);

// The Windows API that switched the screen: 24H2's HDR state (SET_HDR_STATE), or the older advanced colour
// toggle. The Linux desktops have a single one each, Desktop.
enum class HdrApi : std::uint8_t { HdrState, AdvancedColor, Desktop };

// The file that keeps the turned-on screen as long as it is not restored.
std::filesystem::path hdr_marker(const std::filesystem::path& settings_dir);

// What the toggle reads and switches: the system's display configuration by default, a double in the tests.
struct HdrSystem {
  // The window's screen, off the main thread; connector: what the function below said.
  std::function<std::optional<HdrScreen>(SDL_Window*, const std::string& connector)> screen;
  // Switches this screen, found by its name; `only`: the API that turned it on. Returns the API that did.
  std::function<std::optional<HdrApi>(const HdrScreen& screen, bool on, std::optional<HdrApi> only)> set;
  // The connector of the window's screen ("DP-2"), which only SDL's video calls give: on the main thread.
  // Empty where screen() finds it from the window alone (Windows).
  std::function<std::string(SDL_Window*)> connector;
};
// The running desktop's; empty (no function) where Kirari has no switch.
HdrSystem desktop_hdr_system();
// The option can do something here: the desktop has a switch, and under Linux the player runs on Wayland,
// which alone names the window's screen (wayland_output.h) and shows HDR.
bool hdr_switch_here();

class PlaybackHdr {
 public:
  explicit PlaybackHdr(HdrSystem system = desktop_hdr_system()) : system_(std::move(system)) {}
  PlaybackHdr(const PlaybackHdr&) = delete;
  PlaybackHdr& operator=(const PlaybackHdr&) = delete;
  // Joins the thread, then restores the screen the player turned on: the player closes.
  ~PlaybackHdr();

  // wanted: the option is ticked and the HDR output is not disabled; false on the home screen. Requests the
  // step hdr_move says, done on a separate thread (the switch holds for more than a second); a pending
  // request is replaced. Only call on a change (of wanted or of screen), on the main thread.
  void follow(SDL_Window* window, bool wanted, const std::filesystem::path& settings_dir);
  // Waits until the requests made so far are done.
  void settle();

 private:
  struct Request {
    SDL_Window* window = nullptr;
    std::string connector;
    bool wanted = false;
    std::filesystem::path settings_dir;
  };
  void run(const std::stop_token& stop);
  void apply(const Request& request);
  void restore();  // on the thread, or in the destructor once the thread is joined

  HdrSystem system_;
  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::condition_variable_any idle_;
  std::optional<Request> pending_;
  bool busy_ = false;                   // a request is being applied
  std::optional<HdrScreen> switched_;   // of the thread
  std::optional<HdrApi> switched_api_;  // of the thread: given back with the API that turned it on
  std::filesystem::path marker_;        // of the thread
  std::jthread thread_;                 // started at the first request
};

// At launch: the screens the previous player turned on without restoring them (crash, screen unplugged) are
// restored, each on its own; the file goes with the last one, or after a month.
void restore_left_hdr(const std::filesystem::path& settings_dir,
                      const HdrSystem& system = desktop_hdr_system());

}  // namespace kirari::app::play
