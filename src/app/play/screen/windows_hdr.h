// Windows HDR for the duration of playback: an option, off by default, turns on "Use HDR" on the window's
// screen only when a video starts, then restores it as it was: back to the home screen or when the player
// closes, when the window moves to another screen, when the option or the HDR output are turned off, and at
// the next launch after a crash (the windows-hdr.txt file in the settings folder keeps the screen turned on
// as long as it is not restored). It stays on from one episode to the next: play() owns it, above the Player
// of each video, otherwise each episode change turned the screen off then on again (two resyncs, a black
// screen, the next episode opened in SDR). Requested on r/OLED_Gaming: a desktop left in HDR wears the
// panel. Outside Windows, nothing toggles.
//
// API: DisplayConfigSetDeviceInfo with DISPLAYCONFIG_DEVICE_INFO_SET_HDR_STATE (16) since Windows 11 24H2,
// which separates HDR from advanced colour (ACM); otherwise
// DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE (10), like Kodi (xbmc PR 26096).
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

// The window's screen according to Windows: its monitor path (stable from one boot to the next), whether it
// can do HDR and whether it has it.
struct HdrScreen {
  std::string monitor;
  bool supported = false;
  bool active = false;
};

// What to do, the rule alone (tested outside Windows). switched: the screen the player turned on.
enum class HdrMove : std::uint8_t {
  None,
  TurnOn,   // turn on the window's screen
  Restore,  // turn off the one the player had turned on
  Swap,     // both: the window has changed screen
};
HdrMove hdr_move(bool wanted, const std::optional<std::string>& switched,
                 const std::optional<HdrScreen>& here);

// The API that switched the screen: 24H2's HDR state (SET_HDR_STATE), or the older advanced colour toggle.
enum class HdrApi : std::uint8_t { HdrState, AdvancedColor };
// SET_HDR_STATE's refusal means "this Windows does not know it" (ERROR_INVALID_PARAMETER,
// ERROR_NOT_SUPPORTED): only then is the advanced colour toggle tried. Pure.
bool hdr_state_unknown(long refused);

// The file that keeps the turned-on screen as long as it is not restored.
std::filesystem::path hdr_marker(const std::filesystem::path& settings_dir);

// What the toggle reads and switches: Windows's display configuration by default, a double in the tests.
struct HdrSystem {
  std::function<std::optional<HdrScreen>(SDL_Window*)> screen;  // the window's screen
  // Switches the screen with this monitor path; `only`: the API that turned it on. Returns the API that did.
  std::function<std::optional<HdrApi>(const std::string& monitor, bool on, std::optional<HdrApi> only)> set;
};
HdrSystem windows_hdr_system();

class WindowsHdr {
 public:
  explicit WindowsHdr(HdrSystem system = windows_hdr_system()) : system_(std::move(system)) {}
  WindowsHdr(const WindowsHdr&) = delete;
  WindowsHdr& operator=(const WindowsHdr&) = delete;
  // Joins the thread, then restores the screen the player turned on: the player closes.
  ~WindowsHdr();

  // wanted: the option is ticked and the HDR output is not disabled; false on the home screen. Requests the
  // step hdr_move says, done on a separate thread (DisplayConfigSetDeviceInfo holds for more than a second);
  // a pending request is replaced. Only call on a change (of wanted or of screen).
  void follow(SDL_Window* window, bool wanted, const std::filesystem::path& settings_dir);
  // Waits until the requests made so far are done.
  void settle();

 private:
  struct Request {
    SDL_Window* window = nullptr;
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
  bool busy_ = false;                    // a request is being applied
  std::optional<std::string> switched_;  // of the thread
  std::optional<HdrApi> switched_api_;   // of the thread: given back with the API that turned it on
  std::filesystem::path marker_;         // of the thread
  std::jthread thread_;                  // started at the first request
};

// At launch: the screens the previous player turned on without restoring them (crash, screen unplugged) are
// restored, each on its own; the file goes with the last one.
void restore_left_hdr(const std::filesystem::path& settings_dir,
                      const HdrSystem& system = windows_hdr_system());

}  // namespace kirari::app::play
