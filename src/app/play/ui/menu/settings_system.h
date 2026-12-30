// General > Application of the settings menu: the interface language and size, updates, the player registered
// with the system to appear in "Open with" and become the video player (default_player.h), "Report a
// problem".
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/system/default_player.h"
#include "app/play/system/update_install.h"
#include "app/play/system/updater.h"

namespace kirari::app::play {

struct FontPicker;  // font_field.h

// What the tab's last action gave, shown under its buttons until the next one.
struct SystemNote {
  std::string text;
  bool refused = false;
  // The action in progress on another thread: xdg-mime and the like can last seconds, and the presentation
  // thread does not wait for them.
  std::shared_ptr<std::future<std::expected<std::string, Refusal>>> pending;
  std::string report;  // what the last "Copy the report" gave, shown under its button
};

// General > Application: the mode, the frequency, "Check now", "Install now". The panel that closes stops the
// check or the download in progress: the future awaited by the destructor hands back control instead of
// holding the closing for up to an hour; a download cut this way goes on later.
struct UpdateNote {
  std::string text;
  bool refused = false;
  std::shared_ptr<std::stop_source> stop = std::make_shared<std::stop_source>();
  // A video is open now: read by a download started earlier, from the home screen or not.
  std::shared_ptr<std::atomic<bool>> playing = std::make_shared<std::atomic<bool>>(false);
  std::shared_ptr<std::future<std::expected<std::string, Refusal>>> pending;  // destroyed before stop
  std::optional<UpdateState> state;  // update.toml read by the page, read again at most every two seconds
  std::chrono::steady_clock::time_point read_at;
  std::optional<InstallPlace> install;   // found when the page first opens
  std::optional<UpdateChannel> channel;  // the one the page last showed: a change is taken in at once
  bool restart_asked = false;            // "Restart to install": the panel restarts the player
  UpdateNote() = default;
  ~UpdateNote() { stop->request_stop(); }
  UpdateNote(const UpdateNote&) = delete;
  UpdateNote& operator=(const UpdateNote&) = delete;
  UpdateNote(UpdateNote&&) = delete;
  UpdateNote& operator=(UpdateNote&&) = delete;
};
// The end of the action or of the check in progress: its message, for the page. SettingsPanel::draw takes it
// whatever the page shown.
void take_finished(SystemNote& last);
void take_finished(UpdateNote& note);
// The Interface box: language, size, font, accent, animations, taken live.
void language_section(PlaySettings& d, FontPicker& fonts);
// The interface language: System (the computer's), English, Français. code: the setting ("system", "en",
// "fr"); empty shows as System. True when another one is chosen.
bool interface_language_choice(const char* label, std::string& code, const std::string& reference);
// The theme and the accent colour, taken live (the menu and the assistant).
void theme_combo(UiTheme& theme);
void accent_choice(AccentColor& color);
// playing: a video is open behind the menu; a download then goes slowly, and the unpacking waits for the
// closing.
void updates_page(PlaySettings& d, const PlayerPlace& place, bool playing, UpdateNote& note);

// The default player and "Open with" (General > Application). When the player already is the video player, a
// word that says so. Nothing offers it at startup.
void default_player_page(const PlayerPlace& place, SystemNote& last, bool already_default);

// "Report a problem" (General > Application): the version, the card and the end of kirari.log, already
// cleaned at writing (core/log_redact.h), copied to the clipboard; then the new issue page opens on the
// .github/ISSUE_TEMPLATE/bug.yml template. Beside it, the folder of that log.
void report_problem_section(const PlayerPlace& place, const std::string& gpu_name, std::string& last,
                            std::vector<Input>& actions);

}  // namespace kirari::app::play
