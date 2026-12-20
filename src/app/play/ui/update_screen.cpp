// The updates at launch (interface in update_screen.h).
#include "app/play/ui/update_screen.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_misc.h>
#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/player/links.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/session/input.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/system/update_choice.h"
#include "app/play/system/update_install.h"
#include "app/play/system/updater.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/visible_error.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/wall_clock.h"

namespace kirari::app::play {

namespace {

// --- The window ---

// What a frame shows: a heading, lines, a bar if any, and buttons, the first one the main one.
struct Dialog {
  std::string heading;
  std::vector<std::string> lines;
  bool bar = false;
  std::optional<float> fraction;  // with bar; nothing: a bar that moves, without a percentage
  std::vector<std::string> buttons;
  std::string link;                // under the lines, a text link ("What's new"); empty: none
  std::optional<int> primary = 0;  // the button in the accent colour; nothing: none (Cancel, Skip)
  std::optional<int> enter = 0;    // the button Enter presses; nothing: none (a screen with only Cancel)
  std::optional<int> escape;       // the button Escape presses; nothing: the last one
};

// What a frame gives back besides a button's index.
constexpr int kNothing = -1;
constexpr int kClosed = -2;  // the window closed
constexpr int kBroken = -3;  // the screen no longer shows anything (GPU lost): the launch goes on without it
constexpr int kLink = -4;    // the text link

// The first button in the accent colour, as the assistant's main button.
bool main_button(const std::string& label, float tall) {
  ImGui::PushStyleColor(ImGuiCol_Button, theme::accent());
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                        inked(theme::mix(theme::accent(), ImVec4(1, 1, 1, 1), 0.25F)));
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::accent_active());
  ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{0.05F, 0.07F, 0.12F, 1.0F});
  const bool pressed = ImGui::Button(label.c_str(), {0.0F, tall});
  ImGui::PopStyleColor(4);
  return pressed;
}

// Draws d in the middle of the window, nothing without a heading. The index of the button pressed, by a click
// or by Enter and Escape (Dialog::enter, Dialog::escape).
int draw_dialog(const Dialog& d, float scale) {
  if (d.heading.empty()) return kNothing;  // nothing to show yet
  const ImGuiIO& io = ImGui::GetIO();
  const float pad = 24.0F * scale;
  const float width = std::min(560.0F * scale, io.DisplaySize.x - (2.0F * pad));
  ImGui::SetNextWindowPos({io.DisplaySize.x * 0.5F, io.DisplaySize.y * 0.5F}, ImGuiCond_Always, {0.5F, 0.5F});
  ImGui::SetNextWindowSizeConstraints({width, 0.0F},
                                      {width, std::max(width, io.DisplaySize.y - (2.0F * pad))});
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                                      ImGuiWindowFlags_AlwaysAutoResize;
  int pressed = kNothing;
  const std::string title = std::format("{}###kirari-update", i18n::tr("Kirari update"));
  if (ImGui::Begin(title.c_str(), nullptr, kFlags)) {
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.5F);
    ImGui::TextUnformatted(d.heading.c_str());
    ImGui::PopFont();
    ImGui::Separator();
    for (const std::string& line : d.lines) panel::wrapped(line);
    if (!d.link.empty() && ImGui::TextLink(d.link.c_str())) pressed = kLink;
    if (d.bar) {
      ImGui::PushStyleColor(ImGuiCol_PlotHistogram, theme::accent());
      // A negative fraction is ImGui's bar without a percentage.
      ImGui::ProgressBar(d.fraction.value_or(static_cast<float>(-ImGui::GetTime())), {-1.0F, 8.0F * scale},
                         "");
      ImGui::PopStyleColor();
    }
    ImGui::Spacing();
    const float tall = ImGui::GetFrameHeight() * 1.4F;
    // The buttons on one line, the next one below when it no longer fits (longer French labels).
    const float right = ImGui::GetWindowContentRegionMax().x;
    const ImGuiStyle& style = ImGui::GetStyle();
    for (std::size_t i = 0; i < d.buttons.size(); ++i) {
      const float wide = ImGui::CalcTextSize(d.buttons[i].c_str()).x + (style.FramePadding.x * 2.0F);
      if (i > 0) {
        ImGui::SameLine();
        if (ImGui::GetCursorPosX() + wide > right) ImGui::NewLine();
      }
      const bool clicked = d.primary == static_cast<int>(i)
                               ? main_button(d.buttons[i], tall)
                               : ImGui::Button(d.buttons[i].c_str(), {0.0F, tall});
      if (clicked) pressed = static_cast<int>(i);
    }
  }
  ImGui::End();
  if (pressed != kNothing || d.buttons.empty()) return pressed;
  if (d.enter &&
      (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)))
    return *d.enter;
  if (ImGui::IsKeyPressed(ImGuiKey_Escape, false))
    return d.escape.value_or(static_cast<int>(d.buttons.size()) - 1);
  return kNothing;
}

// The frames of the screen and its events. A video dropped on the window, or sent by a second launch, waits
// for the end (DeferredDrops).
class OfferWindow {
 public:
  OfferWindow(const UpdateScreen& s, std::atomic<bool>& shown) : s_(s), shown_(shown) {
    s_.ui.set_keyboard_nav(true);
  }
  ~OfferWindow() { s_.ui.set_keyboard_nav(false); }
  OfferWindow(const OfferWindow&) = delete;
  OfferWindow& operator=(const OfferWindow&) = delete;
  OfferWindow(OfferWindow&&) = delete;
  OfferWindow& operator=(OfferWindow&&) = delete;

  // One frame of d: the index of the button pressed, kNothing, kClosed or kBroken.
  int frame(const Dialog& d) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (drops_.keep(event)) continue;
      if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) return kClosed;
      std::ignore = s_.ui.handle(event, host_now_us(), ignored_);
    }
    ignored_.clear();
    int pressed = kNothing;
    if (!d.heading.empty()) shown_.store(true);
    const auto shown = s_.screen.show(ShowRequest{
        .ui = s_.ui.dialog(host_now_us(), [&](float scale) { pressed = draw_dialog(d, scale); })});
    if (!shown) {
      log_channel("app")->warn("update screen: {}", shown.error().detail);  // i18n-ok: log
      return kBroken;
    }
    std::ignore = SDL_WaitEventTimeout(nullptr, 33);  // the bar moves; an event comes at once
    return pressed;
  }

 private:
  const UpdateScreen& s_;
  std::atomic<bool>& shown_;  // UpdateNews::screen_shown
  DeferredDrops drops_;
  std::vector<Input> ignored_;
};

// --- Work on a thread ---

using Work = std::function<std::expected<std::string, Refusal>(const std::stop_token&)>;

enum class End : std::uint8_t { Done, Cancelled, Closed, Broken };
struct Outcome {
  End end = End::Done;
  std::expected<std::string, Refusal> result;
};

// work on its thread while each frame shows dialog(); its button (the only one) stops it, and so does the
// deadline (host_now_us), counted as cancelled.
Outcome run_work(OfferWindow& window, const Work& work, const std::function<Dialog()>& dialog,
                 std::int64_t deadline_us = std::numeric_limits<std::int64_t>::max()) {
  struct Shared {
    std::mutex mutex;
    std::optional<std::expected<std::string, Refusal>> result;
  };
  auto shared = std::make_shared<Shared>();
  auto worker = start_thread("update-screen", ThreadReport([shared](const Refusal& refused) {
                               const std::scoped_lock lock(shared->mutex);
                               if (!shared->result) shared->result = std::unexpected(refused);
                             }),
                             [shared, work](const std::stop_token& stop, const ThreadReport&) {
                               auto done = work(stop);
                               const std::scoped_lock lock(shared->mutex);
                               shared->result = std::move(done);
                             });
  if (!worker) return {.end = End::Done, .result = std::unexpected(worker.error())};
  while (true) {
    {
      const std::scoped_lock lock(shared->mutex);
      if (shared->result) return {.end = End::Done, .result = std::move(*shared->result)};
    }
    int pressed = window.frame(dialog());
    if (pressed == kNothing && host_now_us() > deadline_us) pressed = 0;
    if (pressed == kNothing) continue;
    worker->request_stop();  // the download stops; the thread is joined on return
    if (pressed == kClosed) return {.end = End::Closed, .result = {}};
    return {.end = pressed == kBroken ? End::Broken : End::Cancelled, .result = {}};
  }
}

// --- The steps ---

// How long a check runs before its screen appears, and at most: Kirari is often opened on an episode to watch
// at once, a slow network does not hold it back (the session's thread checks again later).
constexpr std::int64_t kQuietCheckUs = 1'500'000;
constexpr std::int64_t kCheckLimitUs = 5'000'000;
// "Remind me later": the next offer of the same version, not at the next episode opened.
constexpr std::int64_t kRemindSeconds = 86'400;

// The check, when it is due. A failure (no network) is only logged, and so is a check skipped or longer than
// kCheckLimitUs: the launch goes on with what update.toml already knows.
std::optional<LaunchUpdate> check_if_due(OfferWindow& window, const std::filesystem::path& state_file,
                                         const PlaySettings& saved) {
  if (!update_due(load_update_state(state_file), saved.update_mode, saved.update_frequency,
                  core::unix_now_s()))
    return std::nullopt;
  // A check answers in a moment: its screen only appears if it lasts, so that nothing flashes at each launch.
  const std::int64_t shown_from = host_now_us() + kQuietCheckUs;
  const auto checking = [shown_from] {
    if (host_now_us() < shown_from) return Dialog{};
    return Dialog{.heading = i18n::tr("Checking for updates"),
                  .lines = {i18n::tr("Kirari is checking for a new version.")},
                  .bar = true,
                  .buttons = {i18n::tr("Skip")},
                  .primary = std::nullopt,
                  .enter = std::nullopt};
  };
  const Outcome checked = run_work(
      window, [state_file](const std::stop_token& stop) { return check_updates_now(state_file, stop); },
      checking, host_now_us() + kCheckLimitUs);
  if (checked.end == End::Closed) return LaunchUpdate::Closed;
  if (checked.end == End::Broken) return LaunchUpdate::Go;
  // Skipped or too long: a version found by an earlier check is still offered.
  if (checked.end == End::Cancelled) return std::nullopt;
  if (!checked.result)
    log_channel("app")->info("update check: {}", checked.result.error().detail);  // i18n-ok: log
  return std::nullopt;
}

enum class Answer : std::uint8_t { Install, Skip, Later, Closed };

// "Ask me": the version available, the installed one, and the choice, as most applications offer it (install,
// skip this version, remind me later). Only a copy that updates itself gets it (launch_step).
Answer offer(OfferWindow& window, const UpdateState& state) {
  Dialog d{.heading = i18n::tr_format("Kirari {} is available", state.latest_version),
           .lines = {i18n::tr_format("Installed version: {}", installed_version())}};
  d.lines.emplace_back(
      i18n::tr("Kirari downloads it, checks its signature, then restarts on it. If it does "
               "not start properly, the previous version comes back."));
  d.buttons = {i18n::tr("Install now"), i18n::tr("Skip this version"), i18n::tr("Remind me later")};
  d.link = i18n::tr("What's new");
  d.lines.emplace_back(
      i18n::tr("To install updates without being asked, or to stop checking: Settings > "
               "General > Application."));
  constexpr int kSkip = 1;
  constexpr int kLater = 2;
  const std::string notes = download_page_url(state.notes_url, release_repo());
  while (true) {
    const int pressed = window.frame(d);
    if (pressed == kClosed) return Answer::Closed;
    if (pressed == kBroken || pressed == kLater) return Answer::Later;
    if (pressed == kSkip) return Answer::Skip;
    if (pressed == 0) return Answer::Install;
    if (pressed == kLink && !SDL_OpenURL(notes.c_str()))
      log_channel("app")->warn("update: {}", SDL_GetError());  // i18n-ok: log
  }
}

// A failed installation: why, then Continue, or the download page to install it by hand.
LaunchUpdate failed(OfferWindow& window, const std::string& version, const std::string& why,
                    const std::string& notes_url) {
  const Dialog d{.heading = i18n::tr_format("Kirari {} could not be installed", version),
                 .lines = {why, i18n::tr("This version of Kirari stays. Settings > General > Application can "
                                         "try again, or the download page has the new version.")},
                 .buttons = {i18n::tr("Continue"), i18n::tr("Download page")},
                 .escape = 0};
  while (true) {
    const int pressed = window.frame(d);
    if (pressed == kClosed) return LaunchUpdate::Closed;
    if (pressed == 1) {
      const std::string url = download_page_url(notes_url, release_repo());
      if (!SDL_OpenURL(url.c_str())) log_channel("app")->warn("update: {}", SDL_GetError());  // i18n-ok: log
    }
    if (pressed != kNothing) return LaunchUpdate::Go;
  }
}

// The download of the version and its preparation, with its progress.
Dialog installing(const std::string& version) {
  Dialog d{.heading = i18n::tr_format("Installing Kirari {}", version),
           .bar = true,
           .buttons = {i18n::tr("Cancel")},
           .primary = std::nullopt,
           .enter = std::nullopt};
  const std::optional<DownloadProgress> progress = download_progress();
  if (progress && progress->total > 0) {
    constexpr double kMegabyte = 1024.0 * 1024.0;
    d.lines.emplace_back(i18n::tr_format("Downloading: {} of {} MB",
                                         static_cast<int>(static_cast<double>(progress->done) / kMegabyte),
                                         static_cast<int>(static_cast<double>(progress->total) / kMegabyte)));
    d.fraction =
        static_cast<float>(static_cast<double>(progress->done) / static_cast<double>(progress->total));
  } else {
    d.lines.emplace_back(i18n::tr("Checking and preparing the new version"));
  }
  return d;
}

// Downloads and prepares the version, then asks the closing to install it (UpdateState::install_asked) and
// the player to restart. asked: the user chose it now (download_update's manual).
LaunchUpdate install(OfferWindow& window, const UpdateScreen& s, const InstallPlace& place,
                     const std::string& version, bool asked) {
  const std::filesystem::path state_file = paths::update_state(s.paths.data);
  const Outcome got = run_work(
      window,
      [state_file, place, asked](const std::stop_token& stop) {
        return download_update(state_file, place, {.manual = asked}, stop);
      },
      [&version] { return installing(version); });
  if (got.end == End::Closed) return LaunchUpdate::Closed;
  if (got.end != End::Done) {
    log_channel("app")->info("update {}: cancelled", version);  // i18n-ok: log
    return LaunchUpdate::Go;
  }
  if (!got.result || !installs_at_close(load_update_state(state_file), place)) {
    const std::string why = got.result ? *got.result : visible_error(got.result.error());
    // The version tried, newer than the one offered if the manifest moved on in between.
    const UpdateState after = load_update_state(state_file);
    const std::string& tried = after.latest_version.empty() ? version : after.latest_version;
    log_channel("app")->warn("update {} not ready: {}", tried, why);  // i18n-ok: log
    return failed(window, tried, why, after.notes_url);
  }
  const std::string ready = load_update_state(state_file).latest_version;
  // Said for a moment before the restart; closing the window then stops there, nothing installed.
  const Dialog restarting{.heading = i18n::tr_format("Kirari {} is ready", ready),
                          .lines = {i18n::tr("Kirari will restart to install it.")},
                          .bar = true,
                          .fraction = 1.0F,
                          .enter = std::nullopt};
  const std::int64_t until = host_now_us() + 1'500'000;
  while (host_now_us() < until) {
    const int pressed = window.frame(restarting);
    if (pressed == kClosed) return LaunchUpdate::Closed;
    if (pressed == kBroken) break;
  }
  std::ignore = change_update_state(state_file, [](UpdateState& st) { st.install_asked = true; });
  if (!ask_relaunch(s.paths, s.file, std::nullopt, false, RelaunchReason::Settings)) {
    std::ignore = change_update_state(state_file, [](UpdateState& st) { st.install_asked = false; });
    return LaunchUpdate::Go;
  }
  log_channel("app")->info("update {}: ready, the player restarts to install it", ready);  // i18n-ok: log
  return LaunchUpdate::Restart;
}

}  // namespace

LaunchUpdate run_launch_update(const UpdateScreen& s, UpdateNews& news) {
  if (!s.paths.updates) return LaunchUpdate::Go;
  const std::filesystem::path state_file = paths::update_state(s.paths.data);
  // A request left by a launch that did not restart: only a restart asked for now installs.
  if (load_update_state(state_file).install_asked)
    std::ignore = change_update_state(state_file, [](UpdateState& st) { st.install_asked = false; });
  const auto saved = peek_settings(s.settings_path);
  if (!saved || saved->update_mode == UpdateMode::Never) return LaunchUpdate::Go;
  // A restart of the player (a setting, a lost GPU, the installation just made or undone) shows nothing in
  // the middle of a session: playback's notice and General > Application still tell.
  if (s.relaunched) return LaunchUpdate::Go;
  OfferWindow window(s, news.screen_shown);
  if (const auto stop = check_if_due(window, state_file, *saved)) return *stop;
  const UpdateState state = load_update_state(state_file);
  const InstallPlace place = find_install_place(s.paths.executable);
  // Everything else (a copy installed by the system, a version in trial, skipped or put off) waits for
  // playback's notice or General > Application.
  switch (launch_step(state, saved->update_mode, place, core::unix_now_s())) {
    case LaunchStep::Nothing:
      return LaunchUpdate::Go;
    case LaunchStep::Install:
      news.offered.store(true);
      return install(window, s, place, state.latest_version, false);
    case LaunchStep::Offer:
      break;
  }
  news.offered.store(true);
  switch (offer(window, state)) {
    case Answer::Closed:
      return LaunchUpdate::Closed;
    case Answer::Later:
      log_channel("app")->info("update {}: later", state.latest_version);  // i18n-ok: log
      std::ignore = change_update_state(state_file, [&state](UpdateState& st) {
        st.remind_version = state.latest_version;
        st.remind_after_unix = core::unix_now_s() + kRemindSeconds;
      });
      return LaunchUpdate::Go;
    case Answer::Skip:
      log_channel("app")->info("update {}: skipped", state.latest_version);  // i18n-ok: log
      std::ignore = change_update_state(
          state_file, [&state](UpdateState& st) { st.skipped_version = state.latest_version; });
      return LaunchUpdate::Go;
    case Answer::Install:
      break;
  }
  return install(window, s, place, state.latest_version, true);
}

}  // namespace kirari::app::play
