// General > Application (settings_system.h).
#include "app/play/ui/menu/settings_system.h"

#include <algorithm>
#include <array>
#include <ctime>
#include <expected>
#include <format>
#include <tuple>
#include <utility>

#include <SDL3/SDL_misc.h>
#include <SDL3/SDL_video.h>
#include <imgui.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/bench/auto_bench_run.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/settings/paths.h"
#include "app/play/system/update_install.h"
#include "app/play/system/update_outcome.h"
#include "app/play/system/update_thread.h"
#include "app/play/system/updater.h"
#include "app/play/ui/menu/font_field.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/ui_fonts.h"
#include "app/play/ui/ui_scale.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/auto_config.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

// --- Default player, interface language and size ---

void take_finished(SystemNote& last) {
  if (!last.pending || last.pending->wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  const std::expected<std::string, Refusal> done = last.pending->get();
  if (!done) log_channel("app")->warn("registration: {} {}", name(done.error().code), done.error().detail);
  // Only the action's own fields: the line of "Copy the report", which shares this note, stays.
  last.text = done ? *done : visible_error(done.error());
  last.refused = !done;
  last.pending.reset();
}

void default_player_page(const PlayerPlace& place, SystemNote& last, bool already_default) {
  section(i18n::tr("Default player"));
  panel::wrapped(i18n::tr("Videos (mkv, mp4, webm, avi, mov…) open in Kirari from the file manager."));
  if (already_default) note(i18n::tr("Kirari is already the default video player."));
#ifdef __APPLE__
  static_cast<void>(last);
  note(register_player(place).value_or(std::string()));
#else
  const bool busy = last.pending != nullptr;
  const auto start = [&](std::expected<std::string, Refusal> (*action)(const PlayerPlace&)) {
    last.pending =
        start_abandonable_task<std::string>("registration", [action, place] { return action(place); });
    last.text.clear();
    last.refused = false;
  };
  ImGui::BeginDisabled(busy);
  if (panel::button(i18n::tr("Make this the default player"))) start(&choose_as_default);
  panel::same_line_if_fits(i18n::tr("Add to \"Open with\""));
  if (panel::button(i18n::tr("Add to \"Open with\""))) start(&register_player);
  panel::same_line_if_fits(i18n::tr("Remove from \"Open with\""));
  if (panel::button(i18n::tr("Remove from \"Open with\""))) start(&unregister_player);
  ImGui::EndDisabled();
  if (busy) {
    note(i18n::tr("Working…"));
  } else if (last.refused) {
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
    panel::wrapped(last.text.c_str());
    ImGui::PopStyleColor();
  } else if (!last.text.empty()) {
    note(last.text);
  }
#endif
}

bool interface_language_choice(const char* label, std::string& code, const std::string& reference) {
  // The languages' names stay in their own language; the system's says which one it gives here.
  const bool french = interface_language(kSystemInterfaceLanguage) == i18n::Language::French;
  const std::string system =
      i18n::tr_format("The language of this computer: {}.", french ? "Français" : "English");  // i18n-ok
  const std::array<panel::Option<std::string_view>, 3> languages{{
      {.value = kSystemInterfaceLanguage, .name = i18n::tr("System"), .text = system},
      {.value = "en", .name = "English"},   // i18n-ok
      {.value = "fr", .name = "Français"},  // i18n-ok
  }};
  const auto shown = [](const std::string& value) {
    return value.empty() ? std::string_view(kSystemInterfaceLanguage) : std::string_view(value);
  };
  std::string_view chosen = shown(code);
  if (!panel::choice(label, chosen, shown(reference),
                     std::span<const panel::Option<std::string_view>>(languages),
                     {.title = i18n::tr("Interface language"),
                      .body = i18n::tr("System follows the language of the computer when the player has it, "
                                       "English otherwise. The change shows at once. Recommended: System.")}))
    return false;
  code = std::string(chosen);
  return true;
}

namespace {

// Interface size: automatic, or from 100 to 200 % in steps of 5.
void ui_scale_combo(int& percent) {
  const std::string automatic = i18n::tr("Automatic");
  const std::string shown = percent == 0 ? automatic : std::format("{} %", percent);
  if (panel::combo(i18n::tr("Size"), shown.c_str(), percent != 0, ImGuiComboFlags_HeightRegular)) {
    if (panel::option(automatic.c_str(), percent == 0)) percent = 0;
    for (int value = kUiScalePercent.lo; value <= kUiScalePercent.hi; value += 5) {
      if (panel::option(std::format("{} %", value).c_str(), percent == value)) percent = value;
    }
    ImGui::EndCombo();
  }
  panel::rename_row(i18n::tr("Interface size"));
  panel::reset_on_right_click(percent, 0);
  panel::tip(i18n::tr("Interface size"),
             i18n::tr("Size of the menus, the playback bar and the statistics. Automatic follows the scale "
                      "of the desktop, "
                      "and enlarges a large screen left at 100 % (1440p and up) on Linux. A small window "
                      "keeps it smaller. Recommended: Automatic."));
}

}  // namespace

// The look of the whole interface (theme.h), taken live.
void theme_combo(UiTheme& theme) {
  constexpr UiTheme kDefault = UiTheme::Classic;  // PlaySettings::theme
  // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): label returns a literal
  if (panel::combo(i18n::tr("Theme"), label(theme).data(), theme != kDefault)) {
    for (int i = 0; i < kUiThemeCount; ++i) {
      const auto each = static_cast<UiTheme>(i);
      // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): label returns a literal
      if (panel::option(label(each).data(), theme == each)) theme = each;
    }
    ImGui::EndCombo();
  }
  panel::reset_on_right_click(theme, kDefault);
  panel::tip(
      i18n::tr("Theme"),
      i18n::tr("Look of the home screen, of the playback bar and of the menus. Classic is Kirari's own. The "
               "others follow Windows 11 (Fluent), Android and YouTube (Material), mpv's uosc (Minimal), "
               "GNOME (Adwaita), a television (Living room), Apple before and after its glass (macOS, "
               "Liquid Glass) and KDE Plasma (Breeze). Liquid Glass bends and blurs the video behind it at "
               "each frame: it asks a little more of the graphics card. The change shows at once."));
}

// The accent colour: that of the theme, or one of four hues of the same lightness (theme_designs.cpp), taken
// live. Swatches: a colour is chosen by eye.
void accent_choice(AccentColor& color) {
  constexpr AccentColor kDefault = AccentColor::Theme;  // PlaySettings::accent
  std::array<ImVec4, kAccentColorCount> hues{};
  std::array<AccentColor, kAccentColorCount> colors{};
  std::size_t count = 0;
  int chosen = -1;
  for (int i = 0; i < kAccentColorCount; ++i) {
    const auto each = static_cast<AccentColor>(i);
    const ImVec4 hue = theme::design_of(theme::current(), each).accent.accent;
    // The theme's own colour again, under another name: two swatches nobody could tell apart.
    if (each != color && i > 0 && ImGui::GetColorU32(hue) == ImGui::GetColorU32(hues[0])) continue;
    if (each == color) chosen = static_cast<int>(count);
    hues[count] = hue;
    colors[count++] = each;
  }
  // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): label returns a literal
  const char* const said = label(color).data();
  const int pressed = panel::swatches(i18n::tr("Accent"), std::span<const ImVec4>(hues.data(), count), chosen,
                                      false, said, color != kDefault);
  if (pressed >= 0) color = colors[static_cast<std::size_t>(pressed)];
  panel::rename_row(i18n::tr("Accent colour"));
  panel::reset_on_right_click(color, kDefault, "accent##reset");
  panel::tip(
      i18n::tr("Accent colour"),
      i18n::tr(
          "Colour of the progress bar, of checked boxes and of chosen items. Green, amber and red "
          "stay for recommended choices, warnings and errors. Recommended: the theme's, the first one."));
}

void language_section(PlaySettings& d, FontPicker& fonts) {
  section(i18n::tr("Interface"));
  interface_language_choice(i18n::tr("Language"), d.language, panel::defaults().language);
  ui_scale_combo(d.ui_scale);
  theme_combo(d.theme);
  accent_choice(d.accent);
  const ThemeFont own = theme_font(d.theme);
  font_field(i18n::tr("Font"), d.ui_font, own.family, fonts);
  panel::rename_row(i18n::tr("Interface font"));
  panel::tip(i18n::tr("Interface font"),
             i18n::tr("Font of the menus and the playback bar, among those installed on this computer. "
                      "Recommended: the theme's, shipped with the player."));
  panel::check(i18n::tr("Reduce animations"), d.reduce_motion, panel::defaults().reduce_motion,
               {.body = i18n::tr("Menus, the bar and the cards appear and go at once, without fading or "
                                 "sliding. Recommended: off, unless motion on screen bothers you.")});
  // The language is set by apply_live (playback) or on the home screen when it changes, not here at each
  // frame.
}

// --- Updates ---

namespace {

// update.toml read again when the page opens, after a check, then every two seconds (the updates thread may
// write it), not at each frame. A check of that thread begun before a return to Stable shows nothing here.
const UpdateState& page_state(UpdateNote& note, const std::filesystem::path& file, UpdateChannel channel) {
  const auto now = std::chrono::steady_clock::now();
  if (!note.state || now - note.read_at > std::chrono::seconds(2)) {
    note.state = load_update_state(file);
    forget_other_channel(*note.state, channel);
    note.read_at = now;
  }
  return *note.state;
}

// The mode, the frequency of the checks, which means nothing in "Never", then the versions offered. busy: a
// check or a download runs, for the channel it started with.
void update_choices(PlaySettings& d, bool busy) {
  section(i18n::tr("Updates"));
  const std::array<panel::Option<UpdateMode>, 3> modes{{
      {.value = UpdateMode::Ask,
       .name = i18n::tr("Ask##update"),
       .text = i18n::tr("Kirari checks for a new version in the background, then offers it on a screen at "
                        "the next launch: Install now, Skip this version or Remind me later.")},
      {.value = UpdateMode::Auto,
       .name = i18n::tr("Install##update"),
       .text =
           i18n::tr("Kirari checks for a new version in the background. At the next launch, it downloads "
                    "and installs it with its progress on screen, then restarts on it. If it does not start "
                    "properly, the previous version comes back.")},
      {.value = UpdateMode::Never, .name = i18n::tr("Never"), .text = i18n::tr("No check, no notification.")},
  }};
  panel::choice(i18n::tr("New version"), d.update_mode, panel::defaults().update_mode, std::span(modes),
                {.body = i18n::tr("Kirari checks for a new version and verifies its signature before "
                                  "installing it. Nothing is downloaded or installed without it being shown. "
                                  "Recommended: Ask.")});
  const std::array<panel::Option<UpdateFrequency>, 3> frequencies{{
      {.value = UpdateFrequency::Launch, .name = i18n::tr("Launch##check")},
      {.value = UpdateFrequency::Daily, .name = i18n::tr("Day##check")},
      {.value = UpdateFrequency::Weekly, .name = i18n::tr("Week##check")},
  }};
  panel::choice(
      i18n::tr("Check every"), d.update_frequency, panel::defaults().update_frequency, std::span(frequencies),
      {.title = i18n::tr("Check for updates"),
       .body =
           i18n::tr("How often Kirari asks for a new version, at launch. A version found during the session "
                    "is only announced. Recommended: at every launch."),
       .unavailable = panel::unless(d.update_mode != UpdateMode::Never,
                                    i18n::tr("Kirari never looks for a new version"))});
  const std::array<panel::Option<UpdateChannel>, 2> channels{{
      {.value = UpdateChannel::Stable,
       .name = i18n::tr("Stable##channel"),
       .text = i18n::tr("The finished versions only.")},
      {.value = UpdateChannel::Test,
       .name = i18n::tr("Test##channel"),
       .text = i18n::tr("The test versions (rc) too, published more often and before they are finished: they "
                        "may have more defects.")},
  }};
  panel::choice(i18n::tr("Versions offered"), d.update_channel, panel::defaults().update_channel,
                std::span(channels),
                {.body = i18n::tr("The versions Kirari looks for. Back on Stable, the test version installed "
                                  "stays until a newer stable one comes out. Recommended: Stable."),
                 .unavailable = panel::unless(!busy, i18n::tr("Working…"))});
}

// "Check now", and a change of channel.
void start_check(const std::filesystem::path& state_file, UpdateChannel channel, UpdateNote& result) {
  result.pending = start_task<std::string>(
      "settings", [state_file, channel, stop = result.stop] -> std::expected<std::string, Refusal> {
        return check_updates_now(state_file, channel, stop->get_token());
      });
  result.text.clear();
  result.refused = false;
}

// The installed version, the one available or ready, the last check. ready_here: "Restart to install"
// installs the prepared update over this copy (not another copy's, not a launch outside the single instance).
void update_version_notes(const UpdateState& state, bool ready_here) {
  if (update_public_keys({}).empty())
    note(i18n::tr("This package has no signing key: updates cannot be verified."));
  note(i18n::tr_format("Installed version: {}", installed_version()));
  if (ready_here) {
    note(i18n::tr_format("Kirari {} is downloaded: Restart to install puts it in place",
                         state.ready_version.empty() ? state.fetched_version : state.ready_version));
  } else if (const auto progress = download_progress(); progress && progress->total > 0) {
    constexpr double kMegabyte = 1024.0 * 1024.0;
    note(i18n::tr_format("Downloading Kirari {}: {} of {} MB", progress->version,
                         static_cast<int>(static_cast<double>(progress->done) / kMegabyte),
                         static_cast<int>(static_cast<double>(progress->total) / kMegabyte)));
  } else if (!state.latest_version.empty() && state.latest_version == state.skipped_version) {
    note(i18n::tr_format("Available: {} (skipped)", state.latest_version));
  } else if (!state.latest_version.empty()) {
    note(i18n::tr_format("Available: {}", state.latest_version));
  }
  if (state.last_check_unix > 0) {
    const std::time_t at = static_cast<std::time_t>(state.last_check_unix);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &at);
#else
    localtime_r(&at, &local);
#endif
    std::array<char, 32> text{};
    std::strftime(text.data(), text.size(), "%Y-%m-%d %H:%M", &local);
    note(i18n::tr_format("Last check: {}", text.data()));
  }
}

// "Restart to install": the closing installs the prepared update (update_thread.h), then the player starts
// again on this video.
void restart_to_install(const std::filesystem::path& state_file, UpdateNote& result) {
  std::ignore = change_update_state(state_file, [](UpdateState& s) { s.install_asked = true; });
  result.restart_asked = true;
}

// "Skip this version" for a copy without a launch screen, and the release's page.
void release_buttons(const UpdateState& state, const std::filesystem::path& state_file, bool self_updating,
                     UpdateNote& result) {
  // A copy the player does not update (system package) has no launch screen to skip a version: the notice
  // on the video stops here until a newer one.
  if (!self_updating && !state.latest_version.empty() && state.latest_version != state.skipped_version) {
    panel::same_line_if_fits(i18n::tr("Skip this version"));
    if (panel::button(i18n::tr("Skip this version"))) {
      const std::string skipped = state.latest_version;
      std::ignore =
          change_update_state(state_file, [&skipped](UpdateState& s) { s.skipped_version = skipped; });
      result.read_at = {};  // read again at the next frame (state stays valid for this one)
    }
  }
  // The release's page (its notes, from the signed manifest, over https), otherwise the releases page: the
  // user takes the archive or the installer there.
  if (!state.latest_version.empty()) {
    panel::same_line_if_fits(i18n::tr("Download page"));
    if (panel::button(i18n::tr("Download page"))) {
      const std::string url = download_page_url(state.notes_url, release_repo());
      SDL_OpenURL(url.c_str());
    }
  }
}

}  // namespace

// After "Install now", the page offers "Restart to install", as the applications that download their updates
// do: playback is not cut without the user's word.
void take_finished(UpdateNote& result) {
  if (!result.pending || result.pending->wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    return;
  const std::expected<std::string, Refusal> done = result.pending->get();
  if (!done) log_channel("app")->warn("update: {} {}", name(done.error().code), done.error().detail);
  result.pending.reset();
  result.text = done ? *done : update_error(done.error());
  result.refused = !done;
  result.state.reset();  // the task has just rewritten update.toml
}

void updates_page(PlaySettings& d, const PlayerPlace& place, bool playing, UpdateNote& result) {
  const std::filesystem::path state_file = paths::update_state(place.app_data);
  // updater.h finds the version, update_install.h downloads it and the closing installs it.
  if (!result.install) result.install = launch_install_place(place.executable);
  result.playing->store(playing);
  update_choices(d, result.pending != nullptr);
  // Changed here or by a reset of the settings. What the other channel left is not offered any more, and this
  // one answers at once; a check or a download still running for the other one ends first.
  if (result.pending == nullptr && result.channel != d.update_channel) {
    std::ignore = change_update_state(
        state_file, [channel = d.update_channel](UpdateState& s) { forget_other_channel(s, channel); });
    result.read_at = {};
    result.text.clear();
    result.refused = false;
    const bool opened = !result.channel;
    result.channel = d.update_channel;
    if (!opened && d.update_mode != UpdateMode::Never) start_check(state_file, d.update_channel, result);
  }
  const UpdateState& state = page_state(result, state_file, d.update_channel);
  const bool self_updating = result.install->kind != InstallKind::Elsewhere;
  if (!self_updating)
    note(i18n::tr(
        "This copy of Kirari is installed by your system, or in a folder Kirari cannot write to: the "
        "player only announces new versions."));
  // Only the user's player (the single instance) installs, over this copy.
  const bool installs_here = place.installs && self_updating;
  const bool ready_here = installs_here && installs_at_close(state, *result.install);
  update_version_notes(state, ready_here);

  const bool busy = result.pending != nullptr;
  ImGui::BeginDisabled(busy);
  if (panel::button(i18n::tr("Check now"))) start_check(state_file, d.update_channel, result);
  // Asked here, the download may begin during a video (slowly); "Restart to install" follows once it is
  // ready.
  if (!state.latest_version.empty() && installs_here && !ready_here && !blocked_here(*result.install)) {
    panel::same_line_if_fits(i18n::tr("Install now"));
    if (panel::button(i18n::tr("Install now"))) {
      result.pending = start_task<std::string>(
          "settings",
          [state_file, playing = result.playing, target = *result.install, channel = d.update_channel,
           stop = result.stop] -> std::expected<std::string, Refusal> {
            auto done = download_update(
                state_file, target,
                {.playing = [playing] { return playing->load(); }, .manual = true, .channel = channel},
                stop->get_token());
            // Said on the video too: the user may have closed the menu meanwhile.
            if (done && installs_at_close(load_update_state(state_file), target)) announce_ready_here();
            return done;
          });
      result.text.clear();
      result.refused = false;
    }
  }
  ImGui::EndDisabled();
  if (ready_here) {
    panel::same_line_if_fits(i18n::tr("Restart to install"));
    if (panel::button(i18n::tr("Restart to install"))) restart_to_install(state_file, result);
  }
  release_buttons(state, state_file, self_updating, result);
  if (busy) {
    note(i18n::tr("Working…"));
  } else if (result.refused) {
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
    panel::wrapped(result.text.c_str());
    ImGui::PopStyleColor();
  } else if (!result.text.empty() && !ready_here) {
    note(result.text);  // ready, the note above already says it
  }
  if (!state.last_error.empty() && result.text.empty())
    note(i18n::tr_format("The last update attempt failed: {}", shown_outcome(state.last_error)));
}

// --- Report a problem ---

void report_problem_section(const PlayerPlace& place, const std::string& gpu_name, std::string& last,
                            std::vector<Input>& actions) {
  section(i18n::tr("Report a problem"));
  if (panel::button(i18n::tr("Copy the report and open the page"))) {
    // The detailed GPU fact the player noted (VRAM, Resizable BAR, matrix units) stays; the name alone only
    // when there is none.
    const auto facts = report_facts();
    const bool gpu_known = std::ranges::any_of(facts, [](const auto& fact) { return fact.first == "GPU"; });
    if (!gpu_name.empty() && !gpu_known) note_report_fact("GPU", gpu_name);
    if (const char* driver = SDL_GetCurrentVideoDriver(); driver != nullptr)
      note_report_fact("SDL video", driver);
    ImGui::SetClipboardText(current_report(core::to_utf8(place.home)).c_str());
    const std::string issue = issue_page_url(installed_version(), gpu_name, facts);
    last = SDL_OpenURL(issue.c_str()) ? i18n::tr("Report copied. Paste it into the page that opened.")
                                      : i18n::tr_format("Report copied. Open {} and paste it there.", issue);
  }
  panel::tip(i18n::tr(
      "Copies the version, the system, the graphics card, the preset, the settings you changed, and the "
      "start and the end of the log (and of the one before it after a crash, an error or a restart, "
      "otherwise of the last session that crashed, up to three sessions back), with only the file names of "
      "your videos, then opens the report page. Paste the report there."));
  // The console, for the messages that end in "see log"; the folder, for the files of the sessions before.
  panel::same_line_if_fits(i18n::tr("Open the console"));
  if (panel::button(i18n::tr("Open the console"))) actions.emplace_back(ToggleConsole{});
  panel::tip(
      i18n::tr("Open the console"),
      i18n::tr("Shows the messages and the errors of the player as they come, to read or copy them. The "
               "key under Escape opens and closes it too."));
  // The path as it is: SDL opens a folder without a file://
  // address, whose accents Windows would read in the system's code page.
  if (const std::string folder = core::to_utf8(report_log_file().parent_path()); !folder.empty()) {
    panel::same_line_if_fits(i18n::tr("Open the log folder"));
    if (panel::button(i18n::tr("Open the log folder")))
      last =
          SDL_OpenURL(folder.c_str()) ? "" : i18n::tr_format("This folder could not be opened: {}", folder);
  }
  if (!last.empty()) panel::wrapped(last.c_str());
}

}  // namespace kirari::app::play
