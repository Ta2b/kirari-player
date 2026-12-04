// Général > Application et la préparation du mode Performance (settings_system.h).
#include "app/play/ui/menu/settings_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <ctime>
#include <expected>
#include <format>

#include <SDL3/SDL_misc.h>
#include <SDL3/SDL_video.h>
#include <imgui.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/bench/auto_bench_run.h"
#include "app/play/engines/span_auto.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/settings/paths.h"
#include "app/play/system/updater.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/ui_scale.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/auto_config.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

using panel::kWarn;
using panel::note;
using panel::section;

// --- Lecteur par défaut, langue et taille de l'interface ---

void default_player_page(const PlayerPlace& place, SystemNote& last, bool already_default) {
  section(i18n::tr("Default player"));
  panel::wrapped(i18n::tr("Videos (mkv, mp4, webm, avi, mov…) open in Kirari from the file manager."));
  if (already_default) note(i18n::tr("Kirari is already the default video player."));
#ifdef __APPLE__
  static_cast<void>(last);
  note(register_player(place).value_or(std::string()));
#else
  if (last.pending && last.pending->wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    const std::expected<std::string, Refusal> done = last.pending->get();
    if (!done) log_channel("app")->warn("inscription : {} {}", name(done.error().code), done.error().detail);
    last =
        done ? SystemNote{.text = *done} : SystemNote{.text = visible_error(done.error()), .refused = true};
  }
  const bool busy = last.pending != nullptr;
  const auto start = [&](std::expected<std::string, Refusal> (*action)(const PlayerPlace&)) {
    last.pending =
        start_abandonable_task<std::string>("registration", [action, place] { return action(place); });
    last.text.clear();
    last.refused = false;
  };
  ImGui::BeginDisabled(busy);
  if (ImGui::Button(i18n::tr("Make this the default player"))) start(&choose_as_default);
  panel::same_line_if_fits(i18n::tr("Add to \"Open with\""));
  if (ImGui::Button(i18n::tr("Add to \"Open with\""))) start(&register_player);
  panel::same_line_if_fits(i18n::tr("Remove from \"Open with\""));
  if (ImGui::Button(i18n::tr("Remove from \"Open with\""))) start(&unregister_player);
  ImGui::EndDisabled();
  if (busy) {
    note(i18n::tr("Working…"));
  } else if (last.refused) {
    ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
    panel::wrapped(last.text.c_str());
    ImGui::PopStyleColor();
  } else if (!last.text.empty()) {
    note(last.text);
  }
#endif
}

bool interface_language_combo(const char* label, std::string& code) {
  // Les noms des langues restent dans leur langue ; « Système » dit celle qu'il donne ici.
  const auto name = [](i18n::Language language) {
    return language == i18n::Language::French ? "Français" : "English";  // i18n-ok : noms des langues
  };
  const std::string system =
      i18n::tr_format("System ({})", name(interface_language(kSystemInterfaceLanguage)));
  const bool follows = code.empty() || code == kSystemInterfaceLanguage;
  const std::string shown = follows ? system : name(i18n::language_from_code(code));
  bool picked = false;
  if (ImGui::BeginCombo(label, shown.c_str())) {
    const auto entry = [&](const char* text, std::string_view value, bool selected) {
      if (ImGui::Selectable(text, selected) && !selected) {
        code = std::string(value);
        picked = true;
      }
    };
    entry(system.c_str(), kSystemInterfaceLanguage, follows);
    entry("English", "en", code == "en");   // i18n-ok
    entry("Français", "fr", code == "fr");  // i18n-ok
    ImGui::EndCombo();
  }
  return picked;
}

namespace {

// Taille de l'interface : automatique, ou de 100 à 200 % par pas de 25.
void ui_scale_combo(int& percent) {
  const std::string automatic = i18n::tr("Automatic");
  const std::string shown = percent == 0 ? automatic : std::format("{} %", percent);
  if (panel::combo(i18n::tr("Interface size"), shown.c_str(), percent != 0)) {
    if (ImGui::Selectable(automatic.c_str(), percent == 0)) percent = 0;
    for (int value = kUiScalePercent.lo; value <= kUiScalePercent.hi; value += 25) {
      if (ImGui::Selectable(std::format("{} %", value).c_str(), percent == value)) percent = value;
    }
    ImGui::EndCombo();
  }
  panel::reset_on_right_click(percent, 0);
  panel::tip(i18n::tr("Interface size"),
             i18n::tr("Size of the menus and the playback bar. Automatic follows the scale of the desktop, "
                      "and enlarges a large screen left at 100 % (1440p and up) on Linux. Recommended: "
                      "Automatic."));
}

// Une pastille de la teinte devant son nom : la couleur se voit avant d'être choisie.
bool accent_item(AccentColor color, bool selected) {
  const float side = ImGui::GetTextLineHeight();
  const ImVec2 at = ImGui::GetCursorScreenPos();
  const std::string text = std::format("##accent{}", static_cast<int>(color));
  const bool picked = ImGui::Selectable(text.c_str(), selected);
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const float pad = ImGui::GetStyle().FramePadding.y * 0.5F;
  draw->AddCircleFilled({at.x + side * 0.5F, at.y + side * 0.5F + pad}, side * 0.4F,
                        ImGui::GetColorU32(theme::accent_of(color).accent));
  draw->AddText({at.x + side * 1.4F, at.y + pad}, ImGui::GetColorU32(ImGuiCol_Text), label(color).data());
  return picked;
}

// La couleur d'accent : quatre teintes de même clarté (theme.cpp), prises en direct.
void accent_combo(AccentColor& color) {
  constexpr AccentColor kDefault = AccentColor::Cyan;  // PlaySettings::accent
  if (panel::combo(i18n::tr("Accent colour"), label(color).data(), color != kDefault)) {
    for (int i = 0; i < kAccentColorCount; ++i) {
      const auto each = static_cast<AccentColor>(i);
      if (accent_item(each, color == each)) color = each;
    }
    ImGui::EndCombo();
  }
  panel::reset_on_right_click(color, kDefault);
  panel::tip(
      i18n::tr("Accent colour"),
      i18n::tr("Colour of the progress bar, of checked boxes and of chosen items. Green, amber and red "
               "stay for recommended choices, warnings and errors. Recommended: Cyan, the colour of "
               "the logo."));
}

}  // namespace

void language_section(PlaySettings& d) {
  section(i18n::tr("Interface"));
  interface_language_combo(panel::left(i18n::tr("Interface language")).c_str(), d.language);
  panel::tip(
      i18n::tr("Interface language"),
      i18n::tr("System follows the language of the computer when the player has it, English otherwise. The "
               "change shows at once. Recommended: System."));
  ui_scale_combo(d.ui_scale);
  accent_combo(d.accent);
  panel::check(i18n::tr("Reduce animations"), d.reduce_motion, PlaySettings{}.reduce_motion,
               {.body = i18n::tr("Menus, the bar and the cards appear and go at once, without fading or "
                                 "sliding. Recommended: off, unless motion on screen bothers you.")});
  panel::check(
      i18n::tr("Previews on the progress bar"), d.seek_previews, PlaySettings{}.seek_previews,
      {.body = i18n::tr("Shows a small picture of the video when the mouse is over the progress bar. "
                        "The picture is the nearest keyframe, a few seconds before or at the pointed "
                        "time. It uses one processor core while the mouse is over "
                        "the bar, nothing otherwise. Not for HDR videos. Recommended: off on a laptop, "
                        "on otherwise.")});
  // La langue se pose par apply_live (lecture) ou à l'accueil quand elle change, pas ici à chaque image
  // (C23-11).
}

// --- Mises à jour ---

namespace {

// A23-04 : update.toml relu à l'ouverture de la page, après une vérification, puis toutes les deux secondes
// (le fil des mises à jour peut l'écrire), pas à chaque image.
const UpdateState& page_state(UpdateNote& note, const std::filesystem::path& file) {
  const auto now = std::chrono::steady_clock::now();
  if (!note.state || now - note.read_at > std::chrono::seconds(2)) {
    note.state = load_update_state(file);
    note.read_at = now;
  }
  return *note.state;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void updates_page(PlaySettings& d, const PlayerPlace& place, UpdateNote& result) {
  const std::filesystem::path state_file = paths::update_state(place.app_data);
  if (result.pending && result.pending->wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    const std::expected<std::string, Refusal> done = result.pending->get();
    if (!done) log_channel("app")->warn("maj : {} {}", name(done.error().code), done.error().detail);
    result.pending.reset();
    result.text = done ? *done : visible_error(done.error());
    result.refused = !done;
    result.state.reset();  // la vérification vient de réécrire update.toml
  }
  const UpdateState& state = page_state(result, state_file);

  // Une simple notification (updater.h) : une version existe, et où la prendre ; rien ne s'installe.
  section(i18n::tr("Updates"));
  // Une seule liste, comme chez Dolphin : « Jamais » ou la fréquence des notifications.
  struct Choice {
    UpdateMode mode;
    UpdateFrequency frequency;
    const char* label;
  };
  constexpr std::array<Choice, 4> kChoices{{
      {UpdateMode::Never, UpdateFrequency::Daily, "Never"},
      {UpdateMode::Notify, UpdateFrequency::Launch, "At every launch"},
      {UpdateMode::Notify, UpdateFrequency::Daily, "Daily"},
      {UpdateMode::Notify, UpdateFrequency::Weekly, "Weekly"},
  }};
  const auto is_current = [&d](const Choice& c) {
    return c.mode == d.update_mode && (c.mode == UpdateMode::Never || c.frequency == d.update_frequency);
  };
  const auto* current = std::ranges::find_if(kChoices, is_current);
  if (panel::combo(i18n::tr("Notify me"), i18n::tr(current != kChoices.end() ? current->label : "Daily"))) {
    for (const Choice& choice : kChoices) {
      if (!ImGui::Selectable(i18n::tr(choice.label), is_current(choice))) continue;
      d.update_mode = choice.mode;
      if (choice.mode == UpdateMode::Notify) d.update_frequency = choice.frequency;
    }
    ImGui::EndCombo();
  }
  const std::array<panel::ChoiceLine, 2> lines{{
      {.name = i18n::tr("Never"),
       .text = i18n::tr("No update notifications. Engine packages of this version are still looked up.")},
      {.name = i18n::tr("At every launch, Daily, Weekly"),
       .text = i18n::tr("A notification when a new version is out; you install it yourself.")},
  }};
  panel::tip(i18n::tr("Notify me"),
             i18n::tr("Checks for a new version of Kirari, signed, and tells you; nothing is installed. "
                      "Recommended: Daily."),
             panel::Apply::Live, {}, lines);
  if (update_public_keys({}).empty())
    note(i18n::tr("This package has no signing key: updates cannot be verified."));
  note(i18n::tr_format("Installed version: {}", installed_version()));
  if (!state.latest_version.empty()) note(i18n::tr_format("Available: {}", state.latest_version));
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

  const bool busy = result.pending != nullptr;
  ImGui::BeginDisabled(busy);
  if (ImGui::Button(i18n::tr("Check now"))) {
    result.pending = start_task<std::string>(
        "settings", [state_file, stop = result.stop] -> std::expected<std::string, Refusal> {
          return check_updates_now(state_file, stop->get_token());
        });
    result.text.clear();
    result.refused = false;
  }
  ImGui::EndDisabled();
  // La page de la release (ses notes, du manifeste signé, en https), sinon celle des releases : l'utilisateur
  // y prend l'archive ou l'installeur.
  if (!state.latest_version.empty()) {
    ImGui::SameLine();
    if (ImGui::Button(i18n::tr("Download page"))) {
      const std::string url = download_page_url(state.notes_url, release_repo());
      SDL_OpenURL(url.c_str());
    }
  }
  if (busy) {
    note(i18n::tr("Working…"));
  } else if (result.refused) {
    ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
    panel::wrapped(result.text.c_str());
    ImGui::PopStyleColor();
  } else if (!result.text.empty()) {
    note(result.text);
  }
  if (!state.last_error.empty() && result.text.empty())
    note(i18n::tr_format("The last check failed: {}", i18n::tr_view(state.last_error)));
}

// --- Préparation du mode Performance ---

bool start_span_prepare(const SpanPrepare& prepare, PrepareNote& state) {
  if (!prepare.offered || !prepare.run || state.pending ||
      (state.failure && state.failure->code == RefusalCode::DeviceLost))
    return false;
  auto progress = std::make_shared<SpanDeriveProgress>();
  auto stop = std::make_shared<std::stop_source>();
  state.progress = progress;
  state.stop = stop;
  state.pending = start_task<std::string>(
      "settings", [run = prepare.run, progress, stop] -> std::expected<std::string, Refusal> {
        try {
          return run(*progress, stop->get_token());
        } catch (const std::exception& error) {  // un thread qui lève ne doit pas emporter le lecteur
          return std::unexpected(Refusal{RefusalCode::ThreadFailed, error.what()});
        }
      });
  state.text.clear();
  state.refused = false;
  state.completed = false;
  state.failure.reset();
  return true;
}

void span_prepare_section(const SpanPrepare& prepare, PrepareNote& state) {
  section(i18n::tr("SPAN Performance mode (FP8)"));
  panel::wrapped(
      i18n::tr("With SPAN's Performance precision, the player prepares this mode by itself for the open "
               "video (about a minute, FP16 meanwhile). Redo it by hand here."));
  poll_prepare(state);
  const bool busy = state.pending != nullptr;
  note(prepare.note);
  if (prepare.offered) {
    ImGui::BeginDisabled(busy);
    if (ImGui::Button(i18n::tr("Prepare again for this video"))) start_span_prepare(prepare, state);
    ImGui::EndDisabled();
    if (busy) {
      ImGui::SameLine();
      if (ImGui::Button(i18n::tr("Cancel##span_prepare")) && state.stop) state.stop->request_stop();
    }
  }
  if (busy && state.progress) {
    const auto [fraction, stage] = state.progress->get();
    ImGui::ProgressBar(fraction, ImVec2(-1.0F, 0.0F), stage.c_str());
  } else if (state.refused) {
    ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
    panel::wrapped(state.text.c_str());
    ImGui::PopStyleColor();
  } else if (!state.text.empty()) {
    note(state.text);
  }
}

// --- Signaler un problème ---

namespace {

// Encode une valeur pour une chaîne de requête (tout ce qui n'est pas non réservé passe en %XX).
std::string url_encoded(std::string_view text) {
  std::string out;
  for (const char raw : text) {
    const auto c = static_cast<unsigned char>(raw);
    if (std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.' || c == '~') {
      out.push_back(raw);
    } else {
      out += std::format("%{:02X}", c);
    }
  }
  return out;
}

// La page du signalement avec ce que le lecteur sait déjà : version, carte graphique et pilote vidéo
// (B39-06). Aucun chemin n'y passe. Le dépôt est celui qui porte le formulaire
// (.github/ISSUE_TEMPLATE/bug.yml) : le dépôt des releases, lui, n'a pas ce formulaire.
std::string issue_url(const std::string& gpu_name) {
  std::string url = "https://github.com/Ta2b/kirari-player/issues/new?template=bug.yml";
  url += "&version=" + url_encoded(installed_version());
  if (!gpu_name.empty()) url += "&gpu=" + url_encoded(gpu_name);
  return url;
}

}  // namespace

void report_problem_section(const PlayerPlace& place, const std::string& gpu_name) {
  const std::string issue = issue_url(gpu_name);
  // Ce que le dernier clic a donné, montré sous le bouton.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables) : le seul thread de l'interface
  static std::string last;
  section(i18n::tr("Report a problem"));
  if (ImGui::Button(i18n::tr("Copy the report and open the page"))) {
    if (!gpu_name.empty()) note_report_fact("GPU", gpu_name);
    if (const char* driver = SDL_GetCurrentVideoDriver(); driver != nullptr)
      note_report_fact("SDL video", driver);
    ImGui::SetClipboardText(current_report(core::to_utf8(place.home)).c_str());
    last = SDL_OpenURL(issue.c_str()) ? i18n::tr("Report copied. Paste it into the page that opened.")
                                      : i18n::tr_format("Report copied. Open {} and paste it there.", issue);
  }
  if (!last.empty()) panel::wrapped(last.c_str());
  panel::tip(i18n::tr(
      "Copies the version, the system, the graphics card, the preset and the end of the log (and the one "
      "before it after a crash), with only the file names of your videos, then opens the report page. "
      "Paste the report there."));
}

}  // namespace kirari::app::play
