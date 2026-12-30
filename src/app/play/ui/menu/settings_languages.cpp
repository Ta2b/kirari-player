// The Languages tab and the assistant's language choice (settings_languages.h).
#include "app/play/ui/menu/settings_languages.h"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/session/tracks.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

namespace {

std::string language_label(std::string_view tag) {
  if (tag == media::kOriginalAudio) return i18n::tr("Original (marked by the file)");
  std::string name = language_name(tag);
  return name.empty() ? std::string(tag) : name;  // a tag written by hand in play.toml
}

// A language to choose: `none_label` for the empty value (audio: "As in the file", subtitles: "None"; null:
// no empty value), the original marked by the file if `original`, otherwise one of the menu's languages. id:
// the list's, its label already written. True when the choice changes.
std::string chosen_language(const char* none_label, std::string_view tag) {
  return tag.empty() && none_label != nullptr ? none_label : language_label(tag);
}
bool language_list(const char* id, const char* none_label, std::string& tag, bool original) {
  std::string current = chosen_language(none_label, tag);
  if (tag == media::kOriginalAudio && panel::list_width(current.c_str()) > ImGui::CalcItemWidth())
    current = i18n::tr("Original");  // the open list says who marks it
  if (!panel::begin_combo(id, current.c_str())) return false;
  const std::string before = tag;
  if (none_label != nullptr && panel::option(none_label, tag.empty())) tag.clear();
  if (original && panel::option(i18n::tr("Original (marked by the file)"), tag == media::kOriginalAudio))
    tag = std::string(media::kOriginalAudio);
  for (const Language& language : menu_languages()) {
    if (panel::option(i18n::tr(language.name), same_language(tag, language.code)))
      tag = std::string(language.code);
  }
  ImGui::EndCombo();
  return tag != before;
}

const char* rank_title(std::size_t rank) {
  static_assert(limits::kLanguagePresets == 5, "one title per choice");
  switch (rank) {
    case 0:
      return i18n::tr("1st choice");
    case 1:
      return i18n::tr("2nd choice");
    case 2:
      return i18n::tr("3rd choice");
    case 3:
      return i18n::tr("4th choice");
    default:
      return i18n::tr("5th choice");
  }
}

}  // namespace

void simple_languages(std::string& own, LanguageVersion& version,
                      std::vector<media::LanguagePreset>& presets) {
  const std::string& own_default = panel::defaults().own_language;
  bool own_changed = false;
  if (panel::group_open()) panel::cell();  // side by side in the menu
  {
    const panel::BoldIf bold(own != own_default);
    own_changed = language_list(panel::left(i18n::tr("My language")).c_str(), nullptr, own, false);
  }
  own_changed = panel::reset_on_right_click(own, own_default) || own_changed;
  panel::tip(
      i18n::tr("My language"),
      i18n::tr("The language of your subtitles, or of the dub. Recommended: the default, which is the system "
               "language if the list has it, otherwise English."));
  if (panel::group_open()) panel::cell();
  LanguageVersion picked = version;
  constexpr LanguageVersion kDefaultVersion = LanguageVersion::Original;
  const std::array<panel::Option<LanguageVersion>, 3> versions{{
      {.value = LanguageVersion::Original,
       .name = i18n::tr("Original, subtitled"),
       .text =
           i18n::tr("The audio the file marks as original, else Japanese, else Chinese, with subtitles in "
                    "your language, else Japanese with English subtitles, else your dub.")},
      {.value = LanguageVersion::Dubbed,
       .name = i18n::tr("Dubbed"),
       .text = i18n::tr("The audio in your language without subtitles, else the original version.")},
      {.value = LanguageVersion::Custom, .name = i18n::tr("Custom")},
  }};
  // The third one is a state, not a choice: the tracks set one by one in Advanced.
  panel::choice(i18n::tr("I prefer"), picked, kDefaultVersion,
                std::span(versions).first(version == LanguageVersion::Custom ? 3 : 2),
                {.body = i18n::tr("Which tracks play when a file opens. Recommended: original version.")});
  if (picked != version || (own_changed && version != LanguageVersion::Custom)) {
    version = picked;
    presets = language_presets_for(own, version);
  }
  if (version == LanguageVersion::Custom)
    note(
        i18n::tr("Tracks chosen one by one in Advanced. Pick a version to go back to the automatic choice."));
}

namespace {

// The two arrows that move a choice up or down without entering everything again.
bool move_arrows(std::vector<media::LanguagePreset>& presets, std::size_t rank, std::size_t filled) {
  const float side = ImGui::GetFrameHeight();
  bool moved = false;
  const auto arrow = [&](const char* id, ImGuiDir direction, int step, const char* name, const char* what) {
    ImGui::BeginDisabled(!can_move_choice(rank, step, filled));
    if (ImGui::ArrowButtonEx(id, direction, {side, side})) {
      std::swap(presets[rank], presets[rank + static_cast<std::size_t>(step)]);
      moved = true;
    }
    panel::tip(name, what);
    ImGui::EndDisabled();
  };
  arrow("##up", ImGuiDir_Up, -1, i18n::tr("Move up"), i18n::tr("Tries this choice before the one above it."));
  ImGui::SameLine(0.0F, 4.0F * theme::unit());
  arrow("##down", ImGuiDir_Down, 1, i18n::tr("Move down"),
        i18n::tr("Tries this choice after the one below it."));
  return moved;
}

}  // namespace

// The five choices in one table, a line each: their order is read from top to bottom.
void track_choices(std::vector<media::LanguagePreset>& kept, LanguageVersion& version) {
  // The five lines shown, even when the file keeps fewer: the kept list only changes on a choice, otherwise
  // opening the page would count as a change ("Undo" would light up).
  std::vector<media::LanguagePreset> presets = kept;
  presets.resize(limits::kLanguagePresets);
  const std::size_t filled = std::min(kept.size(), presets.size());
  section(i18n::tr("Tracks, in order of preference"));
  if (!ImGui::BeginTable("##tracks", 4, ImGuiTableFlags_NoSavedSettings | ImGuiTableFlags_NoPadOuterX))
    return;
  // Each column in proportion to its names: in a narrow panel, one of them would be cut beside a free place.
  // When both still lack some, the choices are only numbered.
  float audio = 1.0F;
  float subtitles = 1.0F;
  for (const media::LanguagePreset& preset : presets) {
    const std::string heard = preset.audio == media::kOriginalAudio
                                  ? i18n::tr("Original")
                                  : chosen_language(i18n::tr("From the file"), preset.audio);
    audio = std::max(audio, panel::list_width(heard.c_str()));
    subtitles =
        std::max(subtitles, panel::list_width(chosen_language(i18n::tr("None"), preset.subtitles).c_str()));
  }
  const ImGuiStyle& style = ImGui::GetStyle();
  const float beside = panel::label_width(rank_title(0)) + 2.0F * ImGui::GetFrameHeight() +
                       4.0F * theme::unit() + 6.0F * style.CellPadding.x;
  const bool numbered = audio + subtitles + beside > ImGui::GetContentRegionAvail().x;
  ImGui::TableSetupColumn("##rank", ImGuiTableColumnFlags_WidthFixed);
  ImGui::TableSetupColumn("##audio", ImGuiTableColumnFlags_WidthStretch, audio);
  ImGui::TableSetupColumn("##subtitles", ImGuiTableColumnFlags_WidthStretch, subtitles);
  ImGui::TableSetupColumn("##order", ImGuiTableColumnFlags_WidthFixed);
  ImGui::TableNextRow();
  // Over the names, which a list without a frame writes away from the column's edge.
  const float over = theme::look().flat_lists ? style.FramePadding.x : 0.0F;
  const auto heading = [&](int column, const char* name) {
    ImGui::TableSetColumnIndex(column);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + over);
    note(name);
  };
  heading(1, i18n::tr("Audio"));
  heading(2, i18n::tr("Subtitles"));
  bool any = false;
  for (std::size_t rank = 0; rank < presets.size(); ++rank) {
    ImGui::PushID(static_cast<int>(rank));
    panel::note_row(rank_title(rank));
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(numbered ? std::to_string(rank + 1).c_str() : rank_title(rank));
    ImGui::TableSetColumnIndex(1);
    ImGui::SetNextItemWidth(-1.0F);
    bool changed = language_list("##audio", i18n::tr("From the file"), presets[rank].audio, true);
    panel::tip(
        i18n::tr("Audio language"),
        i18n::tr("Picked when a file opens: the first choice whose audio and subtitles are both in the "
                 "file. Change the current track from the bar."));
    ImGui::TableSetColumnIndex(2);
    ImGui::SetNextItemWidth(-1.0F);
    changed |= language_list("##subtitles", i18n::tr("None"), presets[rank].subtitles, false);
    panel::tip(i18n::tr("Subtitle language"),
               i18n::tr("Picked when a file opens. Change the current track from the bar."));
    ImGui::TableSetColumnIndex(3);
    changed |= move_arrows(presets, rank, filled);
    if (changed) version = LanguageVersion::Custom;
    any |= changed;
    ImGui::PopID();
  }
  ImGui::EndTable();
  if (any) kept = without_padding(std::move(presets));
}

bool can_move_choice(std::size_t rank, int step, std::size_t filled) {
  if (step < 0) return rank > 0 && rank < filled;
  return rank + 1 < filled;
}

std::vector<media::LanguagePreset> without_padding(std::vector<media::LanguagePreset> presets) {
  while (!presets.empty() && presets.back().audio.empty() && presets.back().subtitles.empty())
    presets.pop_back();
  return presets;
}

void languages_page(PlaySettings& d) {
  section(i18n::tr("Languages"));
  if (panel::begin_grid("##languages")) {
    simple_languages(d.own_language, d.language_version, d.language_presets);
    panel::end_grid();
  }
  panel::advanced_header();
  track_choices(d.language_presets, d.language_version);
}

}  // namespace kirari::app::play
