// The Languages tab and the assistant's language choice (settings_languages.h).
#include "app/play/ui/menu/settings_languages.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/session/tracks.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/field_room.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"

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
// no empty value), the original marked by the file if `original`, otherwise one of the menu's languages. True
// when the choice changes.
bool language_combo(const char* label, const char* none_label, std::string& tag, bool original) {
  std::string current = tag.empty() && none_label != nullptr ? none_label : language_label(tag);
  if (!panel::group_open()) {
    const float arrow_and_margins = ImGui::GetFrameHeight() + (2.0F * ImGui::GetStyle().FramePadding.x);
    current = ellipsize(std::move(current), ImGui::CalcItemWidth() - arrow_and_margins);
  }
  if (!panel::combo(label, current.c_str())) return false;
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

const char* version_label(LanguageVersion version) {
  switch (version) {
    case LanguageVersion::Original:
      return i18n::tr("Original version, subtitled");
    case LanguageVersion::Dubbed:
      return i18n::tr("Dubbed in my language");
    case LanguageVersion::Custom:
      return i18n::tr("Custom (Advanced)");
  }
  return "";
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
  const FieldRoom room({i18n::tr("My language"), i18n::tr("I prefer")});
  const std::string& own_default = panel::defaults().own_language;
  bool own_changed = false;
  {
    const panel::BoldIf bold(own != own_default);
    own_changed = language_combo(i18n::tr("My language"), nullptr, own, false);
  }
  own_changed = panel::reset_on_right_click(own, own_default) || own_changed;
  panel::tip(
      i18n::tr("My language"),
      i18n::tr("The language of your subtitles, or of the dub. Recommended: the default, which is the system "
               "language if the list has it, otherwise English."));
  LanguageVersion picked = version;
  constexpr LanguageVersion kDefaultVersion = LanguageVersion::Original;
  if (panel::combo(i18n::tr("I prefer"), version_label(version), version != kDefaultVersion)) {
    for (const LanguageVersion choice : {LanguageVersion::Original, LanguageVersion::Dubbed}) {
      if (panel::option(version_label(choice), choice == version)) picked = choice;
    }
    ImGui::EndCombo();
  }
  panel::reset_on_right_click(picked, kDefaultVersion);
  panel::tip(
      i18n::tr("I prefer"),
      i18n::tr("Original version: the audio the file marks as original, else Japanese, else Chinese, "
               "with subtitles in your language, else Japanese with English subtitles, else your dub.\n"
               "Dubbed: your language without subtitles, else the original version.\n"
               "Recommended: original version."));
  if (picked != version || (own_changed && version != LanguageVersion::Custom)) {
    version = picked;
    presets = language_presets_for(own, version);
  }
  if (version == LanguageVersion::Custom)
    note(
        i18n::tr("Tracks chosen one by one in Advanced. Pick a version to go back to the automatic choice."));
}

void track_choices(std::vector<media::LanguagePreset>& kept, LanguageVersion& version) {
  // The five choices shown, even when the file keeps fewer: the kept list only changes on a choice, otherwise
  // opening the page would count as a change ("Undo" would light up).
  std::vector<media::LanguagePreset> presets = kept;
  presets.resize(limits::kLanguagePresets);
  const std::size_t filled = std::min(kept.size(), presets.size());
  bool any = false;
  // The five choices in boxes two by two.
  if (!panel::begin_boxes()) return;
  for (std::size_t rank = 0; rank < presets.size(); ++rank) {
    ImGui::PushID(static_cast<int>(rank));
    panel::next_box();
    section(rank_title(rank));
    const ImVec2 rule_min = ImGui::GetItemRectMin();  // without boxes (the assistant), the title's rule
    const ImVec2 rule_max = ImGui::GetItemRectMax();
    const bool boxed = panel::group_open();
    const FieldRoom room({i18n::tr("Audio language"), i18n::tr("Subtitle language")});
    bool changed =
        language_combo(i18n::tr("Audio language"), i18n::tr("From the file"), presets[rank].audio, true);
    panel::tip(
        i18n::tr("Audio language"),
        i18n::tr("Picked when a file opens: the first choice whose audio and subtitles are both in the "
                 "file. Change the current track from the bar."));
    changed |=
        language_combo(i18n::tr("Subtitle language"), i18n::tr("None"), presets[rank].subtitles, false);
    panel::tip(i18n::tr("Subtitle language"),
               i18n::tr("Picked when a file opens. Change the current track from the bar."));
    panel::end_group();  // the section's box opens its own child window: it closes before PopID
    // Reordering without entering everything again: two arrows placed on the box's top rule, on the right, as
    // its title is on the left, or at the end of the title's line without boxes; they take no line.
    const float side = ImGui::GetFrameHeight() * 0.8F;
    const ImGuiStyle& style = ImGui::GetStyle();
    const ImVec2 box_min = ImGui::GetItemRectMin();
    const ImVec2 box_max = ImGui::GetItemRectMax();
    const ImVec2 after = ImGui::GetCursorScreenPos();
    const float both = (2.0F * side) + style.ItemSpacing.x;
    const float title_y = rule_min.y - style.ItemSpacing.y - (ImGui::GetFontSize() * 0.5F);
    ImGui::SetCursorScreenPos(
        boxed ? ImVec2(box_max.x - both - (10.0F * side / 16.0F), box_min.y - (side * 0.5F))
              : ImVec2(rule_max.x - both, title_y - (side * 0.5F)));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {0.0F, 0.0F});
    ImGui::BeginDisabled(!can_move_choice(rank, -1, filled));
    if (ImGui::ArrowButtonEx("##up", ImGuiDir_Up, {side, side})) {
      std::swap(presets[rank], presets[rank - 1]);
      changed = true;
    }
    panel::tip(i18n::tr("Move up"), i18n::tr("Tries this choice before the one above it."));
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!can_move_choice(rank, 1, filled));
    if (ImGui::ArrowButtonEx("##down", ImGuiDir_Down, {side, side})) {
      std::swap(presets[rank], presets[rank + 1]);
      changed = true;
    }
    panel::tip(i18n::tr("Move down"), i18n::tr("Tries this choice after the one below it."));
    ImGui::EndDisabled();
    ImGui::PopStyleVar();
    // The cursor goes back under the box or the fields, as if the arrows were not there.
    ImGui::SetCursorScreenPos({after.x, box_max.y});
    ImGui::Dummy({0.0F, 0.0F});
    if (changed) version = LanguageVersion::Custom;
    any |= changed;
    ImGui::PopID();
  }
  panel::end_boxes();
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
  if (!panel::begin_boxes()) return;
  panel::next_box();
  section(i18n::tr("Languages"));
  simple_languages(d.own_language, d.language_version, d.language_presets);
  panel::end_boxes();
  panel::advanced_header();
  track_choices(d.language_presets, d.language_version);
}

}  // namespace kirari::app::play
