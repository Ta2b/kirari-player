// The Languages tab and the assistant's language choice (settings_languages.h).
#include "app/play/ui/menu/settings_languages.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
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

// Aligning on the audio, under the delay it sets (take_sync).
void subtitle_sync(const std::filesystem::path& video, const std::filesystem::path& subtitles,
                   SubtitleSyncNote& sync) {
  const bool running = sync.job.running();
  ImGui::BeginDisabled(subtitles.empty() || video.empty() || running);
  if (panel::button(running ? i18n::tr("Syncing to the audio…") : i18n::tr("Sync to the audio"))) {
    sync.file = subtitles;
    sync.text.clear();
    sync.job.start(video, subtitles);
  }
  ImGui::EndDisabled();
  panel::tip(i18n::tr("Sync to the audio"),
             i18n::tr("Listens to the whole episode and sets the delay where the subtitle lines meet the "
                      "speech, like ffsubsync. For a subtitle file next to the video or dropped on it. Takes "
                      "up to a minute, the disk left to the video; closing the menu stops it. A constant "
                      "shift only: subtitles made for "
                      "another frame rate stay off."));
  if (subtitles.empty())
    note(i18n::tr("Sync to the audio: pick a subtitle file next to the video, or drop one on it."));
  else if (!sync.text.empty())
    note(sync.text);
}

}  // namespace

void take_sync(PlaySettings& d, const std::filesystem::path& subtitles, SubtitleSyncNote& sync) {
  if (sync.file != subtitles) {
    sync.job.cancel();
    std::ignore = sync.job.finished();  // found for the previous ones, not taken yet
    sync.file = subtitles;
    sync.text.clear();
  }
  const auto done = sync.job.finished();
  if (!done) return;
  if (*done) {
    d.subtitle_delay_ms = std::clamp(static_cast<int>((*done)->offset_us / 1000), limits::kSubtitleDelayMs.lo,
                                     limits::kSubtitleDelayMs.hi);
    sync.text = i18n::tr_format("Delay set to {} ms from the speech. Undo puts the previous one back.",
                                d.subtitle_delay_ms);
    panel::state().changed_label = french_spaces(i18n::tr("Delay"));
  } else {
    sync.text = i18n::tr("These subtitles and the speech don't match clearly: the delay is unchanged.");
  }
}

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

bool languages_page(PlaySettings& d, const std::filesystem::path& video,
                    const std::filesystem::path& subtitles, SubtitleSyncNote& sync) {
  // Languages and subtitles side by side.
  if (!panel::begin_boxes()) return false;
  panel::next_box();
  section(i18n::tr("Languages"));
  simple_languages(d.own_language, d.language_version, d.language_presets);
  panel::next_box();
  section(i18n::tr("Subtitles"));
  int percent = static_cast<int>(std::lround(d.subtitle_scale * 100.0F));
  const std::string size_id = panel::left(i18n::tr("Size"));
  {
    const panel::BoldIf bold(d.subtitle_scale != panel::defaults().subtitle_scale);
    if (panel::slider_int(size_id.c_str(), &percent, static_cast<int>(limits::kSubtitleScale.lo * 100.0F),
                          static_cast<int>(limits::kSubtitleScale.hi * 100.0F), std::format("{} %", percent)))
      d.subtitle_scale = static_cast<float>(percent) / 100.0F;
  }
  panel::live_preview();
  panel::reset_on_right_click(d.subtitle_scale, panel::defaults().subtitle_scale);
  panel::tip(i18n::tr("Size"), i18n::tr("Scales all subtitle text. Recommended: 100 %."));
  const std::string delay_id = panel::left(i18n::tr("Delay"));
  {
    const panel::BoldIf bold(d.subtitle_delay_ms != 0);
    panel::slider_int(delay_id.c_str(), &d.subtitle_delay_ms, limits::kSubtitleDelaySlider.lo,
                      limits::kSubtitleDelaySlider.hi, std::format("{} ms", d.subtitle_delay_ms),
                      ImGuiSliderFlags_None);
  }
  const bool held = ImGui::IsItemActive();
  panel::live_preview();
  panel::reset_on_right_click(d.subtitle_delay_ms, 0);
  d.subtitle_delay_ms =
      std::clamp(d.subtitle_delay_ms, limits::kSubtitleDelayMs.lo, limits::kSubtitleDelayMs.hi);
  static_assert(limits::kSubtitleDelayMs.hi == 30'000, "the tooltip text says ±30,000 ms");
  panel::tip(
      i18n::tr("Delay"),
      i18n::tr("Shifts the subtitles in time when they come too early or too late. Positive: subtitles "
               "later. Keys z and x: 100 ms. Ctrl+click to type a value (up to ±30,000 ms). This session "
               "only. Recommended: 0 ms."));
  subtitle_sync(video, subtitles, sync);
  const std::array<panel::Option<bool>, 2> looks{{
      {false, i18n::tr("Outline"), i18n::tr("White text with a black outline, as on streaming sites.")},
      {true, i18n::tr("Box"),
       i18n::tr("White text on a dark band: easier to read on bright, busy pictures.")},
  }};
  panel::choice(i18n::tr("Text style"), d.subtitle_box, false, std::span(looks),
                {.body = i18n::tr("For SRT files and plain text tracks; styled (ASS) subtitles keep their "
                                  "own look. Recommended: outline."),
                 .apply = panel::Apply::Reload});
  if (panel::button(i18n::tr("Reset size and delay"))) {
    d.subtitle_scale = 1.0F;
    d.subtitle_delay_ms = 0;
  }
  panel::end_boxes();
  panel::advanced_header();
  track_choices(d.language_presets, d.language_version);
  return held;
}

}  // namespace kirari::app::play
