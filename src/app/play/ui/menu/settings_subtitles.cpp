// The Subtitles page (settings_subtitles.h).
#include "app/play/ui/menu/settings_subtitles.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <tuple>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/color_field.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "subs/subtitle_style.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

namespace {

// --- Placement ---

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

void size_and_position(PlaySettings& d) {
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
  panel::slider(
      i18n::tr("Position"), d.subtitle_position, 0, limits::kSubtitlePosition.lo,
      limits::kSubtitlePosition.hi,
      d.subtitle_position == 0 ? std::string("0 %") : std::format("{:+d} %", d.subtitle_position),
      {.body = i18n::tr("Moves the dialogue at the bottom of the picture, in percent of its height. "
                        "Lower stops at the edge of the picture. Lines the file places elsewhere, "
                        "like signs, do not move. Recommended: 0 %, the place the file gives.")},
      i18n::tr("Lower"), i18n::tr("Higher"));
}

// True as long as the slider is held.
bool delay_slider(PlaySettings& d) {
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
  return held;
}

// --- Style ---

constexpr std::array<std::uint32_t, 7> kTextColors{0xFFFFFF, 0xFFF3B0, 0xFFE100, 0x8EE8FF,
                                                   0x9CF29C, 0xFFB3D1, 0xBFBFBF};
constexpr std::array<std::uint32_t, 7> kOutlineColors{0x000000, 0x3A3A3A, 0x101A40, 0x0B3318,
                                                      0x401020, 0x5A2E00, 0xFFFFFF};

// Which tracks take the style, first: on a styled track, the rest of the box changes nothing without it.
void style_target(PlaySettings& d, bool styled) {
  const std::array<panel::Option<bool>, 2> targets{{
      {false, i18n::tr("Plain text"),
       i18n::tr("SRT, WebVTT and other tracks that come without a look of their own.")},
      {true, i18n::tr("All dialogue"),
       i18n::tr("The dialogue of styled (ASS) tracks too: font, colours, outline and shadow. Their sizes, "
                "italics and signs stay as their author made them.")},
  }};
  panel::choice(i18n::tr("Apply to"), d.subtitle_style.on_styled, false, std::span(targets),
                {.body = i18n::tr("The subtitles that take the style below. Recommended: plain text, which "
                                  "keeps the work of fansub authors.")});
  if (styled && !d.subtitle_style.on_styled)
    note(
        i18n::tr("This track is styled (ASS) and keeps its own look. Choose \"All dialogue\" to change it."));
}

void text_look(subs::SubtitleStyle& style, const subs::SubtitleStyle& usual, FontPicker& fonts) {
  font_field(i18n::tr("Font"), style.font, subs::kDefaultSubtitleFamily, fonts);
  panel::tip(i18n::tr("Font"),
             i18n::tr("Any font installed on this computer. Letters it lacks come from another one. "
                      "Recommended: Gandhi Sans, easy to read in subtitles and "
                      "shipped with the player."));
  panel::check(
      i18n::tr("Bold"), style.bold, usual.bold,
      {.body = i18n::tr("Heavier letters, easier to read on a moving picture. Styled (ASS) lines keep "
                        "their own weight. Recommended: on.")});
  color_field(i18n::tr("Text colour"), style.text_color, usual.text_color, kTextColors,
              {.body = i18n::tr("Colour of the letters. Words the file colours itself keep their colour. "
                                "Recommended: white.")});
}

void edge_look(subs::SubtitleStyle& style, const subs::SubtitleStyle& usual) {
  const std::array<panel::Option<bool>, 2> looks{{
      {false, i18n::tr("Outline"), i18n::tr("Outlined letters with a shadow, as on streaming sites.")},
      {true, i18n::tr("Box"), i18n::tr("Letters on a dark band: easier to read on bright, busy pictures.")},
  }};
  panel::choice(i18n::tr("Text style"), style.box, usual.box, std::span(looks),
                {.body = i18n::tr("What sets the letters apart from the picture. Recommended: outline.")});
  const std::string_view boxed =
      panel::unless(!style.box, i18n::tr("The box replaces the outline and the shadow."));
  color_field(
      i18n::tr("Outline colour"), style.outline_color, usual.outline_color, kOutlineColors,
      {.body = i18n::tr("Colour of the line around the letters. Recommended: black."), .unavailable = boxed});
  panel::slider(
      i18n::tr("Outline width"), style.outline, usual.outline, limits::kSubtitleEdge.lo,
      limits::kSubtitleEdge.hi, std::format("{} %", style.outline),
      {.body = i18n::tr("Width of the line around the letters. 0 %: no outline. Recommended: 100 %."),
       .unavailable = boxed});
  panel::slider(i18n::tr("Shadow"), style.shadow, usual.shadow, limits::kSubtitleEdge.lo,
                limits::kSubtitleEdge.hi, std::format("{} %", style.shadow),
                {.body = i18n::tr("How far the shadow falls from the letters. 0 %: no shadow. Recommended: "
                                  "100 %."),
                 .unavailable = boxed});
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

bool subtitles_page(PlaySettings& d, const SubtitlesPlaying& playing, SubtitleSyncNote& sync,
                    FontPicker& fonts) {
  if (!panel::begin_boxes()) return false;
  panel::next_box();
  section(i18n::tr("Placement"));
  size_and_position(d);
  const bool held = delay_slider(d);
  subtitle_sync(playing.video, playing.subtitles, sync);
  panel::note_row(i18n::tr("Reset the placement"));
  if (panel::group_reset(i18n::tr("Reset the placement"),
                         i18n::tr(panel::rows_open() ? "Defaults##placement" : "Reset the placement"))) {
    d.subtitle_scale = panel::defaults().subtitle_scale;
    d.subtitle_position = 0;
    d.subtitle_delay_ms = 0;
  }
  panel::next_box();
  section(i18n::tr("Style"));
  const subs::SubtitleStyle usual;
  style_target(d, playing.styled);
  text_look(d.subtitle_style, usual, fonts);
  edge_look(d.subtitle_style, usual);
  panel::note_row(i18n::tr("Reset the style"));
  if (panel::group_reset(i18n::tr("Reset the style"),
                         i18n::tr(panel::rows_open() ? "Defaults##style" : "Reset the style")))
    d.subtitle_style = usual;
  panel::end_boxes();
  return held;
}

}  // namespace kirari::app::play
