// The buttons of the playback bar (acts.h).
#include "app/play/ui/overlay/acts.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numbers>
#include <optional>
#include <string>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/overlay/picture_menu.h"
#include "app/play/ui/overlay/track_menu.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"
#include "core/keys.h"

namespace kirari::app::play::overlay {
namespace {

constexpr std::int64_t kStepUs = 10'000'000;

ImU32 tint(const Overlay& o, ImVec4 color, float alpha = 1.0F) {
  color.w *= o.pen.opacity * alpha;
  return ImGui::ColorConvertFloat4ToU32(color);
}

const char* id_of(Act act) {
  switch (act) {
    case Act::Play:
      return "##play";
    case Act::EpisodeBack:
      return "##episode_back";
    case Act::EpisodeNext:
      return "##episode_next";
    case Act::ChapterBack:
      return "##chapter_back";
    case Act::ChapterNext:
      return "##chapter_next";
    case Act::Back:
      return "##back";
    case Act::Forward:
      return "##forward";
    case Act::Mute:
      return "##mute";
    case Act::Subtitles:
      return "##subtitles";
    case Act::Audio:
      return "##audio";
    case Act::Settings:
      return "##settings";
    case Act::Fullscreen:
      return "##fullscreen";
    case Act::Chapters:
      return "##chapters";
    case Act::Picture:
      return "##picture";
    case Act::VolumeSlider:
    case Act::Chapter:
    case Act::Total:
    case Act::Clock:
      break;
  }
  return "##none";
}

void do_act(Overlay& o, Act act) {
  switch (act) {
    case Act::Play:
      o.actions.emplace_back(Command{cmd::TogglePause{}});
      return;
    case Act::EpisodeBack:
      o.actions.emplace_back(StepEpisode{.direction = -1, .restart_first = true});
      return;
    case Act::EpisodeNext:
      o.actions.emplace_back(StepEpisode{.direction = 1});
      return;
    case Act::ChapterBack:
      o.actions.emplace_back(StepChapter{.direction = -1});
      return;
    case Act::ChapterNext:
      o.actions.emplace_back(StepChapter{.direction = 1});
      return;
    case Act::Back:
      o.actions.emplace_back(Command{cmd::SeekRelative{.delta_us = -kStepUs}});
      return;
    case Act::Forward:
      o.actions.emplace_back(Command{cmd::SeekRelative{.delta_us = kStepUs}});
      return;
    case Act::Mute:
      o.actions.emplace_back(ToggleMute{});
      return;
    case Act::Subtitles:
      ImGui::OpenPopup(kSubtitleMenu);
      return;
    case Act::Audio:
      ImGui::OpenPopup(kAudioMenu);
      return;
    case Act::Settings:
      o.actions.emplace_back(ToggleSettings{});
      return;
    case Act::Fullscreen:
      o.actions.emplace_back(ToggleFullscreen{});
      return;
    case Act::Chapters:
      ImGui::OpenPopup(kChapterMenu);
      return;
    case Act::Picture:
      ImGui::OpenPopup(kPictureMenu);
      return;
    case Act::VolumeSlider:
    case Act::Chapter:
    case Act::Total:
    case Act::Clock:
      return;
  }
}

std::string tip_of(const Overlay& o, Act act) {
  switch (act) {
    case Act::Play:
      return pause_tooltip(o.view.paused);
    case Act::EpisodeBack:
      return i18n::tr("Start of the episode, then the previous one (Shift+N)");
    case Act::EpisodeNext:
      return i18n::tr_format("Next episode (N): {}", o.look.next_episode);
    case Act::ChapterBack:
      return i18n::tr("Previous chapter (Page Down)");
    case Act::ChapterNext:
      return i18n::tr("Next chapter (Page Up)");
    case Act::Back:
      return i18n::tr("Back 10 seconds");
    case Act::Forward:
      return i18n::tr("Forward 10 seconds");
    case Act::Mute:
      return o.controls.muted() ? i18n::tr("Unmute (m)") : i18n::tr("Mute (m)");
    case Act::Subtitles:
      return i18n::tr("Subtitles (j)");
    case Act::Audio:
      return i18n::tr("Audio track (a)");
    case Act::Fullscreen:
      return o.view.fullscreen ? i18n::tr("Exit fullscreen (f, Esc)") : i18n::tr("Fullscreen (f)");
    case Act::Chapters:
      return i18n::tr("Chapters");
    case Act::Picture:
      return i18n::tr("Picture enhancements");
    case Act::Settings:
    case Act::VolumeSlider:
    case Act::Chapter:
    case Act::Total:
    case Act::Clock:
      break;
  }
  return {};
}

bool silent(const Overlay& o) {
  return o.controls.muted() || o.controls.volume() <= 0.0F;
}

// The icons drawn as lines: Classic's, and those of a theme whose icon font did not load. Each one has its
// own way to answer the pointer.
void draw_line_icon(const Overlay& o, Act act, ImVec2 centre, float size, ButtonMotion& m) {
  const float swollen = size * m.swell();
  switch (act) {
    case Act::Play:
      return icons::icon_play_pause(o.pen, centre, swollen,
                                    o.controls.play_pause_shape(o.now_us, o.view.paused));
    case Act::EpisodeBack:
    case Act::EpisodeNext:
      return icons::icon_episode(o.pen, centre, swollen, act == Act::EpisodeNext ? 1 : -1);
    case Act::ChapterBack:
    case Act::ChapterNext:
    case Act::Back:
    case Act::Forward:
      return icons::icon_chevron(o.pen, centre, swollen,
                                 act == Act::ChapterNext || act == Act::Forward ? 1 : -1);
    case Act::Mute: {
      // The cross is drawn when muting, the waves spread on hover.
      const float muted = m.toggle.step(silent(o) ? 1.0F : 0.0F, ImGui::GetIO().DeltaTime, 320.0F, 0.7F);
      return icons::icon_volume(o.pen, centre, swollen, o.controls.volume(), muted, 1.5F * m.hover.value);
    }
    case Act::Subtitles:
      // Without swelling: snapped to the pixel, this logo changes proportions at each intermediate zoom size
      // and jittered from one pixel to the other on hover. The hover disc is enough to signal it.
      return icons::icon_subtitles(o.pen, centre, size, o.look.tracks.subtitle_selected.has_value());
    case Act::Audio:
      return icons::icon_audio_track(o.pen, centre, swollen);
    case Act::Settings:
      return icons::icon_gear(o.pen, centre, swollen, m.turn(o.now_us));
    case Act::Fullscreen:
      // The corners spread on hover, like YouTube's, and close in on press.
      return icons::icon_fullscreen(o.pen, centre, size, o.view.fullscreen,
                                    1.8F * m.hover.value - 2.6F * m.press.value);
    case Act::Chapters:
    case Act::Picture:  // Classic has neither
    case Act::VolumeSlider:
    case Act::Chapter:
    case Act::Total:
    case Act::Clock:
      return;
  }
}

Icon icon_of(const Overlay& o, Act act) {
  switch (act) {
    case Act::EpisodeBack:
      return Icon::Previous;
    case Act::EpisodeNext:
      return Icon::Next;
    case Act::ChapterBack:
      return Icon::Left;
    case Act::ChapterNext:
      return Icon::Right;
    case Act::Back:
      return Icon::Back;
    case Act::Forward:
      return Icon::Forward;
    case Act::Mute:
      return silent(o) ? Icon::Mute : Icon::Speaker;
    case Act::Subtitles:
      return Icon::Subtitles;
    case Act::Audio:
      return Icon::Audio;
    case Act::Fullscreen:
      return o.view.fullscreen ? Icon::LeaveFullscreen : Icon::Fullscreen;
    case Act::Settings:
      return Icon::Gear;
    case Act::Chapters:
      return Icon::List;
    case Act::Picture:
      return Icon::Enhance;
    case Act::Play:
    case Act::VolumeSlider:
    case Act::Chapter:
    case Act::Total:
    case Act::Clock:
      break;
  }
  return Icon::Play;
}

void draw_act_icon(const Overlay& o, Act act, ImVec2 centre, float size, ImVec4 ink, float grown,
                   ButtonMotion& m) {
  if (act == Act::Play && theme::has_icon(Icon::Play)) {
    // One gives way to the other while the first shrinks.
    const float pause = o.controls.play_pause_shape(o.now_us, o.view.paused);
    draw_icon(o.pen.list, Icon::Play, centre, size, tint(o, ink, 1.0F - pause),
              grown * (1.0F - 0.3F * pause));
    draw_icon(o.pen.list, Icon::Pause, centre, size, tint(o, ink, pause), grown * (0.7F + 0.3F * pause));
    return;
  }
  const Icon icon = icon_of(o, act);
  if (!theme::has_icon(icon)) return draw_line_icon(o, act, centre, size, m);
  draw_icon(o.pen.list, icon, centre, size, tint(o, ink), grown);
  // Salon's set has the arrow alone; the number stands in it as in the other sets.
  if (theme::current() == UiTheme::Salon && (act == Act::Back || act == Act::Forward)) {
    const TextLook ten{.size = 0.36F * size * grown / ImGui::GetFontSize(), .strong = true};
    draw_text(o, {centre.x - text_width("10", ten) * 0.5F, centre.y + size * 0.01F}, "10", ten, ink);
  }
}

// The indicator of an incomplete chain: an amber dot ringed with dark, readable on a bright image.
void warn_dot(const Overlay& o, ImVec2 c) {
  o.pen.list->AddCircleFilled(c, o.px(5.0F), icons::black(0.63F * o.pen.opacity));
  o.pen.list->AddCircleFilled(c, o.px(3.5F), tint(o, theme::rgb(0xFFC266)));
}

void draw_count(const Overlay& o, ImVec2 corner, std::size_t count) {
  if (count < 2) return;
  const std::string text = std::to_string(count);
  const TextLook look{.size = 0.62F, .strong = true};
  const float height = o.px(13.0F);
  const float width = std::max(text_width(text, look) + o.px(6.0F), height);
  const ImVec2 min{std::round(corner.x - width * 0.5F), std::round(corner.y - height * 0.5F)};
  o.pen.list->AddRectFilled(min, {min.x + width, min.y + height}, icons::white(o.pen.opacity), o.px(2.0F));
  draw_text(o, {min.x + (width - text_width(text, look)) * 0.5F, min.y + height * 0.5F}, text, look,
            theme::rgb(0x000000));
}

// The background of a button, at rest then lit.
void draw_face(const Overlay& o, ImVec2 min, ImVec2 max, const Face& face, float lit) {
  const float in = o.px(face.inset);
  min = {min.x + in, min.y + in};
  max = {max.x - in, max.y - in};
  const float round = std::min(o.px(face.round), std::min(max.x - min.x, max.y - min.y) * 0.5F);
  if (face.rest.w > 0.0F) o.pen.list->AddRectFilled(min, max, tint(o, face.rest), round);
  if (lit > 0.01F && face.lit.w > 0.0F) o.pen.list->AddRectFilled(min, max, tint(o, face.lit, lit), round);
  if (face.edge.w > 0.0F)
    o.pen.list->AddRect(min, max, tint(o, face.edge), round, ImDrawFlags_None, std::max(1.0F, o.pen.scale));
}

// A light disc that grows from the centre, a touch elastic; on press, it brightens.
void draw_disc(const Overlay& o, ImVec2 centre, float radius, const Face& face, const ButtonMotion& m) {
  const float lit = std::clamp(m.hover.value, 0.0F, 1.2F);
  const float alpha = std::min(lit, 1.0F) + 0.7F * std::clamp(m.press.value, 0.0F, 1.0F);
  if (alpha > 0.03F)
    o.pen.list->AddCircleFilled(centre, radius * (0.45F + 0.55F * lit), tint(o, face.lit, alpha));
}

// The cogwheel turns a quarter turn when the pointer enters (eight teeth: it comes back to its drawing), a
// full turn on click, each time on the momentum curve: a slow start, a strong acceleration, a damped arrival.
void turn_gear(ButtonMotion& m, std::int64_t now_us) {
  constexpr float kPi = std::numbers::pi_v<float>;
  if (m.clicked) {
    m.spin(2.0F * kPi, 900'000, now_us);
  } else if (m.entered) {
    m.spin(kPi / 2.0F, 650'000, now_us);
  }
}

}  // namespace

// The play/pause button's tooltip with the key actually bound in [keys]; the other tooltips name fixed keys
// (f, m, a, j, p, Page Up/Page Down).
std::string pause_tooltip(bool paused) {
  const std::optional<std::string> key = key_name(core::Action::TogglePause);
  if (!key) return std::string(paused ? i18n::tr("Play") : i18n::tr("Pause"));
  return paused ? i18n::tr_format("Play ({})", *key) : i18n::tr_format("Pause ({})", *key);
}

Acts available(const ControlsView& view, const UiLook& look) {
  Acts acts{Act::Play, Act::Mute, Act::Settings, Act::Fullscreen, Act::Total, Act::Clock, Act::VolumeSlider};
  if (!look.previous_episode.empty()) acts.add(Act::EpisodeBack);
  if (!look.next_episode.empty()) acts.add(Act::EpisodeNext);
  if (view.duration_us > 0) {
    acts.add(Act::Back);
    acts.add(Act::Forward);
  }
  if (!view.chapters.empty()) {
    acts.add(Act::ChapterBack);
    acts.add(Act::ChapterNext);
    acts.add(Act::Chapter);
    acts.add(Act::Chapters);
  }
  if (look.settings != nullptr && look.choices != nullptr) acts.add(Act::Picture);
  if (!look.tracks.audio.empty()) acts.add(Act::Audio);
  acts.add(Act::Subtitles);  // without a track too: its menu adds one
  return acts;
}

Acts fit(Acts wanted, float room, const std::function<float(const Acts&)>& width) {
  // Two that go together, or one alone.
  constexpr std::array<Acts, 10> kFirstHidden{{{Act::Chapter},
                                               {Act::Picture},
                                               {Act::VolumeSlider},
                                               {Act::Back, Act::Forward},
                                               {Act::ChapterBack, Act::ChapterNext, Act::Chapters},
                                               {Act::Total},
                                               {Act::EpisodeBack, Act::EpisodeNext},
                                               {Act::Mute},
                                               {Act::Audio},
                                               {Act::Subtitles}}};
  for (const Acts& group : kFirstHidden) {
    if (width(wanted) <= room) break;
    wanted.remove(group);
  }
  return wanted;
}

void act_button(Overlay& o, const Acts& shown, Act act, ImVec2 centre, const Face& face, float menu_bottom) {
  if (!shown.has(act)) return;
  const float height = o.px(face.size);
  const float width = o.px(face.width > 0.0F ? face.width : face.size);
  const ImVec2 min{centre.x - width * 0.5F, centre.y - height * 0.5F};
  const ImVec2 max{min.x + width, min.y + height};
  ImGui::SetCursorScreenPos(min);
  const bool pressed = ImGui::InvisibleButton(id_of(act), {width, height});
  ButtonMotion& m =
      o.controls.buttons().follow(ImGui::GetItemID(), ImGui::IsItemHovered(), ImGui::IsItemActive(), pressed,
                                  ImGui::GetIO().DeltaTime, o.now_us);
  if (m.clicked) do_act(o, act);
  if (act == Act::Settings && !theme::has_icon(Icon::Gear)) turn_gear(m, o.now_us);
  if (act == Act::Settings) {
    settings_tooltip(o.view.chain_note, o.pen.scale);
  } else {
    tooltip(tip_of(o, act));
  }
  const float lit = std::clamp(m.hover.value, 0.0F, 1.0F);
  if (face.disc) {
    draw_disc(o, centre, height * 0.5F - o.px(face.inset), face, m);
  } else {
    draw_face(o, min, max, face, lit);
  }
  const float icon = o.px(face.icon);
  draw_act_icon(o, act, centre, icon, theme::mix(face.ink, face.ink_lit, lit),
                1.0F + whole_growth(icon, face.grown) * m.hover.value - 0.10F * m.press.value, m);
  const TrackMenu& tracks = o.look.tracks;
  if (act == Act::Subtitles) {
    if (face.underline && tracks.subtitle_selected) {
      const float y = std::min(centre.y + icon * 0.5F + o.px(3.0F), max.y - o.px(3.0F));
      o.pen.list->AddRectFilled({centre.x - o.px(8.0F), y}, {centre.x + o.px(8.0F), y + o.px(3.0F)},
                                tint(o, theme::accent()), o.px(1.5F));
    }
    if (face.counts)
      draw_count(o, {centre.x + icon * 0.5F, centre.y - icon * 0.38F}, tracks.subtitles.size());
    subtitle_menu(o, max.x, menu_bottom);
  }
  if (act == Act::Audio) {
    if (face.counts) draw_count(o, {centre.x + icon * 0.5F, centre.y - icon * 0.38F}, tracks.audio.size());
    audio_menu(o, max.x, menu_bottom);
  }
  if (act == Act::Chapters) chapter_menu(o, min.x, menu_bottom);
  if (act == Act::Picture) picture_menu(o, max.x, menu_bottom);
  if (act == Act::Settings && !o.view.chain_note.empty())
    warn_dot(o, {centre.x + icon * 0.42F, centre.y - icon * 0.42F});
}

float picture_width(const Overlay& o, const Face& face, const PictureLook& look) {
  return o.px(2.0F * look.pad + face.icon + look.gap) +
         text_width(picture_text(o, look.whole), {.size = look.text, .strong = face.strong});
}

void picture_button(Overlay& o, const Acts& shown, ImVec2 left_middle, const Face& face,
                    const PictureLook& look, float menu_edge) {
  if (!shown.has(Act::Picture)) return;
  const float width = picture_width(o, face, look);
  const float height = o.px(face.size);
  const ImVec2 min{left_middle.x, left_middle.y - height * 0.5F};
  const ImVec2 max{min.x + width, min.y + height};
  ImGui::SetCursorScreenPos(min);
  const bool pressed = ImGui::InvisibleButton("##picture", {width, height});
  const ButtonMotion& m =
      o.controls.buttons().follow(ImGui::GetItemID(), ImGui::IsItemHovered(), ImGui::IsItemActive(), pressed,
                                  ImGui::GetIO().DeltaTime, o.now_us);
  if (m.clicked) ImGui::OpenPopup(kPictureMenu);
  tooltip(i18n::tr("Picture enhancements"));
  const float lit = ImGui::IsPopupOpen(kPictureMenu) ? 1.0F : std::clamp(m.hover.value, 0.0F, 1.0F);
  draw_face(o, min, max, face, lit);
  const ImVec4 ink = theme::mix(face.ink, face.ink_lit, lit);
  const float icon = o.px(face.icon);
  // An icon in the ink of the text follows it under the pointer.
  const bool own = look.icon.x != face.ink.x || look.icon.y != face.ink.y || look.icon.z != face.ink.z;
  draw_icon(o.pen.list, Icon::Enhance, {min.x + o.px(look.pad) + icon * 0.5F, left_middle.y}, icon,
            tint(o, own ? look.icon : ink), 1.0F + face.grown * m.hover.value);
  draw_text(o, {min.x + o.px(look.pad + look.gap) + icon, left_middle.y}, picture_text(o, look.whole),
            {.size = look.text, .strong = face.strong}, ink);
  picture_menu(o, max.x, menu_edge);
}

float chapter_width(const Overlay& o, const Face& face, float pad, float text_size) {
  const std::string title = chapter_title(o);
  if (title.empty()) return 0.0F;
  return std::min(text_width(title, {.size = text_size, .strong = face.strong}), o.px(200.0F)) + 2.0F * pad +
         (face.chevron ? o.px(18.0F) : 0.0F);
}

float chapter_button(Overlay& o, ImVec2 left_middle, float room, const Face& face, float pad, float text_size,
                     float menu_bottom) {
  const std::string title = chapter_title(o);
  const float sign = face.chevron ? o.px(18.0F) : 0.0F;
  // The cut measures with the interface's font at its size, to a few percent of what is drawn.
  const float text_room =
      std::min(room - 2.0F * pad - sign, o.px(200.0F)) + (face.strong ? o.px(8.0F) : 0.0F);
  const TextLook look{.size = text_size, .strong = face.strong};
  // A letter or two and "…" would say nothing.
  if (title.empty() || text_room < std::min(o.px(36.0F), text_width(title, look))) return 0.0F;
  // A pixel more: the room given is often the exact width of the text.
  const std::string text =
      ellipsize(title, (text_room * 1.05F + 1.0F) / (text_size * (face.strong ? 1.08F : 1.0F)));
  const float width = text_width(text, look) + 2.0F * pad + sign;
  const float height = o.px(face.size);
  const ImVec2 min{left_middle.x, left_middle.y - height * 0.5F};
  ImGui::SetCursorScreenPos(min);
  const bool pressed = ImGui::InvisibleButton("##chapter", {width, height});
  const ButtonMotion& m =
      o.controls.buttons().follow(ImGui::GetItemID(), ImGui::IsItemHovered(), ImGui::IsItemActive(), pressed,
                                  ImGui::GetIO().DeltaTime, o.now_us);
  if (m.clicked) ImGui::OpenPopup(kChapterMenu);
  tooltip(i18n::tr("Chapters"));
  const float lit = std::clamp(m.hover.value, 0.0F, 1.0F);
  draw_face(o, min, {min.x + width, min.y + height}, face, lit);
  const ImVec4 ink = theme::mix(face.ink, face.ink_lit, lit);
  draw_text(o, {min.x + pad, left_middle.y}, text, look, ink);
  if (sign > 0.0F)
    draw_icon(o.pen.list, Icon::Right, {min.x + width - pad - sign * 0.30F, left_middle.y}, o.px(14.0F),
              tint(o, ink, 0.8F));
  chapter_menu(o, min.x, menu_bottom);
  return width;
}

}  // namespace kirari::app::play::overlay
