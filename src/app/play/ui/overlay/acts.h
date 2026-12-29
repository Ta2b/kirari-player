// What the playback bar does, as buttons: each theme places the same ones, with its icons and its shapes. An
// act names its icon, its tooltip with its key, and what it asks of the player.
#pragma once

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>

#include <imgui.h>

#include "app/play/ui/overlay/overlay.h"

namespace kirari::app::play::overlay {

enum class Act : std::uint8_t {
  Play,
  EpisodeBack,
  EpisodeNext,
  ChapterBack,
  ChapterNext,
  Back,     // ten seconds
  Forward,  // the same
  Mute,
  Subtitles,
  Audio,
  Settings,
  Fullscreen,
  Chapters,  // the list of the chapters, as an icon
  Picture,   // the menu of the picture enhancements
  // Pieces that are not buttons, for fit().
  VolumeSlider,
  Chapter,  // the current chapter's title, which opens the list of the chapters
  Total,    // the duration, after the position
  Clock,    // the position: Classic alone gives it up, in the narrowest windows
};

// A set of acts.
class Acts {
 public:
  constexpr Acts() = default;
  constexpr Acts(std::initializer_list<Act> acts) {
    for (const Act act : acts) bits_ |= bit(act);
  }
  constexpr bool has(Act act) const { return (bits_ & bit(act)) != 0; }
  constexpr void remove(Acts acts) { bits_ &= ~acts.bits_; }
  constexpr void add(Act act) { bits_ |= bit(act); }
  constexpr Acts operator&(Acts other) const {
    Acts both;
    both.bits_ = bits_ & other.bits_;
    return both;
  }
  // How many of these it has.
  constexpr int count(std::initializer_list<Act> of) const {
    int found = 0;
    for (const Act act : of) found += static_cast<int>(has(act));
    return found;
  }
  constexpr bool operator==(const Acts&) const = default;

 private:
  static constexpr std::uint32_t bit(Act act) { return std::uint32_t{1} << static_cast<unsigned>(act); }
  std::uint32_t bits_ = 0;
};

// What is of use on this video: no chapter button without chapters, no track button without tracks.
Acts available(const ControlsView& view, const UiLook& look);

// What fits in `room`, from what the theme wants: the first to go is what takes the most room or is reached
// otherwise (the chapter's name, the slider by the wheel, ten seconds and chapters by keys), the last what
// only one key does. Play, settings and full screen always stay. width: what these acts take.
Acts fit(Acts wanted, float room, const std::function<float(const Acts&)>& width);

// "Pause (Space)", with the key the user bound.
std::string pause_tooltip(bool paused);

// How a theme draws a button, in points.
struct Face {
  float size = 40.0F;  // of the place that takes the mouse; its height
  float width = 0.0F;  // 0: size
  float icon = 24.0F;
  float round = 20.0F;  // of its background
  float inset = 0.0F;   // from the place to the background
  ImVec4 rest;          // the background at rest; transparent: none
  ImVec4 edge;          // its outline
  ImVec4 lit;           // laid over it on hover
  ImVec4 ink{1.0F, 1.0F, 1.0F, 1.0F};
  ImVec4 ink_lit{1.0F, 1.0F, 1.0F, 1.0F};
  float grown = 0.06F;     // the icon on hover
  bool underline = false;  // an accent mark under the subtitles when they are on
  bool disc = false;       // the background grows from the centre under the pointer, and lights up on press
  bool counts = false;     // the number of tracks beside the icon
  bool chevron = false;    // after the text of a chapter
  bool strong = false;     // the weight of a text
};
// The button, centred; its menu opens above menu_bottom. Nothing when the act is not in `shown`.
void act_button(Overlay& o, const Acts& shown, Act act, ImVec2 centre, const Face& face,
                float menu_bottom = 0.0F);

// "4K · 144 fps" beside the icon of the picture enhancements, as a button that opens their menu.
struct PictureLook {
  bool whole = false;  // the video's own size before what the chain makes of it
  float pad = 12.0F;   // on both sides
  float gap = 8.0F;    // from the icon to the text
  float text = 1.0F;   // × the font
  ImVec4 icon{1.0F, 1.0F, 1.0F, 1.0F};
};
float picture_width(const Overlay& o, const Face& face, const PictureLook& look);
void picture_button(Overlay& o, const Acts& shown, ImVec2 left_middle, const Face& face,
                    const PictureLook& look, float menu_edge);

// The current chapter's title as a button that opens the list of the chapters. Its text starts at left +
// `pad`; draws its background as the face says. Returns the width it took, 0 when there is no title.
float chapter_button(Overlay& o, ImVec2 left_middle, float room, const Face& face, float pad, float text_size,
                     float menu_bottom);
// The width it would take at most.
float chapter_width(const Overlay& o, const Face& face, float pad, float text_size);

}  // namespace kirari::app::play::overlay
