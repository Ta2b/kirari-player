// The settings menu's tooltips, formatted in the manner of Dolphin: the setting's name in bold, a sentence,
// the speed and the quality impact on their lines, the recommendation in blue, and in amber what the change
// requires (reload the video, restart the player).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace kirari::app::play::panel {

struct Explained;  // panel_state.h

// What a setting requires to apply: nothing (live), reopen the video at the same place, or restart the player
// (settings.h: ChangeCost). The panel's footer says it the same way for all of them.
enum class Apply : std::uint8_t { Live, Reload, Restart };

// A tooltip's text split along its markers ("Speed:", "Vitesse :"…), in the interface's language: the
// description first, then the recognised fields, in screen order.
struct TipParts {
  std::string text;         // the description, without the fields
  std::string speed;        // "about −3 %"
  std::string quality;      // "minor gain"
  std::string recommended;  // "enabled"
  std::string after;        // what follows the recommendation ("RIFE only.")
};
TipParts split_tip(std::string_view text);

// The last item's tooltip, after a short delay, even when greyed: placed under the item (above at the bottom
// of the screen), with an arrow towards it, it does not follow the mouse and stays as long as the item is
// hovered. title: the setting's name (empty: untitled). body goes through split_tip. unavailable: why the
// item is greyed, said in the tooltip rather than as a note under it.
void tip(const char* title, std::string_view body, Apply apply = Apply::Live,
         std::string_view unavailable = {});

// A choice of a list, explained in the list's tooltip: its name in bold, then what it does and costs.
struct ChoiceLine {
  std::string_view name;
  std::string_view text;
};
// A list's tooltip: like tip, with each choice on its lines, after the description.
void tip(const char* title, std::string_view body, Apply apply, std::string_view unavailable,
         std::span<const ChoiceLine> choices);
// What the pane beside the settings says of the last one pointed at, where the theme has one (panel_state.h).
void write_explained(const Explained& kept);
// Without a title or a marker: a single sentence (notes, choice of a list).
void tip(const char* body);
inline void tip(const std::string& body) {
  tip(body.c_str());
}

}  // namespace kirari::app::play::panel
