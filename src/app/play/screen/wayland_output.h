// The screen's connector ("DP-2") under Wayland: two screens of the same model carry the same name for SDL
// and the same EDID name, only the connector separates them. SDL reads wl_output's name event but does not
// give it: we bind our own wl_output, on our own connection, and find the screen's by its position in the
// compositor's space.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include <SDL3/SDL_video.h>

namespace kirari::app::play {

struct WaylandOutput {
  std::string name;  // "DP-2" (wl_output v4); empty if the compositor does not say
  int x = 0;         // wl_output.geometry: the position in the compositor's space
  int y = 0;
};

// The output at this position, if only one is there; empty otherwise. Pure.
std::string output_at(const std::vector<WaylandOutput>& outputs, int x, int y);

// SDL's name followed by the connector in parentheses ("LG ULTRAGEAR (DP-2)") under Wayland when it reads,
// SDL's name alone otherwise: pick_display thus finds the output without a name heuristic. Pure.
std::string with_connector(std::string_view sdl_name, std::string_view connector);

// The connector of screen display; empty outside Wayland or if it does not read. Kept per screen: an output's
// name does not change, only a new position reads it again. Any thread.
std::string wayland_connector(SDL_DisplayID display);

}  // namespace kirari::app::play
