// Window brought to the front under Wayland: KWin and Mutter only give focus to a window that presents an
// activation token. The launch that forwards its files to the open player receives this token from its
// launcher (XDG_ACTIVATION_TOKEN, file manager, menu) and passes it on; the player uses it for its own
// surface through xdg_activation_v1.
#pragma once

#include <string_view>

struct SDL_Window;

namespace kirari::app::play {

// Activates the window with the token. False outside Wayland, without the protocol in the compositor, or
// without a token: the caller then keeps its fallback (SDL_RaiseWindow and the taskbar notification).
// Window's thread only.
bool wayland_activate(SDL_Window* window, std::string_view token);

}  // namespace kirari::app::play
