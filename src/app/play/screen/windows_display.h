// La configuration d'affichage de Windows (QueryDisplayConfig, DisplayConfigGetDeviceInfo), partagée par les
// faits de l'écran (host_facts.cpp) et la bascule du HDR (windows_hdr.cpp). Windows seul.
#pragma once

#if defined(_WIN32)
#include <optional>
#include <vector>
#include <windows.h>

#include <SDL3/SDL_video.h>

namespace kirari::app::play {

// Ce chemin mène-t-il à l'écran de ce nom GDI ? Sans nom, tout chemin convient.
bool path_on(const DISPLAYCONFIG_PATH_INFO& path, const wchar_t* device);

// Les chemins d'affichage actifs de Windows et leurs modes : la seule énumération (QueryDisplayConfig) du
// lecteur. La configuration peut changer entre la demande des tailles et la lecture (écran branché, HDR
// basculé) : Windows répond alors ERROR_INSUFFICIENT_BUFFER, et la lecture se refait, trois fois au plus.
struct ActivePaths {
  std::vector<DISPLAYCONFIG_PATH_INFO> paths;
  std::vector<DISPLAYCONFIG_MODE_INFO> modes;
};
std::optional<ActivePaths> active_paths();

// Les faits de couleur avancée (HDR) de la cible d'un chemin, ou rien si Windows ne les dit pas.
std::optional<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO> advanced_color(const DISPLAYCONFIG_PATH_INFO& path);

// L'écran de la fenêtre (P3.57) : son moniteur et son nom GDI (« \\.\DISPLAY2 »), pour ne lire que son
// chemin dans la configuration d'affichage, pas le premier ni le plus lumineux.
struct WindowMonitor {
  HMONITOR handle = nullptr;
  MONITORINFOEXW info{};
};
std::optional<WindowMonitor> window_monitor(SDL_Window* window);

}  // namespace kirari::app::play
#endif
