// Le HDR de Windows le temps de la lecture (lot 7 du chantier interface) : une option, coupée par défaut,
// allume « Utiliser le HDR » sur le seul écran de la fenêtre quand une vidéo commence, puis le rend tel qu'il
// était : à la fermeture du lecteur, quand la fenêtre passe sur un autre écran, quand l'option ou la sortie
// HDR sont coupées, et au lancement suivant après un plantage (le fichier windows-hdr.txt du dossier des
// réglages garde l'écran allumé tant qu'il n'est pas rendu). Demande lue sur r/OLED_Gaming : un bureau laissé
// en HDR use la dalle. Ailleurs que sous Windows, rien ne bascule.
//
// API : DisplayConfigSetDeviceInfo avec DISPLAYCONFIG_DEVICE_INFO_SET_HDR_STATE (16) depuis Windows 11 24H2,
// qui distingue le HDR de la couleur avancée (ACM) ; sinon DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE
// (10), comme Kodi (xbmc PR 26096).
#pragma once

#include <filesystem>
#include <optional>
#include <string>

#include <SDL3/SDL_video.h>

namespace kirari::app::play {

// L'écran de la fenêtre selon Windows : son chemin de moniteur (stable d'un démarrage à l'autre), s'il sait
// le HDR et s'il l'a.
struct HdrScreen {
  std::string monitor;
  bool supported = false;
  bool active = false;
};

// Ce qu'il faut faire, la règle seule (testée hors Windows). switched : l'écran que le lecteur a allumé.
enum class HdrMove : std::uint8_t {
  None,
  TurnOn,   // allumer l'écran de la fenêtre
  Restore,  // éteindre celui que le lecteur avait allumé
  Swap,     // les deux : la fenêtre a changé d'écran
};
HdrMove hdr_move(bool wanted, const std::optional<std::string>& switched,
                 const std::optional<HdrScreen>& here);

// Le fichier qui garde l'écran allumé tant qu'il n'est pas rendu.
std::filesystem::path hdr_marker(const std::filesystem::path& settings_dir);

class WindowsHdr {
 public:
  WindowsHdr() = default;
  WindowsHdr(const WindowsHdr&) = delete;
  WindowsHdr& operator=(const WindowsHdr&) = delete;
  ~WindowsHdr() { restore(); }

  // wanted : l'option est cochée et la sortie HDR n'est pas désactivée. Fait le pas que dit hdr_move ; à
  // n'appeler qu'au changement (de wanted ou d'écran) : la configuration d'affichage coûte des millisecondes.
  void follow(SDL_Window* window, bool wanted, const std::filesystem::path& settings_dir);
  // Rend l'écran allumé par le lecteur, s'il y en a un.
  void restore();

 private:
  std::optional<std::string> switched_;
  std::filesystem::path marker_;
};

// Au lancement : un écran que le lecteur d'avant a allumé sans le rendre (plantage) est rendu, et le fichier
// retiré.
void restore_left_hdr(const std::filesystem::path& settings_dir);

}  // namespace kirari::app::play
