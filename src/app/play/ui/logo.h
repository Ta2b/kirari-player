// Le logo de Kirari (tools/release/linux/kirari.png, 256 × 256), embarqué octet pour octet et décodé par
// le décodeur PNG de FFmpeg, déjà lié pour la vidéo : aucune dépendance de plus. L'accueil le montre à côté
// du titre ; sans décodeur PNG, le titre reste seul.
#pragma once

#include <memory>
#include <optional>
#include <string_view>
#include <vector>

struct ImTextureData;
struct SDL_Window;

namespace kirari::app::play {

extern const std::string_view kLogoPng;

// Une image RGBA 8 bits, alpha droit, rangée ligne par ligne sans marge.
struct RgbaImage {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};

// Un PNG décodé en RGBA ; rien si FFmpeg n'a pas de décodeur PNG ou si l'image n'est pas en RGBA.
std::optional<RgbaImage> decode_png(std::string_view bytes);

// Le logo en icône de la fenêtre. Sous Wayland, sans lui, le bureau cherche l'icône dans la fiche .desktop de
// l'app_id, absente tant que le lecteur n'est pas inscrit (lancé depuis l'archive) : KDE montre alors son « W
// » par défaut. SDL la passe par xdg-toplevel-icon quand le compositeur le sait, par _NET_WM_ICON sous X11.
void set_window_icon(SDL_Window* window);

// La texture du logo pour le contexte ImGui en cours : inscrite auprès d'ImGui, que le backend envoie au GPU
// à la première image. Nul si le logo ne se décode pas.
class LogoTexture {
 public:
  LogoTexture();
  ~LogoTexture();
  LogoTexture(const LogoTexture&) = delete;
  LogoTexture& operator=(const LogoTexture&) = delete;
  ImTextureData* texture() const { return texture_.get(); }

 private:
  std::unique_ptr<ImTextureData> texture_;
};

}  // namespace kirari::app::play
