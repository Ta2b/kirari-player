// Kirari's logo (tools/release/linux/kirari.png, 256 × 256), embedded byte for byte and decoded by FFmpeg's
// PNG decoder, already linked for the video: no extra dependency. The home screen shows it next to the title;
// without a PNG decoder, the title stays alone.
#pragma once

#include <memory>
#include <optional>
#include <string_view>
#include <vector>

struct ImTextureData;
struct SDL_Window;

namespace kirari::app::play {

extern const std::string_view kLogoPng;

// An 8-bit RGBA image, straight alpha, stored row by row without padding.
struct RgbaImage {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};

// A PNG decoded into RGBA; nothing if FFmpeg has no PNG decoder or if the image is not in RGBA.
std::optional<RgbaImage> decode_png(std::string_view bytes);

// The logo as the window's icon. Under Wayland, without it, the desktop looks for the icon in the app_id's
// .desktop entry, missing as long as the player is not registered (launched from the archive): KDE then shows
// its default "W". SDL passes it through xdg-toplevel-icon when the compositor supports it, through
// _NET_WM_ICON under X11.
void set_window_icon(SDL_Window* window);

// The logo's texture for the current ImGui context: registered with ImGui, which the backend sends to the GPU
// at the first frame. Null if the logo does not decode.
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
