// Les entrées d'essai de --keys ; le contrat est dans scripted_input.h.
#include "app/play/session/scripted_input.h"

#include <charconv>
#include <deque>
#include <string>
#include <system_error>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_keyboard.h>

#include "app/play/live/chain.h"
#include "core/charconv.h"
#include "core/log.h"
#include "export/encoder_choice.h"
#include "prepare/utf8.h"

namespace kirari::app::play {

// « mouse=XxY » ou « click=XxY » de --keys : la souris passe (et clique) à ce point de la
// fenêtre (fractions de sa taille).
std::optional<std::pair<float, float>> mouse_point(std::string_view text) {
  if (!text.starts_with("mouse=") && !text.starts_with("click=")) return std::nullopt;
  text.remove_prefix(6);
  const std::size_t cross = text.find('x');
  if (cross == std::string_view::npos) return std::nullopt;
  float x = 0.0F;
  float y = 0.0F;
  const std::string_view xs = text.substr(0, cross);
  const std::string_view ys = text.substr(cross + 1);
  if (core::from_chars(xs.data(), xs.data() + xs.size(), x).ec != std::errc{} ||
      core::from_chars(ys.data(), ys.data() + ys.size(), y).ec != std::errc{})
    return std::nullopt;
  return std::pair{x, y};
}

// « wheel=N » : N crans vers le haut (négatif : vers le bas) ; « hwheel=N » : vers la droite (négatif : vers
// la gauche), comme un pavé tactile. Là où est la souris.
void push_wheel(const std::string& name, SDL_Window* window) {
  const bool across = name.starts_with("hwheel=");
  int notches = 0;
  const std::string_view text = std::string_view(name).substr(across ? 7 : 6);
  if (core::from_chars(text.data(), text.data() + text.size(), notches).ec != std::errc{}) return;
  float x = 0.0F;
  float y = 0.0F;
  SDL_GetMouseState(&x, &y);
  SDL_Event wheel{};
  wheel.type = SDL_EVENT_MOUSE_WHEEL;
  wheel.wheel.windowID = SDL_GetWindowID(window);
  (across ? wheel.wheel.x : wheel.wheel.y) = static_cast<float>(notches);
  wheel.wheel.mouse_x = x;
  wheel.wheel.mouse_y = y;
  log_channel("app")->info("--keys : molette {} {}", across ? "horizontale" : "verticale", notches);
  SDL_PushEvent(&wheel);
}

// Touche pressée d'office (--keys) : un événement SDL de plus dans la file, comme le clavier.
// « mouse=XxY » déplace la souris (la barre de lecture paraît), « click=XxY » y clique, « wheel=N » et
// « hwheel=N » tournent la molette (push_wheel) : les pages du menu se parcourent ainsi.
void press(const std::string& name, SDL_Window* window) {
  if (name.starts_with("drop=")) {           // un fichier glissé sur la fenêtre
    static std::deque<std::string> dropped;  // SDL garde le pointeur jusqu'à la lecture de l'événement
    dropped.push_back(name.substr(5));
    SDL_Event drop{};
    drop.type = SDL_EVENT_DROP_FILE;
    drop.drop.windowID = SDL_GetWindowID(window);
    drop.drop.data = dropped.back().c_str();
    log_channel("app")->info("--keys : fichier glissé {}", dropped.back());
    SDL_PushEvent(&drop);
    return;
  }
  if (name.starts_with("size=")) {  // la fenêtre redimensionnée, en pixels de fenêtre (banc de l'interface)
    const std::string_view text = std::string_view(name).substr(5);
    const std::size_t cross = text.find('x');
    int w = 0;
    int h = 0;
    const std::string_view ws = text.substr(0, cross);
    const std::string_view hs = cross == std::string_view::npos ? std::string_view() : text.substr(cross + 1);
    if (cross == std::string_view::npos ||
        core::from_chars(ws.data(), ws.data() + ws.size(), w).ec != std::errc{} ||
        core::from_chars(hs.data(), hs.data() + hs.size(), h).ec != std::errc{} || w <= 0 || h <= 0) {
      log_channel("app")->warn("--keys : taille illisible « {} »", name);
      return;
    }
    log_channel("app")->info("--keys : fenêtre en {}x{}", w, h);
    SDL_SetWindowSize(window, w, h);
    return;
  }
  if (name.starts_with("wheel=") || name.starts_with("hwheel=")) {
    push_wheel(name, window);
    return;
  }
  if (const auto point = mouse_point(name)) {
    int w = 0;
    int h = 0;
    SDL_GetWindowSize(window, &w, &h);
    SDL_Event motion{};
    motion.type = SDL_EVENT_MOUSE_MOTION;
    motion.motion.windowID = SDL_GetWindowID(window);
    motion.motion.x = point->first * static_cast<float>(w);
    motion.motion.y = point->second * static_cast<float>(h);
    log_channel("app")->info("--keys : souris en {:.0f}, {:.0f}", motion.motion.x, motion.motion.y);
    SDL_PushEvent(&motion);
    if (name.starts_with("click=")) {
      for (const bool down : {true, false}) {
        SDL_Event button{};
        button.type = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
        button.button.windowID = motion.motion.windowID;
        button.button.button = SDL_BUTTON_LEFT;
        button.button.down = down;
        button.button.clicks = 1;
        button.button.x = motion.motion.x;
        button.button.y = motion.motion.y;
        SDL_PushEvent(&button);
      }
    }
    return;
  }
  SDL_Event event{};
  event.type = SDL_EVENT_KEY_DOWN;
  event.key.windowID = SDL_GetWindowID(window);
  std::string_view key = name;
  if (key.starts_with("ctrl+")) {  // « ctrl+2 » : Ctrl tenu
    event.key.mod = SDL_KMOD_LCTRL;
    key.remove_prefix(5);
  }
  event.key.key = SDL_GetKeyFromName(std::string(key).c_str());
  event.key.down = true;
  if (event.key.key == SDLK_UNKNOWN) {
    log_channel("app")->warn("--keys : touche inconnue « {} »", name);
    return;
  }
  log_channel("app")->info("--keys : {}", name);
  SDL_PushEvent(&event);
  // La touche relâchée suit : sans elle, l'assistant au clavier (A25-14) la verrait tenue et la répéterait.
  event.type = SDL_EVENT_KEY_UP;
  event.key.down = false;
  SDL_PushEvent(&event);
}

std::optional<ExportJob> scripted_export(std::string_view name, const PlaySettings& running,
                                         const media::TrackInfo& video, const std::filesystem::path& source) {
  // « export-lossless » : FFV1 sans perte, encodé par le processeur (les bancs de qualité, une machine sans
  // encodeur matériel).
  const bool lossless = name == "export-lossless" || name.starts_with("export-lossless=");
  const std::string_view key = lossless ? std::string_view("export-lossless") : std::string_view("export");
  if (name != key && !name.starts_with(std::string(key) + "=")) return std::nullopt;
  ExportJob job{.chain = running};
  if (lossless) job.codec = exporter::Codec::Lossless;
  const ExportSize size = export_size(chain_output(job.chain, video.width, video.height),
                                      {.width = video.width, .height = video.height}, job.height);
  const Factor factor = export_factor(job.chain, fps_of(video.frame_rate));
  job.output = name.size() > key.size() + 1
                   ? prepare::path_from_utf8(name.substr(key.size() + 1))
                   : default_export_path(source, size, export_rate(video.frame_rate, factor));
  log_channel("app")->info("--keys : export vers {}", prepare::utf8_path(job.output.filename()));
  return job;
}

}  // namespace kirari::app::play
