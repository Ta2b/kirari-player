// Les captures d'écran pendant la lecture (player_screenshots.h).
#include "app/play/player/player_screenshots.h"

#include <string>

#include <SDL3/SDL_filesystem.h>

#include "app/play/export/screenshot_files.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// Le dossier choisi (PlaySettings::screenshot_dir), sinon Kirari dans le dossier Images du système
// (XDG_PICTURES_DIR, « Images » de Windows) ou, à défaut, dans le dossier personnel.
std::filesystem::path screenshot_folder(const std::string& chosen) {
  if (!chosen.empty()) return core::path_from_utf8(chosen);
  if (const char* pictures = SDL_GetUserFolder(SDL_FOLDER_PICTURES))
    return core::path_from_utf8(pictures) / "Kirari";
  if (const char* home = SDL_GetUserFolder(SDL_FOLDER_HOME)) return core::path_from_utf8(home) / "Kirari";
  return {};
}

}  // namespace

void follow_screenshots(Player& p, Chain& chain) {
  if (auto capture = chain.screen.take_capture()) {
    const std::filesystem::path file = screenshot_path(screenshot_folder(chain.running.screenshot_dir),
                                                       p.options.file, chain.session.view().position_us);
    if (!p.screenshots.save(std::move(*capture), file))
      chain.ui.controls().notify(i18n::ui_tr("Screenshot skipped: the previous ones are still being saved"),
                                 host_now_us());
  }
  for (auto& done : p.screenshots.finished()) {
    Controls& controls = chain.ui.controls();
    if (done) {
      log_channel("app")->info("capture d'écran : {}", core::to_utf8(done->filename()));
      controls.notify(
          i18n::ui_tr_format("Screenshot saved in {}", core::to_utf8(done->parent_path().filename())),
          host_now_us());
    } else {
      log_channel("app")->warn("capture d'écran : {}", done.error().detail);
      controls.notify(i18n::ui_tr("Screenshot failed (see the log)"), host_now_us());
    }
  }
}

}  // namespace kirari::app::play
