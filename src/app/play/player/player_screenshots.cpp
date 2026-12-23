// Screenshots during playback (player_screenshots.h).
#include "app/play/player/player_screenshots.h"

#include <string>

#include <SDL3/SDL_filesystem.h>

#include "app/play/export/screenshot_files.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

// The chosen folder (PlaySettings::screenshot_dir), otherwise Kirari in the system's Pictures folder
// (XDG_PICTURES_DIR, Windows's "Pictures") or, failing that, in the home folder.
std::filesystem::path screenshot_folder(const std::string& chosen) {
  if (!chosen.empty()) return core::path_from_utf8(chosen);
  if (const char* pictures = SDL_GetUserFolder(SDL_FOLDER_PICTURES))
    return core::path_from_utf8(pictures) / "Kirari";
  if (const char* home = SDL_GetUserFolder(SDL_FOLDER_HOME)) return core::path_from_utf8(home) / "Kirari";
  return {};
}

}  // namespace

void follow_screenshots(Player& p, Chain& chain) {
  const auto failed = [&chain](const Refusal& refusal) {
    log_channel("app")->warn("screenshot: {}", refusal.detail);
    chain.ui.controls().notify(i18n::ui_tr("Screenshot failed (see the log)"), host_now_us());
  };
  auto capture = chain.screen.take_capture();
  if (capture && !*capture) {
    failed(capture->error());
  } else if (capture) {
    // Two screenshots of the same instant (with and without subtitles) do not share a name while the first
    // is still being written.
    const std::filesystem::path file = screenshot_path(
        screenshot_folder(chain.running.screenshot_dir), p.options.file, chain.session.view().position_us,
        [&](const std::filesystem::path& path) { return p.screenshots.reserved(path); });
    if (file.empty()) {
      log_channel("app")->warn("screenshot: skipped, no free name left for this instant");
      chain.ui.controls().notify(i18n::ui_tr("Screenshot skipped: no free name left for this instant"),
                                 host_now_us());
    } else if (!p.screenshots.save(std::move(**capture), file)) {
      log_channel("app")->warn("screenshot: skipped, the previous ones are still being saved");
      chain.ui.controls().notify(i18n::ui_tr("Screenshot skipped: the previous ones are still being saved"),
                                 host_now_us());
    }
  }
  for (auto& done : p.screenshots.finished()) {
    if (done) {
      log_channel("app")->info("screenshot: {}", core::to_utf8(done->filename()));
      chain.ui.controls().notify(
          i18n::ui_tr_format("Screenshot saved in {}", core::to_utf8(done->parent_path().filename())),
          host_now_us());
    } else if (done.error().key == kNoFreeNameKey) {
      chain.ui.controls().notify(i18n::ui_tr("Screenshot skipped: no free name left for this instant"),
                                 host_now_us());
    } else {
      failed(done.error());
    }
  }
}

}  // namespace kirari::app::play
