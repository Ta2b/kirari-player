// Les captures d'écran écrites en fond (screenshot_saver.h).
#include "app/play/export/screenshot_saver.h"

#include <utility>

#include "core/thread_role.h"
#include "media/png_writer.h"

namespace kirari::app::play {

ScreenshotSaver::~ScreenshotSaver() {
  writers_.clear();  // une capture en cours d'écriture finit avant la fermeture
}

void ScreenshotSaver::save(ScreenCapture capture, std::filesystem::path file) {
  {
    const std::scoped_lock lock(mutex_);
    ++running_;
  }
  writers_.emplace_back([this, capture = std::move(capture), file = std::move(file)] {
    set_thread_role(ThreadRole::Background);
    auto written = media::write_png(file, capture.width, capture.height, capture.rgba);
    const std::scoped_lock lock(mutex_);
    if (written)
      done_.emplace_back(file);
    else
      done_.emplace_back(std::unexpected(written.error()));
    --running_;
  });
}

std::vector<std::expected<std::filesystem::path, Refusal>> ScreenshotSaver::finished() {
  std::vector<std::expected<std::filesystem::path, Refusal>> out;
  bool idle = false;
  {
    const std::scoped_lock lock(mutex_);
    out = std::exchange(done_, {});
    idle = running_ == 0;
  }
  if (idle) writers_.clear();  // tous finis : rejoints sans attendre
  return out;
}

}  // namespace kirari::app::play
