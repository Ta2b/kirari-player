// Les captures d'écran écrites en fond (lot 5) : l'image relue de la carte (PlaceboScreen::take_capture) est
// encodée en PNG (media/png_writer.h) sur un thread à part, quelques centaines de ms en 4K, pendant que la
// lecture continue ; le lecteur lit le résultat au tour suivant pour le dire à l'écran.
#pragma once

#include <expected>
#include <filesystem>
#include <list>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "app/play/screen/placebo_screen.h"
#include "core/types.h"

namespace kirari::app::play {

class ScreenshotSaver {
 public:
  ScreenshotSaver() = default;
  ~ScreenshotSaver();
  ScreenshotSaver(const ScreenshotSaver&) = delete;
  ScreenshotSaver& operator=(const ScreenshotSaver&) = delete;

  void save(ScreenCapture capture, std::filesystem::path file);
  // Les captures finies depuis le dernier appel : le fichier écrit, ou pourquoi il ne l'est pas.
  std::vector<std::expected<std::filesystem::path, Refusal>> finished();

 private:
  std::mutex mutex_;
  std::vector<std::expected<std::filesystem::path, Refusal>> done_;
  std::list<std::jthread> writers_;  // une capture par thread ; les finis sont rejoints par finished
  std::size_t running_ = 0;
};

}  // namespace kirari::app::play
