// Les captures d'écran écrites en fond : l'image relue de la carte (PlaceboScreen::take_capture) est encodée
// en PNG (media/png_writer.h) par un seul fil, quelques centaines de ms en 4K, pendant que la lecture
// continue ; le lecteur lit le résultat au tour suivant pour le dire à l'écran. Une image 4K pèse 33 Mo : au
// plus kPending attendent ou s'écrivent, une capture de plus est laissée.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <expected>
#include <filesystem>
#include <mutex>
#include <stop_token>
#include <thread>
#include <vector>

#include "app/play/screen/placebo_screen.h"
#include "core/types.h"

namespace kirari::app::play {

class ScreenshotSaver {
 public:
  static constexpr std::size_t kPending = 2;

  ScreenshotSaver() = default;
  ~ScreenshotSaver();  // les captures en attente s'écrivent avant la fermeture
  ScreenshotSaver(const ScreenshotSaver&) = delete;
  ScreenshotSaver& operator=(const ScreenshotSaver&) = delete;

  // Faux : kPending captures attendent déjà, celle-ci est laissée.
  bool save(ScreenCapture capture, std::filesystem::path file);
  // Les captures finies depuis le dernier appel : le fichier écrit, ou pourquoi il ne l'est pas.
  std::vector<std::expected<std::filesystem::path, Refusal>> finished();

 private:
  struct Job {
    ScreenCapture capture;
    std::filesystem::path file;
  };
  void run(const std::stop_token& stop);

  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::deque<Job> queue_;
  bool writing_ = false;
  std::vector<std::expected<std::filesystem::path, Refusal>> done_;
  std::jthread thread_;  // lancé à la première capture
};

}  // namespace kirari::app::play
