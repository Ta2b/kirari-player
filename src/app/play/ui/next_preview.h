// L'image de la carte « Épisode suivant » : une image clé du prochain épisode, prise juste après son
// opening pour ne rien divulgâcher (sa fin connue par theme_cache.h, la comparaison d'épisodes l'ayant
// gardée pour les deux), sinon à kFallbackShare de sa durée. Lue en fond dès que l'épisode suivant est connu,
// par un décodeur logiciel d'un thread (media/keyframe_preview.h) : une seule image, quelques ms.
#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "app/play/ui/controls_draw.h"
#include "app/play/ui/preview_texture.h"
#include "media/keyframe_preview.h"

namespace kirari::app::play {

class NextPreview {
 public:
  static constexpr int kWidth = 320;
  static constexpr double kFallbackShare = 0.1;
  static constexpr std::int64_t kAfterOpeningUs = 3'000'000;

  NextPreview() : texture_(kWidth) {}
  ~NextPreview();
  NextPreview(const NextPreview&) = delete;
  NextPreview& operator=(const NextPreview&) = delete;

  // L'épisode suivant (rien : pas d'aperçu) ; store : themes.tsv. Le même fichier garde son image.
  void set(std::optional<std::filesystem::path> next, std::filesystem::path store);
  // L'image est arrivée depuis le dernier appel : l'interface se recompose pour la montrer.
  bool take_fresh();
  // L'image, si elle est prête. Thread de l'interface.
  std::optional<PreviewTile> tile();
  void release_texture() { texture_.release(); }

 private:
  void run(const std::stop_token& stop, const std::filesystem::path& next,
           const std::filesystem::path& store);

  std::mutex mutex_;
  std::optional<std::filesystem::path> next_;
  std::shared_ptr<const media::PreviewImage> image_;
  bool fresh_ = false;
  std::jthread thread_;
  PreviewTexture texture_;
};

}  // namespace kirari::app::play
