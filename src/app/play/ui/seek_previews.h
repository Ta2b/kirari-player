// Les vignettes au survol de la barre de lecture (réglage « Previews on the progress bar », coupé par
// défaut) : un thread de fond lit l'image clé de l'instant survolé (media/keyframe_preview.h) pendant que la
// lecture continue, et les garde par tranches de 2 s ; l'interface montre la plus proche déjà prête, comme
// YouTube, sans jamais attendre le décodage. Rien ne tourne tant que la barre n'est pas survolée.
//
// Coût : un démultiplexeur et un décodeur logiciel de plus, une image par vignette (quelques ms en 1080p
// H.264 sur un cœur), au plus kCached vignettes de 224 px (moins de 10 Mo).
#pragma once

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "app/play/ui/controls_draw.h"
#include "media/keyframe_preview.h"

struct ImTextureData;

namespace kirari::app::play {

class SeekPreviews final : public BarPreviews {
 public:
  static constexpr int kWidth = 224;  // pixels d'une vignette ; la texture est carrée, de ce côté
  static constexpr std::int64_t kSliceUs = 2'000'000;
  static constexpr std::size_t kCached = 160;
  static constexpr std::int64_t kHoldUs = 5'000'000;

  SeekPreviews();
  ~SeekPreviews() override;
  SeekPreviews(const SeekPreviews&) = delete;
  SeekPreviews& operator=(const SeekPreviews&) = delete;

  // La vidéo en cours ; les vignettes d'avant sont oubliées. Le fichier ne s'ouvre qu'au premier survol.
  void set_file(std::filesystem::path file);
  // Une vignette est arrivée depuis le dernier appel : l'interface se recompose pour la montrer.
  bool take_fresh();
  // Le réglage coupé ou la vidéo sans vignette (HDR, illisible) : nul pour UiLook::previews.
  bool usable() const;

  std::optional<PreviewTile> tile(std::int64_t at_us) override;
  // Le compte des images sautées de la lecture (ControlsView::late_frames) : s'il monte, plus aucune
  // vignette ne se décode pendant kHoldUs, celles déjà lues restent montrées.
  void follow_playback(std::int64_t late_frames, std::int64_t now_us);

  // La texture inscrite auprès du contexte ImGui en cours ; à rendre avant lui.
  void release_texture();

 private:
  void run(const std::stop_token& stop);
  void show(const media::PreviewImage& image);

  mutable std::mutex mutex_;
  std::condition_variable_any wake_;
  std::filesystem::path file_;
  std::uint64_t generation_ = 0;        // change avec le fichier : une vignette d'avant est jetée
  std::optional<std::int64_t> wanted_;  // tranche demandée, pas encore prête
  std::map<std::int64_t, std::shared_ptr<const media::PreviewImage>> cache_;  // par tranche
  bool failed_ = false;  // la vidéo ne donne pas de vignette
  bool fresh_ = false;
  std::jthread thread_;  // lancé au premier survol

  // Thread de l'interface seulement.
  std::int64_t late_frames_ = -1;  // -1 : pas encore relevé
  std::int64_t hold_until_us_ = 0;
  bool holding_ = false;
  std::unique_ptr<ImTextureData> texture_;
  const media::PreviewImage* shown_ = nullptr;
  std::shared_ptr<const media::PreviewImage> held_;  // l'image montrée, gardée même hors du cache
};

}  // namespace kirari::app::play
