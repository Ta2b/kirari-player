// Une texture d'ImGui carrée où l'on recopie une vignette (media/keyframe_preview.h) : celles de la barre
// (seek_previews.h) et l'aperçu de l'épisode suivant (next_preview.h). La vignette en occupe le coin haut
// gauche ; une vidéo plus haute que large est coupée en bas.
#pragma once

#include <memory>

#include "app/play/ui/controls_draw.h"
#include "media/keyframe_preview.h"

struct ImTextureData;

namespace kirari::app::play {

class PreviewTexture {
 public:
  explicit PreviewTexture(int side);
  ~PreviewTexture();
  PreviewTexture(const PreviewTexture&) = delete;
  PreviewTexture& operator=(const PreviewTexture&) = delete;

  // Recopie image si ce n'est pas déjà elle, et rend sa place dans la texture. Thread de l'interface.
  PreviewTile show(const std::shared_ptr<const media::PreviewImage>& image);
  // La texture inscrite auprès du contexte ImGui en cours ; à rendre avant lui.
  void release();

 private:
  void upload(const media::PreviewImage& image);

  int side_;
  std::unique_ptr<ImTextureData> texture_;
  std::shared_ptr<const media::PreviewImage> shown_;  // l'image montrée, gardée tant qu'elle l'est
};

}  // namespace kirari::app::play
