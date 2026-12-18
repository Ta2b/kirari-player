// A square ImGui texture into which a thumbnail is copied (media/keyframe_preview.h): those of the bar
// (seek_previews.h) and the next episode's preview (next_preview.h). The thumbnail occupies its top left
// corner; a video taller than wide is cut at the bottom.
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

  // Copies image if it is not already there, and returns its place in the texture. Interface thread.
  PreviewTile show(const std::shared_ptr<const media::PreviewImage>& image);
  // The texture registered with the current ImGui context; to be released before it.
  void release();

 private:
  void upload(const media::PreviewImage& image);

  int side_;
  std::unique_ptr<ImTextureData> texture_;
  std::shared_ptr<const media::PreviewImage> shown_;  // the shown image, kept as long as it is
};

}  // namespace kirari::app::play
