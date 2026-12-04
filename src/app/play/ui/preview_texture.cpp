// La texture d'une vignette (preview_texture.h).
#include "app/play/ui/preview_texture.h"

#include <algorithm>
#include <cstring>

#include <imgui.h>
#include <imgui_internal.h>

namespace kirari::app::play {

PreviewTexture::PreviewTexture(int side) : side_(side) {}

PreviewTexture::~PreviewTexture() {
  release();
}

PreviewTile PreviewTexture::show(const std::shared_ptr<const media::PreviewImage>& image) {
  if (image != shown_) {
    upload(*image);
    shown_ = image;
  }
  const auto side = static_cast<float>(side_);
  const auto width = static_cast<float>(std::min(image->width, side_));
  const auto height = static_cast<float>(std::min(image->height, side_));
  return PreviewTile{
      .texture = texture_.get(), .u1 = width / side, .v1 = height / side, .width = width, .height = height};
}

// Réécrite à chaque vignette : une seule texture, quelle que soit la vignette montrée.
void PreviewTexture::upload(const media::PreviewImage& image) {
  const bool created = texture_ == nullptr;
  if (created) {
    texture_ = std::make_unique<ImTextureData>();
    texture_->Create(ImTextureFormat_RGBA32, side_, side_);
  }
  const int rows = std::min(image.height, side_);
  const auto row_bytes = static_cast<std::size_t>(std::min(image.width, side_)) * 4U;
  for (int y = 0; y < rows; ++y)
    std::memcpy(texture_->GetPixelsAt(0, y),
                image.rgba.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width) * 4U,
                row_bytes);
  if (created) {
    ImGui::RegisterUserTexture(texture_.get());
    return;
  }
  if (texture_->Status != ImTextureStatus_OK) return;  // création pas encore faite : elle enverra tout
  const ImTextureRect all{0, 0, static_cast<unsigned short>(side_), static_cast<unsigned short>(side_)};
  texture_->Updates.push_back(all);
  texture_->UpdateRect = all;
  texture_->SetStatus(ImTextureStatus_WantUpdates);
}

void PreviewTexture::release() {
  if (texture_ && ImGui::GetCurrentContext() != nullptr) ImGui::UnregisterUserTexture(texture_.get());
  texture_.reset();
  shown_.reset();
}

}  // namespace kirari::app::play
