// Vignettes au survol de la barre (seek_previews.h).
#include "app/play/ui/seek_previews.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include <imgui.h>
#include <imgui_internal.h>

#include "core/log.h"

namespace kirari::app::play {

SeekPreviews::SeekPreviews() = default;

SeekPreviews::~SeekPreviews() {
  if (thread_.joinable()) {
    thread_.request_stop();
    wake_.notify_all();
    thread_.join();
  }
  release_texture();
}

void SeekPreviews::set_file(std::filesystem::path file) {
  const std::scoped_lock lock(mutex_);
  if (file == file_) return;
  file_ = std::move(file);
  ++generation_;
  cache_.clear();
  wanted_.reset();
  failed_ = false;
  fresh_ = false;
}

bool SeekPreviews::take_fresh() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(fresh_, false);
}

bool SeekPreviews::usable() const {
  const std::scoped_lock lock(mutex_);
  return !failed_ && !file_.empty();
}

// --- Thread de fond ---

void SeekPreviews::run(const std::stop_token& stop) {
  std::optional<media::KeyframePreview> reader;
  std::uint64_t opened = 0;
  while (true) {
    std::unique_lock lock(mutex_);
    wake_.wait(lock, stop, [&] { return wanted_.has_value() && !failed_; });
    if (stop.stop_requested()) return;
    const std::int64_t slice = *wanted_;
    const std::uint64_t generation = generation_;
    const std::filesystem::path file = file_;
    lock.unlock();

    if (!reader || opened != generation) {
      reader.reset();
      auto made = media::KeyframePreview::open(file, kWidth);
      if (!made) {
        log_channel("app")->info("vignettes de la barre : {}", made.error().detail);
        const std::scoped_lock failed(mutex_);
        if (generation_ == generation) failed_ = true;
        continue;
      }
      reader = std::move(*made);
      opened = generation;
    }
    // Le milieu de la tranche : l'image clé qui le précède tombe le plus souvent dedans.
    auto image = reader->at(slice * kSliceUs + kSliceUs / 2);
    const std::scoped_lock done(mutex_);
    if (generation_ != generation) continue;
    if (wanted_ == slice) wanted_.reset();
    if (cache_.size() >= kCached) {  // la plus éloignée de la tranche demandée s'en va
      const auto far = std::ranges::max_element(
          cache_, {}, [&](const auto& entry) { return std::abs(entry.first - slice); });
      cache_.erase(far);
    }
    // Une image illisible reste notée (nulle) : elle n'est pas redemandée à chaque image de l'interface.
    cache_[slice] = image ? std::make_shared<const media::PreviewImage>(std::move(*image)) : nullptr;
    fresh_ = image.has_value();
  }
}

// --- Côté interface ---

void SeekPreviews::follow_playback(std::int64_t late_frames, std::int64_t now_us) {
  if (late_frames_ >= 0 && late_frames > late_frames_) {
    if (now_us >= hold_until_us_)
      log_channel("app")->info("vignettes de la barre : en pause, la lecture peine");
    hold_until_us_ = now_us + kHoldUs;
  }
  late_frames_ = late_frames;
  holding_ = now_us < hold_until_us_;
}

std::optional<PreviewTile> SeekPreviews::tile(std::int64_t at_us) {
  const std::int64_t slice = std::max<std::int64_t>(at_us, 0) / kSliceUs;
  std::shared_ptr<const media::PreviewImage> found;
  {
    const std::scoped_lock lock(mutex_);
    if (failed_ || file_.empty()) return std::nullopt;
    if (const auto it = cache_.find(slice); it != cache_.end() && it->second) {
      found = it->second;
    } else {
      if (it == cache_.end() && !holding_) wanted_ = slice;
      // En attendant : la plus proche déjà lue.
      std::int64_t best = -1;
      for (const auto& [at, image] : cache_)
        if (image && (best < 0 || std::abs(at - slice) < best)) {
          best = std::abs(at - slice);
          found = image;
        }
    }
  }
  if (!thread_.joinable() && !holding_)
    thread_ = std::jthread([this](const std::stop_token& stop) { run(stop); });
  wake_.notify_one();
  if (!found) return std::nullopt;
  if (found.get() != shown_) {
    show(*found);
    held_ = found;
    shown_ = found.get();
  }
  const float side = static_cast<float>(kWidth);
  const float height = static_cast<float>(std::min(found->height, kWidth));
  return PreviewTile{.texture = texture_.get(),
                     .u1 = static_cast<float>(found->width) / side,
                     .v1 = height / side,
                     .width = static_cast<float>(found->width),
                     .height = height};
}

// Une texture carrée de kWidth de côté, réécrite à chaque vignette : la vignette en occupe le coin haut
// gauche (une vidéo plus haute que large est coupée en bas).
void SeekPreviews::show(const media::PreviewImage& image) {
  const bool created = texture_ == nullptr;
  if (created) {
    texture_ = std::make_unique<ImTextureData>();
    texture_->Create(ImTextureFormat_RGBA32, kWidth, kWidth);
  }
  const int rows = std::min(image.height, kWidth);
  const auto row_bytes = static_cast<std::size_t>(std::min(image.width, kWidth)) * 4U;
  for (int y = 0; y < rows; ++y)
    std::memcpy(texture_->GetPixelsAt(0, y),
                image.rgba.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width) * 4U,
                row_bytes);
  if (created) {
    ImGui::RegisterUserTexture(texture_.get());
    return;
  }
  if (texture_->Status != ImTextureStatus_OK) return;  // création pas encore faite : elle enverra tout
  const ImTextureRect all{0, 0, static_cast<unsigned short>(kWidth), static_cast<unsigned short>(kWidth)};
  texture_->Updates.push_back(all);
  texture_->UpdateRect = all;
  texture_->SetStatus(ImTextureStatus_WantUpdates);
}

void SeekPreviews::release_texture() {
  if (texture_ && ImGui::GetCurrentContext() != nullptr) ImGui::UnregisterUserTexture(texture_.get());
  texture_.reset();
  shown_ = nullptr;
  held_.reset();
}

}  // namespace kirari::app::play
