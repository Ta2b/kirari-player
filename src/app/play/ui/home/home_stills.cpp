// The images of the home screen (home_stills.h).
#include "app/play/ui/home/home_stills.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <ranges>
#include <utility>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/system/background_thread.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

// The width read, in pixels: the largest place an image takes, over a whole window at 100 %.
constexpr int kStillWidth = 1280;
constexpr int kBlurWidth = 96;

using Rgb = std::array<float, 3>;

struct Plane {
  int width = 0;
  int height = 0;
  std::vector<Rgb> pixels;
  Rgb& at(int x, int y) {
    return pixels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                  static_cast<std::size_t>(x)];
  }
};

// Each pixel the average of the block it covers.
Plane shrunk(const media::PreviewImage& image) {
  Plane out{.width = std::min(kBlurWidth, image.width)};
  out.height = std::clamp(image.height * out.width / std::max(image.width, 1), 1, image.height);
  out.pixels.resize(static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height));
  for (int y = 0; y < out.height; ++y) {
    const int top = y * image.height / out.height;
    const int bottom = std::max((y + 1) * image.height / out.height, top + 1);
    for (int x = 0; x < out.width; ++x) {
      const int left = x * image.width / out.width;
      const int right = std::max((x + 1) * image.width / out.width, left + 1);
      Rgb sum{};
      for (int v = top; v < bottom; ++v)
        for (int u = left; u < right; ++u)
          for (std::size_t c = 0; c < 3; ++c)
            sum[c] += static_cast<float>(
                image.rgba[(static_cast<std::size_t>(v) * static_cast<std::size_t>(image.width) +
                            static_cast<std::size_t>(u)) *
                               4U +
                           c]);
      const auto count = static_cast<float>((bottom - top) * (right - left));
      for (std::size_t c = 0; c < 3; ++c) out.at(x, y)[c] = sum[c] / count;
    }
  }
  return out;
}

// A box blur along one axis, the edges repeated: three in a row are close to a Gaussian.
Plane box(Plane& in, int radius, bool across) {
  Plane out{.width = in.width, .height = in.height, .pixels = std::vector<Rgb>(in.pixels.size())};
  const float share = 1.0F / static_cast<float>(2 * radius + 1);
  for (int y = 0; y < in.height; ++y)
    for (int x = 0; x < in.width; ++x) {
      Rgb& to = out.at(x, y);
      for (int k = -radius; k <= radius; ++k) {
        const Rgb& from = in.at(across ? std::clamp(x + k, 0, in.width - 1) : x,
                                across ? y : std::clamp(y + k, 0, in.height - 1));
        for (std::size_t c = 0; c < 3; ++c) to[c] += from[c] * share;
      }
    }
  return out;
}

std::unique_ptr<ImTextureData> texture_of(const media::PreviewImage& image) {
  auto texture = std::make_unique<ImTextureData>();
  texture->Create(ImTextureFormat_RGBA32, image.width, image.height);
  std::memcpy(texture->GetPixels(), image.rgba.data(), static_cast<std::size_t>(texture->GetSizeInBytes()));
  ImGui::RegisterUserTexture(texture.get());
  return texture;
}

}  // namespace

media::PreviewImage blurred_still(const media::PreviewImage& image) {
  constexpr int kRadius = 6;
  constexpr float kSaturation = 1.4F;
  Plane plane = shrunk(image);
  for (int pass = 0; pass < 3; ++pass) {
    plane = box(plane, kRadius, true);
    plane = box(plane, kRadius, false);
  }
  media::PreviewImage out{.width = plane.width, .height = plane.height, .pts_us = image.pts_us, .rgba = {}};
  out.rgba.reserve(plane.pixels.size() * 4U);
  for (const Rgb& pixel : plane.pixels) {
    const float grey = 0.2126F * pixel[0] + 0.7152F * pixel[1] + 0.0722F * pixel[2];
    for (const float value : pixel)
      out.rgba.push_back(
          static_cast<std::uint8_t>(std::clamp(grey + (value - grey) * kSaturation, 0.0F, 255.0F) + 0.499F));
    out.rgba.push_back(255);
  }
  return out;
}

HomeStills::Shown::Shown() = default;

HomeStills::Shown::~Shown() {
  if (ImGui::GetCurrentContext() == nullptr) return;
  for (const auto& texture : {std::cref(image), std::cref(blurred)})
    if (texture.get()) ImGui::UnregisterUserTexture(texture.get().get());
}

HomeStills::~HomeStills() {
  close();
}

void HomeStills::stop_reading() {
  stop_or_abandon("home stills", std::move(thread_), exited_.finished(), shared_);
}

void HomeStills::close() {
  if (wanted_.empty()) return;
  stop_reading();
  wanted_.clear();
  shown_.clear();
  shared_ = std::make_shared<Shared>();
}

void HomeStills::follow(std::span<const RecentRow> rows) {
  Wanted wanted;
  wanted.reserve(rows.size());
  for (const RecentRow& row : rows) wanted.emplace_back(row.file, row.position_us);
  if (wanted == wanted_) return;
  stop_reading();
  wanted_ = std::move(wanted);
  const auto kept = [&](const std::filesystem::path& file) {
    return std::ranges::contains(wanted_ | std::views::keys, file);
  };
  std::erase_if(shown_, [&](const auto& entry) { return !kept(entry.first); });
  Wanted missing;
  {
    const std::scoped_lock lock(shared_->mutex);
    for (const auto& entry : wanted_)
      if (!shown_.contains(entry.first) && !shared_->read.contains(entry.first)) missing.push_back(entry);
  }
  if (missing.empty()) return;
  exited_ = ExitFlag{};
  thread_ = background_thread("home stills", [shared = shared_, exited = exited_,
                                              files = std::move(missing)](const std::stop_token& stop) {
    const ExitFlag::Mark mark = exited.mark();
    for (const auto& [file, at_us] : files) {
      auto reader = media::KeyframePreview::open(file, kStillWidth, stop);
      if (stop.stop_requested()) return;
      if (!reader) {
        log_channel("app")->info("home image: {}", reader.error().detail);
        continue;
      }
      auto image = reader->at(at_us);
      if (stop.stop_requested()) return;
      if (!image) {
        log_channel("app")->info("home image: {}", image.error().detail);
        continue;
      }
      Read read{.image = std::move(*image), .blurred = {}};
      read.blurred = blurred_still(read.image);
      const std::scoped_lock lock(shared->mutex);
      shared->read.insert_or_assign(file, std::move(read));
    }
  });
}

HomeStills::Still HomeStills::of(const std::filesystem::path& file) {
  {
    const std::scoped_lock lock(shared_->mutex);
    if (const auto found = shared_->read.find(file); found != shared_->read.end()) {
      const Read& read = found->second;
      auto shown = std::make_unique<Shown>();
      shown->image = texture_of(read.image);
      shown->blurred = texture_of(read.blurred);
      shown->aspect = static_cast<float>(read.image.width) / static_cast<float>(read.image.height);
      shown_.insert_or_assign(file, std::move(shown));
      shared_->read.erase(found);
    }
  }
  const auto found = shown_.find(file);
  if (found == shown_.end()) return {};
  const Shown& shown = *found->second;
  return {.image = shown.image.get(), .blurred = shown.blurred.get(), .aspect = shown.aspect};
}

}  // namespace kirari::app::play
