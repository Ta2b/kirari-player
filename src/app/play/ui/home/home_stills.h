// The images of the home screen: for each video to resume, the keyframe where it was left, and the same one
// blurred, behind Liquid Glass's and Breeze's pages. Read in the background when the home screen shows them,
// one file after the other (media/keyframe_preview.h): the page is drawn at once, its images come as they are
// read. A file that does not answer (unplugged disk, silent share) leaves its place empty; as in
// next_preview.h, a read that stays stuck is left to its fate.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "app/play/player/pumped_task.h"
#include "app/play/ui/recent_list.h"
#include "media/keyframe_preview.h"

struct ImTextureData;

namespace kirari::app::play {

// An image spread out until no detail is left, small: the GPU stretches it over the window. A little more
// saturated, as what a blurred glass lets through. Pure.
media::PreviewImage blurred_still(const media::PreviewImage& image);

class HomeStills {
 public:
  struct Still {
    ImTextureData* image = nullptr;
    ImTextureData* blurred = nullptr;
    float aspect = 16.0F / 9.0F;
  };

  HomeStills() = default;
  ~HomeStills();
  HomeStills(const HomeStills&) = delete;
  HomeStills& operator=(const HomeStills&) = delete;

  // The videos on the page: their images are read, those of the videos gone are dropped. Interface thread.
  void follow(std::span<const RecentRow> rows);
  // Null images as long as they are not read.
  Still of(const std::filesystem::path& file);
  // A video plays: nothing more is read, and the memory of the images comes back. Also before the ImGui
  // context goes.
  void close();

 private:
  struct Read {
    media::PreviewImage image;
    media::PreviewImage blurred;
  };
  using Wanted = std::vector<std::pair<std::filesystem::path, std::int64_t>>;
  struct Shared {
    std::mutex mutex;
    std::map<std::filesystem::path, Read> read;  // not yet taken by the interface thread
  };
  struct Shown {
    Shown();
    ~Shown();
    Shown(const Shown&) = delete;
    Shown& operator=(const Shown&) = delete;
    std::unique_ptr<ImTextureData> image;
    std::unique_ptr<ImTextureData> blurred;
    float aspect = 16.0F / 9.0F;
  };
  void stop_reading();

  Wanted wanted_;
  std::shared_ptr<Shared> shared_ = std::make_shared<Shared>();
  std::map<std::filesystem::path, std::unique_ptr<Shown>> shown_;
  std::jthread thread_;
  ExitFlag exited_;
};

}  // namespace kirari::app::play
