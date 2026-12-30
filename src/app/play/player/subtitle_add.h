// Subtitles added from the bar's menu while a video plays: the system's dialog, or a web address downloaded
// off the window's thread. The file then takes the path of one dropped on the window (take_drop). It lasts as
// long as the video, chain reopenings included: an answer that comes after another video opened is lost.
#pragma once

#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>

#include <SDL3/SDL_video.h>

#include "app/play/player/pumped_task.h"
#include "app/play/ui/file_pick.h"
#include "core/types.h"

namespace kirari::app::play {

class SubtitleAdd {
 public:
  using File = std::expected<std::filesystem::path, Refusal>;
  using Download =
      std::function<File(const std::string& url, const std::filesystem::path& dir, const std::stop_token&)>;

  SubtitleAdd();
  explicit SubtitleAdd(Download download) : download_(std::move(download)) {}  // for the tests
  ~SubtitleAdd();
  SubtitleAdd(const SubtitleAdd&) = delete;
  SubtitleAdd& operator=(const SubtitleAdd&) = delete;

  // Opens the dialog in the folder of the video; nothing if it is already open.
  void ask_file(SDL_Window* window, const std::filesystem::path& video);
  // Downloads url into dir. The last address asked is the one that counts.
  void ask_link(std::string url, std::filesystem::path dir);
  // Once per round of the loop, never waits: the file to add or why there is none, once.
  std::optional<File> take();

 private:
  struct Shared {
    std::mutex mutex;
    std::optional<File> file;
  };
  void stop_download();

  Download download_;
  std::shared_ptr<FilePick> pick_ = std::make_shared<FilePick>();
  std::shared_ptr<Shared> shared_;  // of the last download; null before the first
  ExitFlag exited_;
  std::jthread thread_;
};

}  // namespace kirari::app::play
