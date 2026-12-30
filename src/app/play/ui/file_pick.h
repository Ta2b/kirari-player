// The system's "open a file" dialog (SDL_ShowOpenFileDialog), for a video on the home screen and for
// subtitles during playback. SDL returns the answer on another thread depending on the system: it is shared
// with the callback, which whoever asked may not outlive.
#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <SDL3/SDL_dialog.h>
#include <SDL3/SDL_video.h>

namespace kirari::app::play {

// What the dialog offers: up to two kinds of files, in the interface's language, and the folder it opens in
// (empty: the system's choice). patterns as SDL writes them ("mkv;MKV"), in static storage.
struct FileQuestion {
  struct Kind {
    const char* name = "";
    const char* pattern = "*";
  };
  std::array<Kind, 2> kinds{};
  std::size_t kind_count = 0;
  std::filesystem::path start_in;
};

class FilePick {
 public:
  bool open() const;
  // The chosen file, once.
  std::optional<std::filesystem::path> take();
  // The dialog could not open (no portal nor zenity/kdialog, an error of the system's picker): once, true.
  bool take_failure();

  // One dialog at a time, opened from the player's window.
  static void show(const std::shared_ptr<FilePick>& pick, SDL_Window* window, const FileQuestion& question);

 private:
  static void SDLCALL answered(void* userdata, const char* const* files, int filter);

  mutable std::mutex mutex_;
  bool open_ = false;
  bool failed_ = false;
  std::optional<std::filesystem::path> chosen_;
  std::string start_in_;
  std::array<SDL_DialogFileFilter, 2> filters_{};  // SDL reads them until the answer
};

}  // namespace kirari::app::play
