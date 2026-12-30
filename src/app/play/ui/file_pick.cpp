// The system's "open a file" dialog (file_pick.h).
#include "app/play/ui/file_pick.h"

#include <cstddef>
#include <utility>

#include <SDL3/SDL_error.h>

#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

bool FilePick::open() const {
  const std::scoped_lock lock(mutex_);
  return open_;
}

std::optional<std::filesystem::path> FilePick::take() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(chosen_, std::nullopt);
}

bool FilePick::take_failure() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(failed_, false);
}

void FilePick::show(const std::shared_ptr<FilePick>& pick, SDL_Window* window, const FileQuestion& question) {
  {
    const std::scoped_lock lock(pick->mutex_);
    if (pick->open_) return;
    pick->open_ = true;
  }
  pick->start_in_ = core::to_utf8(question.start_in);
  for (std::size_t i = 0; i < question.kind_count; ++i)
    pick->filters_.at(i) = {.name = question.kinds.at(i).name, .pattern = question.kinds.at(i).pattern};
  SDL_ShowOpenFileDialog(&FilePick::answered, new std::shared_ptr<FilePick>(pick), window,
                         pick->filters_.data(), static_cast<int>(question.kind_count),
                         pick->start_in_.empty() ? nullptr : pick->start_in_.c_str(), false);
}

void SDLCALL FilePick::answered(void* userdata, const char* const* files, int /*filter*/) {
  const std::unique_ptr<std::shared_ptr<FilePick>> owner(static_cast<std::shared_ptr<FilePick>*>(userdata));
  FilePick& pick = **owner;
  const std::scoped_lock lock(pick.mutex_);
  pick.open_ = false;
  if (files == nullptr) {
    log_channel("app")->warn("file dialog: {}", SDL_GetError());
    pick.failed_ = true;
  } else if (files[0] != nullptr) {
    pick.chosen_ = core::path_from_utf8(files[0]);
  }
}

}  // namespace kirari::app::play
