// Subtitles added from the bar's menu (subtitle_add.h).
#include "app/play/player/subtitle_add.h"

#include "app/play/i18n/i18n.h"
#include "app/play/session/subtitle_link.h"
#include "app/play/ui/visible_error.h"
#include "core/thread.h"

namespace kirari::app::play {

SubtitleAdd::SubtitleAdd()
    : SubtitleAdd([](const std::string& url, const std::filesystem::path& dir, const std::stop_token& stop) {
        return download_subtitles(url, dir, stop);
      }) {}

SubtitleAdd::~SubtitleAdd() {
  stop_download();
}

void SubtitleAdd::stop_download() {
  if (thread_.joinable()) stop_or_abandon("subtitle link", std::move(thread_), exited_.finished(), shared_);
}

void SubtitleAdd::ask_file(SDL_Window* window, const std::filesystem::path& video) {
  // The portal and GTK compare these patterns case-sensitively, as for the videos (video_dialog_pattern).
  FilePick::show(pick_, window,
                 {.kinds = {{{.name = i18n::tr("Subtitles"), .pattern = "ass;ssa;srt;vtt;ASS;SSA;SRT;VTT"}}},
                  .kind_count = 1,
                  .start_in = video.parent_path()});
}

void SubtitleAdd::ask_link(std::string url, std::filesystem::path dir) {
  stop_download();
  exited_ = ExitFlag{};
  shared_ = std::make_shared<Shared>();
  const auto answer = [shared = shared_](File file) {
    const std::scoped_lock lock(shared->mutex);
    shared->file = std::move(file);
  };
  auto started = start_thread(
      "subtitle link", ThreadReport([answer](const Refusal& refusal) { answer(std::unexpected(refusal)); }),
      [answer, exited = exited_, download = download_, url = std::move(url), dir = std::move(dir)](
          const std::stop_token& stop, const ThreadReport&) {
        const ExitFlag::Mark mark = exited.mark();
        answer(download(url, dir, stop));
      });
  if (started) {
    thread_ = std::move(*started);
  } else {
    answer(std::unexpected(std::move(started.error())));
  }
}

std::optional<SubtitleAdd::File> SubtitleAdd::take() {
  if (auto file = pick_->take()) return std::move(*file);
  if (pick_->take_failure())
    return std::unexpected(Refusal{.code = RefusalCode::LibraryUnavailable,
                                   .detail = "the file dialog could not open",
                                   .recoverable = true,
                                   .key = std::string(kNoFileDialogKey)});
  if (!shared_) return std::nullopt;
  const std::scoped_lock lock(shared_->mutex);
  return std::exchange(shared_->file, std::nullopt);
}

}  // namespace kirari::app::play
