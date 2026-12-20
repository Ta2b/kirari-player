// Screenshots written in the background (screenshot_saver.h).
#include "app/play/export/screenshot_saver.h"

#include <algorithm>
#include <utility>

#include "app/play/system/background_thread.h"
#include "core/thread_role.h"
#include "media/png_writer.h"

namespace kirari::app::play {

ScreenshotSaver::~ScreenshotSaver() {
  thread_ = {};  // stopping lets the thread empty the queue before finishing
}

bool ScreenshotSaver::save(ScreenCapture capture, std::filesystem::path file) {
  {
    const std::scoped_lock lock(mutex_);
    if (queue_.size() + (writing_ ? 1U : 0U) >= kPending) return false;
    queue_.push_back(Job{.capture = std::move(capture), .file = std::move(file)});
  }
  if (!thread_.joinable())
    thread_ = background_thread("captures", [this](const std::stop_token& stop) { run(stop); });
  wake_.notify_one();
  return true;
}

void ScreenshotSaver::run(const std::stop_token& stop) {
  set_thread_role(ThreadRole::Background);
  std::unique_lock lock(mutex_);
  while (true) {
    wake_.wait(lock, stop, [&] { return !queue_.empty(); });
    if (queue_.empty()) return;  // stop requested, nothing pending
    const Job job = std::move(queue_.front());
    queue_.pop_front();
    writing_ = job.file;
    lock.unlock();
    auto written = media::write_png(job.file, job.capture.width, job.capture.height, job.capture.rgba);
    lock.lock();
    writing_.reset();
    if (written)
      done_.emplace_back(job.file);
    else
      done_.emplace_back(std::unexpected(written.error()));
  }
}

bool ScreenshotSaver::reserved(const std::filesystem::path& file) {
  const std::scoped_lock lock(mutex_);
  return writing_ == file || std::ranges::any_of(queue_, [&](const Job& job) { return job.file == file; });
}

std::vector<std::expected<std::filesystem::path, Refusal>> ScreenshotSaver::finished() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(done_, {});
}

}  // namespace kirari::app::play
