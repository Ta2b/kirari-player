// Screenshots written in the background (screenshot_saver.h).
#include "app/play/export/screenshot_saver.h"

#include <algorithm>
#include <utility>

#include "app/play/system/background_thread.h"
#include "core/thread_role.h"
#include "media/png_writer.h"

namespace kirari::app::play {

ScreenshotSaver::ScreenshotSaver()
    : ScreenshotSaver([](const std::filesystem::path& file, const ScreenCapture& capture) {
        return media::write_png(file, capture.width, capture.height, capture.rgba);
      }) {}

ScreenshotSaver::ScreenshotSaver(Write write, std::chrono::milliseconds last_writes)
    : last_writes_(last_writes) {
  shared_->write = std::move(write);
}

ScreenshotSaver::~ScreenshotSaver() {
  // Stopping lets the thread empty the queue before finishing.
  stop_or_abandon("screenshots", std::move(thread_), exited_.finished(), shared_, last_writes_);
}

bool ScreenshotSaver::save(ScreenCapture capture, std::filesystem::path file) {
  {
    const std::scoped_lock lock(shared_->mutex);
    if (shared_->queue.size() + (shared_->writing ? 1U : 0U) >= kPending) return false;
    shared_->queue.push_back(Job{.capture = std::move(capture), .file = std::move(file)});
  }
  if (!thread_.joinable())
    thread_ =
        background_thread("captures", [shared = shared_, exited = exited_](const std::stop_token& stop) {
          const ExitFlag::Mark mark = exited.mark();
          run(*shared, stop);
        });
  shared_->wake.notify_one();
  return true;
}

void ScreenshotSaver::run(Shared& shared, const std::stop_token& stop) {
  set_thread_role(ThreadRole::Awaited);
  std::unique_lock lock(shared.mutex);
  while (true) {
    shared.wake.wait(lock, stop, [&] { return !shared.queue.empty(); });
    if (shared.queue.empty()) return;  // stop requested, nothing pending
    const Job job = std::move(shared.queue.front());
    shared.queue.pop_front();
    shared.writing = job.file;
    lock.unlock();
    auto written = shared.write(job.file, job.capture);
    lock.lock();
    shared.writing.reset();
    if (written)
      shared.done.emplace_back(job.file);
    else
      shared.done.emplace_back(std::unexpected(written.error()));
  }
}

bool ScreenshotSaver::reserved(const std::filesystem::path& file) {
  const std::scoped_lock lock(shared_->mutex);
  return shared_->writing == file ||
         std::ranges::any_of(shared_->queue, [&](const Job& job) { return job.file == file; });
}

std::vector<std::expected<std::filesystem::path, Refusal>> ScreenshotSaver::finished() {
  const std::scoped_lock lock(shared_->mutex);
  return std::exchange(shared_->done, {});
}

}  // namespace kirari::app::play
