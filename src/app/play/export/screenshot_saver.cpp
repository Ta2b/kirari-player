// Screenshots written in the background (screenshot_saver.h).
#include "app/play/export/screenshot_saver.h"

#include <format>
#include <string>
#include <utility>

#include "app/play/export/screenshot_files.h"
#include "app/play/system/background_thread.h"
#include "core/thread_role.h"
#include "core/utf8_path.h"
#include "media/png_writer.h"

namespace kirari::app::play {

ScreenshotSaver::ScreenshotSaver()
    : ScreenshotSaver([](const std::filesystem::path& file, const ScreenCapture& capture) {
        return media::write_png(file, capture.width, capture.height, capture.rgba);
      }) {}

ScreenshotSaver::ScreenshotSaver(Write write, std::chrono::milliseconds last_writes, FreeName free_name)
    : last_writes_(last_writes) {
  shared_->write = std::move(write);
  if (!free_name)
    free_name = [](const std::filesystem::path& wanted) { return free_screenshot_path(wanted); };
  shared_->free_name = std::move(free_name);
}

ScreenshotSaver::~ScreenshotSaver() {
  // Stopping lets the thread empty the queue before finishing.
  stop_or_abandon("screenshots", std::move(thread_), exited_.finished(), shared_, last_writes_);
}

bool ScreenshotSaver::save(ScreenCapture capture, std::filesystem::path wanted) {
  {
    const std::scoped_lock lock(shared_->mutex);
    if (shared_->queue.size() + (shared_->writing ? 1U : 0U) >= kPending) return false;
    shared_->queue.push_back(Job{.capture = std::move(capture), .wanted = std::move(wanted)});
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

std::expected<std::filesystem::path, Refusal> ScreenshotSaver::write_free(const Shared& shared,
                                                                          const Job& job) {
  std::filesystem::path file = shared.free_name(job.wanted);
  if (file.empty())
    return std::unexpected(
        Refusal{.code = RefusalCode::FileUnwritable,
                .detail = std::format("no free name left for {}", core::to_utf8(job.wanted)),
                .key = std::string(kNoFreeNameKey)});
  if (auto written = shared.write(file, job.capture); !written) return std::unexpected(written.error());
  return file;
}

void ScreenshotSaver::run(Shared& shared, const std::stop_token& stop) {
  set_thread_role(ThreadRole::Awaited);
  std::unique_lock lock(shared.mutex);
  while (true) {
    shared.wake.wait(lock, stop, [&] { return !shared.queue.empty(); });
    if (shared.queue.empty()) return;  // stop requested, nothing pending
    const Job job = std::move(shared.queue.front());
    shared.queue.pop_front();
    shared.writing = true;
    lock.unlock();
    auto written = write_free(shared, job);
    lock.lock();
    shared.writing = false;
    shared.done.push_back(std::move(written));
  }
}

std::vector<std::expected<std::filesystem::path, Refusal>> ScreenshotSaver::finished() {
  const std::scoped_lock lock(shared_->mutex);
  return std::exchange(shared_->done, {});
}

}  // namespace kirari::app::play
