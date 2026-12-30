// The background measurement of the encoded black bars (bar_trim.h).
#include "app/play/live/bar_trim.h"

#include <utility>

#include "app/play/system/background_thread.h"
#include "core/log.h"
#include "core/thread_role.h"
#include "media/black_bars.h"

namespace kirari::app::play {

BarTrim::~BarTrim() {
  stop();
}

void BarTrim::stop() {
  if (thread_.joinable()) stop_or_abandon("black-bars", std::move(thread_), exited_.finished(), shared_);
}

void BarTrim::follow(const std::filesystem::path& file, bool wanted) {
  if (file != file_) {
    stop();
    file_ = file;
    wanted_.reset();
    shared_.reset();
  }
  asked_ = wanted && (asked_ || (wanted_ && !*wanted_));
  wanted_ = wanted;
  if (!wanted || shared_ != nullptr) return;
  shared_ = std::make_shared<Shared>();
  exited_ = ExitFlag{};
  thread_ = background_thread(
      "black-bars", [file, shared = shared_, exited = exited_](const std::stop_token& stopped) {
        const ExitFlag::Mark mark = exited.mark();
        set_thread_role(ThreadRole::Awaited);
        auto area = media::measure_black_bars(file, stopped);
        if (!area && !stopped.stop_requested())
          log_channel("app")->info("black bars not measured: {}", area.error().detail);
        const std::scoped_lock lock(shared->mutex);
        shared->found = area.value_or(ShownArea{});
      });
}

std::optional<ShownArea> BarTrim::found() const {
  if (shared_ == nullptr) return std::nullopt;
  const std::scoped_lock lock(shared_->mutex);
  return shared_->found;
}

ShownArea BarTrim::area() const {
  return wanted_.value_or(false) ? found().value_or(ShownArea{}) : ShownArea{};
}

std::optional<bool> BarTrim::take_answer() {
  if (!asked_) return std::nullopt;
  const std::optional<ShownArea> area = found();
  if (!area) return std::nullopt;
  asked_ = false;
  return !area->whole();
}

}  // namespace kirari::app::play
