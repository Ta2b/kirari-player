// The battery, for a screen drawn at each frame. The system may ask another process (UPower, over D-Bus),
// which can take hundreds of milliseconds to answer: the question runs on a thread, and its last answer
// serves meanwhile.
#pragma once

#include <chrono>
#include <expected>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <utility>

#include "app/play/screen/host_facts.h"
#include "core/thread.h"
#include "core/types.h"

namespace kirari::app::play {

class BatteryWatch {
 public:
  explicit BatteryWatch(std::function<bool()> ask = &kirari::app::play::on_battery) : ask_(std::move(ask)) {}

  // The last answer, false until the first one; asked again every five seconds, as long as this is called.
  bool on_battery() {
    if (asked_ && !waiting()) {
      if (const std::expected<bool, Refusal> answer = asked_->get()) known_ = *answer;
      asked_.reset();
    }
    const auto now = std::chrono::steady_clock::now();
    if (!asked_ && (!asked_at_ || now - *asked_at_ >= kAskEvery)) {
      asked_at_ = now;
      asked_ = start_task<bool>("battery", ask_);
    }
    return known_;
  }

  // A question has started and its answer is not there yet.
  bool waiting() const {
    return asked_ && asked_->wait_for(std::chrono::seconds(0)) != std::future_status::ready;
  }

 private:
  static constexpr std::chrono::seconds kAskEvery{5};

  std::function<bool()> ask_;
  bool known_ = false;
  std::optional<std::chrono::steady_clock::time_point> asked_at_;
  // Its end waits for the answer: SDL, which asks, outlives the question.
  std::shared_ptr<std::future<std::expected<bool, Refusal>>> asked_;
};

}  // namespace kirari::app::play
