// The screen probe (interface in display_probe.h): its thread, and the samples not yet taken that get
// completed.
#include "app/play/screen/display_probe.h"

#include <utility>

#include "core/clock.h"
#include "core/log.h"
#include "core/thread.h"

namespace kirari::app::play {

DisplayReaders system_display_readers() {
  return {.hz = [](SDL_Window* window, const DisplaySdl& sdl) { return display_refresh_hz(window, sdl); },
          .peak = [](SDL_Window* window, const DisplaySdl& sdl) { return content_peak(window, sdl); },
          .vrr = [](SDL_Window* window,
                    const std::string& connector) { return window_vrr_armed(window, connector); },
          .display = [](SDL_Window* window, const DisplaySdl& sdl) { return window_display(window, sdl); }};
}

DisplayProbe::DisplayProbe(SDL_Window* window, DisplayReaders readers, void (*wake)(void*), void* context)
    : window_(window), readers_(std::move(readers)), wake_(wake), context_(context) {
  // Through start_thread: a thread refused by the system does not make the constructor throw, the samples
  // then happen on the main thread (ask).
  auto started =
      start_thread("screen-probe", ThreadReport([](const Refusal& refused) {
                     log_channel("app")->warn("screen readout: {}", refused.detail);  // i18n-ok: log
                   }),
                   [this](const std::stop_token& stop, const ThreadReport&) { run(stop); });
  if (started)
    thread_ = std::move(*started);
  else
    log_channel("app")->warn("screen readout without its thread, done on the spot: {}",  // i18n-ok: log
                             started.error().detail);
}

DisplayProbe::~DisplayProbe() {
  thread_.request_stop();
  changed_.notify_all();
}

std::uint64_t DisplayProbe::ask(DisplaySdl sdl, bool peak, bool vrr, std::string connector, bool display) {
  std::uint64_t serial = 0;
  {
    const std::scoped_lock lock(mutex_);
    serial = ++serial_;
    // A request still pending keeps what it already wanted to read again.
    const bool had_peak = pending_ && pending_->peak;
    const bool had_vrr = pending_ && pending_->vrr;
    const bool had_display = pending_ && pending_->display;
    pending_ = Request{.sdl = std::move(sdl),
                       .peak = peak || had_peak,
                       .vrr = vrr || had_vrr || !connector.empty(),
                       .connector = std::move(connector),
                       .display = display || had_display,
                       .serial = serial};
  }
  if (!thread_.joinable()) {
    serve_pending();
    return serial;
  }
  changed_.notify_one();
  return serial;
}

void DisplayProbe::serve_pending() {
  Request request;
  {
    const std::scoped_lock lock(mutex_);
    if (!pending_) return;
    request = std::move(*pending_);
    pending_.reset();
    running_ = true;
  }
  serve(request);
}

std::optional<DisplayReading> DisplayProbe::take() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(done_, std::nullopt);
}

bool DisplayProbe::busy() const {
  const std::scoped_lock lock(mutex_);
  return pending_.has_value() || running_;
}

void DisplayProbe::run(const std::stop_token& stop) {
  while (true) {
    Request request;
    {
      std::unique_lock lock(mutex_);
      if (!changed_.wait(lock, stop, [&] { return pending_.has_value(); })) return;
      if (!pending_) continue;  // held by the predicate; said for the analysis
      request = std::move(*pending_);
      pending_.reset();
      running_ = true;
    }
    serve(request);
  }
}

void DisplayProbe::serve(const Request& request) {
  {
    const std::int64_t start = host_now_us();
    DisplayReading reading;
    if (readers_.hz) reading.hz = readers_.hz(window_, request.sdl);
    if (request.peak && readers_.peak) {
      reading.peak_read = true;
      reading.peak = readers_.peak(window_, request.sdl);
    }
    if (request.vrr && readers_.vrr) {
      reading.vrr_read = true;
      reading.vrr_armed = readers_.vrr(window_, request.connector);
    }
    if (request.display && readers_.display) {
      reading.display_read = true;
      reading.display = readers_.display(window_, request.sdl);
      reading.display_serial = request.serial;
    }
    reading.took_us = host_now_us() - start;
    {
      const std::scoped_lock lock(mutex_);
      // A sample not yet taken keeps what this one did not read again.
      if (done_) {
        if (!reading.peak_read && done_->peak_read) {
          reading.peak_read = true;
          reading.peak = done_->peak;
        }
        if (!reading.vrr_read && done_->vrr_read) {
          reading.vrr_read = true;
          reading.vrr_armed = done_->vrr_armed;
        }
        if (!reading.display_read && done_->display_read) {
          reading.display_read = true;
          reading.display = std::move(done_->display);
          reading.display_serial = done_->display_serial;
        }
      }
      done_ = reading;
      running_ = false;
    }
    if (wake_ != nullptr) wake_(context_);
  }
}

}  // namespace kirari::app::play
