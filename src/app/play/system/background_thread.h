// The player's background threads (previews, screenshots, lists, Discord, shader cache…): start_thread
// (core/thread.h) with a reporter that logs. A thread the system refuses returns an empty std::jthread: the
// function it carried is missing, playback continues; an exception from the body ends up in the log, not in
// std::terminate.
#pragma once

#include <concepts>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "core/log.h"
#include "core/thread.h"

namespace kirari::app::play {

template <class Body>
  requires std::move_constructible<Body> && std::invocable<Body&, const std::stop_token&>
std::jthread background_thread(std::string_view name, Body body) {
  auto started = start_thread(
      // The detail already starts with "thread <name>: " (core/thread.h).
      name, ThreadReport([](const Refusal& refused) {
        log_channel("app")->warn("{}", refused.detail);  // i18n-ok: log
      }),
      [body = std::move(body)](const std::stop_token& stop, const ThreadReport&) mutable { body(stop); });
  if (started) return std::move(*started);
  log_channel("app")->warn("{}", started.error().detail);  // i18n-ok: log
  return {};
}

}  // namespace kirari::app::play
