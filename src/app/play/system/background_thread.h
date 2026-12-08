// Les fils de fond du lecteur (aperçus, captures, listes, Discord, cache des shaders…) : start_thread
// (core/thread.h) avec un rapporteur qui journalise. Un fil que le système refuse rend un std::jthread vide :
// la fonction qu'il portait manque, la lecture continue ; une exception du corps finit au journal, pas dans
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
      name, ThreadReport([where = std::string(name)](const Refusal& refused) {
        log_channel("app")->warn("fil {} : {}", where, refused.detail);  // i18n-ok : journal
      }),
      [body = std::move(body)](const std::stop_token& stop, const ThreadReport&) mutable { body(stop); });
  if (started) return std::move(*started);
  log_channel("app")->warn("{}", started.error().detail);  // i18n-ok : journal
  return {};
}

}  // namespace kirari::app::play
