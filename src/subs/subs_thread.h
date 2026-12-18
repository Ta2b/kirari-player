// Subs thread: waits on its mailbox, passes each message to the worker, stops on cmd::Quit or on the
// std::jthread's stop request.
#pragma once

#include <expected>
#include <memory>
#include <thread>

#include "core/types.h"
#include "subs/subs_messages.h"
#include "subs/subtitle_frame.h"
#include "subs/subtitle_renderer.h"

namespace kirari::subs {

class SubsThread {
 public:
  // Creates the libass library and renderer (fontconfig reads its caches there), then starts the thread. The
  // sink must outlive the thread. The mailbox is shared: atlases still in flight come back into it as long as
  // it exists, then are simply destroyed. Refused: missing mailbox, libass (LibassFailed), or thread refused
  // by the system (ThreadUnavailable).
  static std::expected<std::unique_ptr<SubsThread>, Refusal> start(const RendererOptions& options,
                                                                   SubtitleSink& sink,
                                                                   std::shared_ptr<SubsInbox> inbox);

  SubsThread(const SubsThread&) = delete;
  SubsThread& operator=(const SubsThread&) = delete;
  ~SubsThread() = default;  // the std::jthread requests the stop and waits

 private:
  SubsThread() = default;

  std::jthread thread_;
};

}  // namespace kirari::subs
