// Subs thread (subs_thread.h): the loop on the mailbox, and the route that brings released atlases back to
// it.
#include "subs/subs_thread.h"

#include <exception>
#include <optional>
#include <utility>

#include <spdlog/logger.h>

#include "core/thread.h"
#include "core/thread_role.h"
#include "subs/log.h"
#include "subs/subs_worker.h"

namespace kirari::subs {
namespace {

void run(const std::stop_token& stop, SubsWorker& worker, SubsInbox& inbox, spdlog::logger& log) {
  while (std::optional<SubsInbox::Message> message = inbox.wait(stop)) {
    // No exception leaves the loop: the faulty message is lost, the thread continues.
    try {
      if (!worker.handle(std::move(*message))) return;
    } catch (const std::exception& error) {
      log.error("message lost: {}", error.what());
    } catch (...) {
      log.error("message lost: unknown exception");
    }
  }
}

// A released atlas comes back through the mailbox. It does not overflow: there are never more than
// kMaxAtlasesInFlight atlases, and as many slots. Called from the last reader's destructor, on any thread: it
// throws nothing.
AtlasReturn return_route(const std::shared_ptr<SubsInbox>& inbox) {
  return [weak = std::weak_ptr<SubsInbox>(inbox), log = make_logger()](std::unique_ptr<SubtitleAtlas> atlas) {
    const std::shared_ptr<SubsInbox> box = weak.lock();
    if (box == nullptr) return;  // the thread is gone: the atlas is simply destroyed
    try {
      if (!box->try_push(AtlasReturned{std::move(atlas)}))
        log->error("rendered atlas destroyed: mailbox full");
    } catch (const std::exception& error) {
      log->error("rendered atlas destroyed: {}", error.what());
    }
  };
}

}  // namespace

std::expected<std::unique_ptr<SubsThread>, Refusal> SubsThread::start(const RendererOptions& options,
                                                                      SubtitleSink& sink,
                                                                      std::shared_ptr<SubsInbox> inbox) {
  if (inbox == nullptr) return std::unexpected(Refusal{RefusalCode::FieldMissing, "subs: mailbox missing"});
  auto worker = SubsWorker::create(options, sink, return_route(inbox));
  if (!worker) return std::unexpected(std::move(worker.error()));

  auto started = start_thread(
      "subs", ThreadReport([&sink](const Refusal& refusal) { sink.refused(refusal); }),
      [worker = std::move(*worker), inbox = std::move(inbox), log = make_logger()](
          const std::stop_token& stop, const ThreadReport& /*report*/) {
        set_thread_role(ThreadRole::Playback);  // libass keeps the pace, ahead of the pre-analysis
        run(stop, *worker, *inbox, *log);
      });
  if (!started) return std::unexpected(std::move(started.error()));
  std::unique_ptr<SubsThread> thread(new SubsThread());
  thread->thread_ = std::move(*started);
  return thread;
}

}  // namespace kirari::subs
