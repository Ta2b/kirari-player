// Subs thread logic, without the thread: each message of its mailbox goes through handle(). The worker owns
// the libass library, the renderer, the chosen track and the atlas reserve; nobody else touches them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/types.h"
#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subs_messages.h"
#include "subs/subtitle_frame.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_track.h"

namespace spdlog {
class logger;
}

namespace kirari::subs {

class SubsWorker {
 public:
  // route: where released atlases come back; for the thread, its own mailbox. The sink must outlive the
  // worker.
  static std::expected<std::unique_ptr<SubsWorker>, Refusal> create(const RendererOptions& options,
                                                                    SubtitleSink& sink, AtlasReturn route);

  SubsWorker(const SubsWorker&) = delete;
  SubsWorker& operator=(const SubsWorker&) = delete;
  ~SubsWorker() = default;

  // false: cmd::Quit, the loop must stop.
  bool handle(SubsInbox::Message&& message);

  // Requests waiting for a free atlas.
  std::size_t waiting() const { return pending_.size(); }
  std::size_t atlases_in_flight() const { return pool_.in_flight(); }

 private:
  SubsWorker(AssLibrary library, SubtitleRenderer renderer, SubtitleSink& sink, AtlasReturn route,
             std::vector<FontSubstitute> substitutes, TextLook text_look);

  // The replacements of substitutes_ on the ASS track just chosen.
  void substitute_fonts(SubtitleTrack& track);

  bool on(RenderRequest&& request);
  bool on(SelectTrack&& select);
  bool on(TrackPacket&& packet);
  bool on(AttachFont&& font);
  bool on(Command&& command);
  bool on(Flush&& flush);
  bool on(AtlasReturned&& returned);

  // Serves the pending requests, in order, until it runs out of atlases.
  void serve();
  void deliver(SubtitleFrame&& frame);
  void deliver_empty(const RenderRequest& request);
  void report(const Refusal& refusal);

  // What the last answer said, on the track's clock; empty once SubtitleSink::outdated has been called for
  // it.
  struct Answered {
    std::int64_t at_us = 0;
    std::optional<std::int64_t> previous_line_us;
    std::optional<std::int64_t> next_line_us;
  };
  static bool outdates(const SubtitlePacket& line, const Answered& answered);
  std::optional<Answered> answered_;

  std::shared_ptr<spdlog::logger> log_;
  SubtitleSink& sink_;
  // Destruction order: the track, then the renderer (which releases its atlas into the still-living reserve),
  // then the library.
  AssLibrary library_;
  AtlasPool pool_;
  SubtitleRenderer renderer_;
  std::optional<SubtitleTrack> track_;
  std::vector<FontSubstitute> substitutes_;
  TextLook text_look_ = TextLook::Outline;
  std::vector<std::string> attachments_;  // names of the attached fonts, lowercase
  std::uint32_t track_id_ = 0;
  std::deque<RenderRequest> pending_;  // at most kMaxPendingRequests
  bool starved_ = false;               // the head of pending_ waits for a free atlas
  std::uint32_t epoch_ = 0;
  int shrink_logged_ = 1;  // the last logged render reduction factor
};

}  // namespace kirari::subs
