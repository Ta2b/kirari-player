// Subs thread logic (subs_worker.h): one handling per mailbox message, and serving render requests in order,
// at the pace of free atlases.
#include "subs/subs_worker.h"

#include <algorithm>
#include <format>
#include <string>
#include <utility>
#include <variant>

#include <spdlog/logger.h>

#include "core/text.h"
#include "subs/log.h"

namespace kirari::subs {
namespace {

// --- Opening tracks ---

using OpenedTrack = std::expected<std::optional<SubtitleTrack>, Refusal>;

template <class T>
OpenedTrack opened(std::expected<T, Refusal>&& track) {
  if (!track) return std::unexpected(std::move(track.error()));
  return std::optional<SubtitleTrack>(std::move(*track));
}

// The frame on screen is behind the last answer by the depth of the ring, a few frames: a line that ended
// this little before the answered instant can still be the one it shows.
constexpr std::int64_t kScreenLagUs = 1'000'000;

OpenedTrack open_track(const AssLibrary& library, const TrackSource& source, TextLook look) {
  if (std::holds_alternative<NoTrack>(source)) return std::optional<SubtitleTrack>{};
  if (const auto* ass = std::get_if<AssStream>(&source)) {
    return opened(SubtitleTrack::from_header(library, ass->header));
  }
  if (const auto* text = std::get_if<TextStream>(&source)) {
    return opened(SubtitleTrack::text(library, look, text->markup));
  }
  const auto& external = std::get<ExternalFile>(source);
  return opened(SubtitleTrack::load(library, external.path, look, external.tags));
}

}  // namespace

// --- Creation ---

SubsWorker::SubsWorker(AssLibrary library, SubtitleRenderer renderer, SubtitleSink& sink, AtlasReturn route,
                       std::vector<FontSubstitute> substitutes, TextLook text_look)
    : log_(make_logger()),
      sink_(sink),
      library_(std::move(library)),
      pool_(std::move(route)),
      renderer_(std::move(renderer)),
      substitutes_(std::move(substitutes)),
      text_look_(text_look) {}

std::expected<std::unique_ptr<SubsWorker>, Refusal> SubsWorker::create(const RendererOptions& options,
                                                                       SubtitleSink& sink,
                                                                       AtlasReturn route) {
  auto library = AssLibrary::create();
  if (!library) return std::unexpected(std::move(library.error()));
  // The delivered fonts (default subtitle font): before the renderer, which reads them at its creation.
  for (const BundledFont& font : options.bundled) {
    if (auto added = library->add_font(font.name, font.data); !added)
      return std::unexpected(std::move(added.error()));
  }
  auto renderer = SubtitleRenderer::create(*library, options);
  if (!renderer) return std::unexpected(std::move(renderer.error()));
  return std::unique_ptr<SubsWorker>(new SubsWorker(std::move(*library), std::move(*renderer), sink,
                                                    std::move(route), options.substitutes,
                                                    options.text_look));
}

// --- Mailbox messages ---

bool SubsWorker::handle(SubsInbox::Message&& message) {
  return std::visit([this](auto&& m) { return on(std::forward<decltype(m)>(m)); }, std::move(message));
}

bool SubsWorker::on(RenderRequest&& request) {
  if (request.epoch < epoch_) return true;  // past epoch: render drops it too
  if (pending_.size() >= kMaxPendingRequests) {
    report({RefusalCode::SubtitleBacklog, std::format("request at {} µs: {} already waiting for an atlas",
                                                      request.pts_us, pending_.size())});
    deliver_empty(request);
    return true;
  }
  pending_.push_back(request);
  if (!starved_) serve();  // otherwise the head waits for an atlas: nothing changes before its return
  return true;
}

bool SubsWorker::on(SelectTrack&& select) {
  track_.reset();
  renderer_.forget();
  track_id_ = select.id;
  OpenedTrack track = open_track(library_, select.source, text_look_);
  if (track) {
    track_ = std::move(*track);
    if (track_ && track_->embeds_fonts()) renderer_.fonts_changed();
    if (track_ && track_->kind() == TrackKind::Ass) substitute_fonts(*track_);
  } else {
    report(track.error());
  }
  serve();
  return true;
}

bool SubsWorker::on(TrackPacket&& packet) {
  if (!track_ || packet.track != track_id_) {
    log_->debug("packet of track {} ignored: chosen track {}", packet.track, track_id_);
    return true;
  }
  SubtitleTrack& track = *track_;
  const int events = track.event_count();
  if (auto added = track.add_packet(packet.packet); !added) report(added.error());
  if (track.event_count() > events && answered_ && outdates(packet.packet, *answered_)) {
    answered_.reset();
    sink_.outdated();
  }
  return true;
}

bool SubsWorker::outdates(const SubtitlePacket& line, const Answered& answered) {
  if (line.start_us > answered.at_us) return !answered.next_line_us || line.start_us < *answered.next_line_us;
  return line.start_us + line.duration_us > answered.at_us - kScreenLagUs || !answered.previous_line_us ||
         line.start_us > *answered.previous_line_us;
}

bool SubsWorker::on(AttachFont&& font) {
  if (auto added = library_.add_font(font.name, font.data); !added) {
    report(added.error());
  } else {
    attachments_.push_back(core::ascii_lower(font.name));
    renderer_.fonts_changed();
  }
  return true;
}

void SubsWorker::substitute_fonts(SubtitleTrack& track) {
  // A script with a [Fonts] section brings its fonts: we do not know which, it keeps them all.
  if (track.embeds_fonts()) return;
  for (const FontSubstitute& substitute : substitutes_) {
    const std::string prefix = core::ascii_lower(substitute.attachment_prefix);
    const bool attached = !prefix.empty() && std::ranges::any_of(attachments_, [&](const std::string& name) {
      return name.starts_with(prefix);
    });
    if (attached) continue;
    const int count = track.substitute_font(substitute.family, substitute.replacement, substitute.scale_x);
    if (count > 0)
      log_->info("{} style(s) in {}, missing from the system: {} instead", count, substitute.family,
                 substitute.replacement);
  }
}

bool SubsWorker::on(Command&& command) {
  return !std::holds_alternative<cmd::Quit>(command);
}

bool SubsWorker::on(Flush&& flush) {
  if (flush.epoch <= epoch_) {
    report({RefusalCode::FieldOutOfRange, std::format("Flush of epoch {} after {}", flush.epoch, epoch_)});
    return true;
  }
  epoch_ = flush.epoch;
  answered_.reset();
  std::erase_if(pending_, [this](const RenderRequest& request) { return request.epoch < epoch_; });
  serve();
  return true;
}

bool SubsWorker::on(AtlasReturned&& returned) {
  pool_.give_back(std::move(returned.atlas));
  serve();
  return true;
}

// --- Serving requests ---

void SubsWorker::serve() {
  starved_ = false;
  while (!pending_.empty()) {
    const RenderRequest request = pending_.front();
    Answered answered{.at_us = request.pts_us - request.delay_us};
    if (!track_) {
      deliver_empty(request);
    } else {
      auto outcome = renderer_.render(*track_, request, pool_);
      if (!outcome) {
        report(outcome.error());
        deliver_empty(request);
      } else if (std::holds_alternative<WaitForAtlas>(*outcome)) {
        starved_ = true;  // the request stays at the head until the next AtlasReturned
        return;
      } else {
        // A reduced render (atlas too small for the image) makes the text blurry: the log says so.
        if (renderer_.shrink() != shrink_logged_) {
          log_->info("subtitles at {} µs: rendered at 1/{} of the size (it was 1/{})", request.pts_us,
                     renderer_.shrink(), shrink_logged_);
          shrink_logged_ = renderer_.shrink();
        }
        SubtitleFrame frame = std::get<SubtitleFrame>(std::move(*outcome));
        // Ctrl+← and Ctrl+→ (cmd::SubtitleSeek): the neighboring lines, at the instant libass rendered.
        const std::int64_t at = answered.at_us;
        if (const auto back = track_->step_us(at, -1)) {
          answered.previous_line_us = at + *back;
          frame.previous_line_us = request.pts_us + *back;
        }
        if (const auto ahead = track_->step_us(at, 1)) {
          answered.next_line_us = at + *ahead;
          frame.next_line_us = request.pts_us + *ahead;
        }
        if (const auto change = track_->change_us(at)) frame.next_change_us = request.pts_us + *change;
        deliver(std::move(frame));
      }
    }
    answered_ = answered;
    pending_.pop_front();
  }
}

void SubsWorker::deliver(SubtitleFrame&& frame) {
  const std::int64_t pts_us = frame.pts_us;
  if (!sink_.try_push(std::move(frame))) {
    log_->error("reply at {} µs lost: the render mailbox is full", pts_us);
  }
}

void SubsWorker::deliver_empty(const RenderRequest& request) {
  deliver({.pts_us = request.pts_us,
           .epoch = request.epoch,
           .width = request.target.width,
           .height = request.target.height,
           .line_lift = request.target.line_lift});
}

void SubsWorker::report(const Refusal& refusal) {
  log_->warn("{}: {}", name(refusal.code), refusal.detail);
  sink_.refused(refusal);
}

}  // namespace kirari::subs
