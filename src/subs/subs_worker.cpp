// Logique du thread subs (subs_worker.h) : un traitement par message de la boîte, et le service des
// demandes de rendu dans l'ordre, au rythme des atlas libres.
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

// --- Ouverture des pistes ---

using OpenedTrack = std::expected<std::optional<SubtitleTrack>, Refusal>;

template <class T>
OpenedTrack opened(std::expected<T, Refusal>&& track) {
  if (!track) return std::unexpected(std::move(track.error()));
  return std::optional<SubtitleTrack>(std::move(*track));
}

OpenedTrack open_track(const AssLibrary& library, const TrackSource& source, TextLook look) {
  if (std::holds_alternative<NoTrack>(source)) return std::optional<SubtitleTrack>{};
  if (const auto* ass = std::get_if<AssStream>(&source)) {
    return opened(SubtitleTrack::from_header(library, ass->header));
  }
  if (std::holds_alternative<TextStream>(source)) return opened(SubtitleTrack::text(library, look));
  return opened(SubtitleTrack::load(library, std::get<ExternalFile>(source).path, look));
}

}  // namespace

// --- Création ---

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
  // Les polices livrées (police par défaut des sous-titres) : avant le moteur de rendu, qui les lit à sa
  // création.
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

// --- Messages de la boîte ---

bool SubsWorker::handle(SubsInbox::Message&& message) {
  return std::visit([this](auto&& m) { return on(std::forward<decltype(m)>(m)); }, std::move(message));
}

bool SubsWorker::on(RenderRequest&& request) {
  if (request.epoch < epoch_) return true;  // époque passée : render la jette aussi
  if (pending_.size() >= kMaxPendingRequests) {
    report({RefusalCode::SubtitleBacklog,
            std::format("demande à {} µs : {} déjà en attente d'un atlas", request.pts_us, pending_.size())});
    deliver_empty(request);
    return true;
  }
  pending_.push_back(request);
  if (!starved_) serve();  // sinon la tête attend un atlas : rien ne change avant son retour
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
    log_->debug("paquet de la piste {} ignoré : piste choisie {}", packet.track, track_id_);
    return true;
  }
  if (auto added = track_->add_packet(packet.packet); !added) report(added.error());
  return true;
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
  // Un script à section [Fonts] apporte ses polices : on ne sait pas lesquelles, il les garde toutes.
  if (track.embeds_fonts()) return;
  for (const FontSubstitute& substitute : substitutes_) {
    const std::string prefix = core::ascii_lower(substitute.attachment_prefix);
    const bool attached = !prefix.empty() && std::ranges::any_of(attachments_, [&](const std::string& name) {
      return name.starts_with(prefix);
    });
    if (attached) continue;
    const int count = track.substitute_font(substitute.family, substitute.replacement, substitute.scale_x);
    if (count > 0)
      log_->info("{} style(s) en {}, absente du système : {} à la place", count, substitute.family,
                 substitute.replacement);
  }
}

bool SubsWorker::on(Command&& command) {
  return !std::holds_alternative<cmd::Quit>(command);
}

bool SubsWorker::on(Flush&& flush) {
  if (flush.epoch <= epoch_) {
    report({RefusalCode::FieldOutOfRange, std::format("Flush d'époque {} après {}", flush.epoch, epoch_)});
    return true;
  }
  epoch_ = flush.epoch;
  std::erase_if(pending_, [this](const RenderRequest& request) { return request.epoch < epoch_; });
  serve();
  return true;
}

bool SubsWorker::on(AtlasReturned&& returned) {
  pool_.give_back(std::move(returned.atlas));
  serve();
  return true;
}

// --- Service des demandes ---

void SubsWorker::serve() {
  starved_ = false;
  while (!pending_.empty()) {
    const RenderRequest request = pending_.front();
    if (!track_) {
      deliver_empty(request);
    } else {
      auto outcome = renderer_.render(*track_, request, pool_);
      if (!outcome) {
        report(outcome.error());
        deliver_empty(request);
      } else if (std::holds_alternative<WaitForAtlas>(*outcome)) {
        starved_ = true;  // la demande reste en tête jusqu'au prochain AtlasReturned
        return;
      } else {
        // B17-02 : un rendu réduit (atlas trop petit pour l'image) rend le texte flou : le journal le dit.
        if (renderer_.shrink() != shrink_logged_) {
          log_->info("sous-titres à {} µs : rendu à 1/{} de la taille (il était à 1/{})", request.pts_us,
                     renderer_.shrink(), shrink_logged_);
          shrink_logged_ = renderer_.shrink();
        }
        SubtitleFrame frame = std::get<SubtitleFrame>(std::move(*outcome));
        // Ctrl+← et Ctrl+→ (cmd::SubtitleSeek) : les répliques voisines, à l'instant que libass a rendu.
        const std::int64_t at = request.pts_us - request.delay_us;
        if (const auto back = track_->step_us(at, -1)) frame.previous_line_us = request.pts_us + *back;
        if (const auto ahead = track_->step_us(at, 1)) frame.next_line_us = request.pts_us + *ahead;
        if (const auto change = track_->change_us(at)) frame.next_change_us = request.pts_us + *change;
        deliver(std::move(frame));
      }
    }
    pending_.pop_front();
  }
}

void SubsWorker::deliver(SubtitleFrame&& frame) {
  const std::int64_t pts_us = frame.pts_us;
  if (!sink_.try_push(std::move(frame))) {
    log_->error("réponse à {} µs perdue : la boîte de render est pleine", pts_us);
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
  log_->warn("{} : {}", name(refusal.code), refusal.detail);
  sink_.refused(refusal);
}

}  // namespace kirari::subs
