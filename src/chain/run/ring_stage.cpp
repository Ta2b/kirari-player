// Le thread gpu de la tranche verticale : le contrat est dans ring_stage.h.
#include "chain/run/ring_stage.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <type_traits>
#include <utility>
#include <variant>

#include "chain/run/stage_blame.h"
#include "core/clock.h"
#include "core/thread.h"
#include "core/thread_role.h"
#include "core/trace.h"

namespace kirari::app::play {

// --- Cycle de vie et entrée ---

RingStage::RingStage(VideoStageInit init, std::uint32_t slots, std::uint32_t generation,
                     std::size_t extra_frames)
    : init_(std::move(init)),
      generation_(generation),
      max_frames_(kMaxFrames + extra_frames),
      inbox_(StageInbox::Bounds{max_frames_, slots, 16, 4, 4}),
      released_(slots, 0),
      free_(slots, true) {}

RingStage::~RingStage() {
  stop();
}

void RingStage::stop() {
  thread_.request_stop();
  if (thread_.joinable()) thread_.join();
}

std::expected<void, Refusal> RingStage::start(std::string_view name) {
  auto thread =
      start_thread(name, init_.report, [this](const std::stop_token& stop, const ThreadReport& report) {
        set_thread_role(ThreadRole::Playback);
        run(stop, report);
      });
  if (!thread) return std::unexpected(std::move(thread.error()));
  thread_ = std::move(*thread);
  return {};
}

bool RingStage::try_push(DecodedFrame&& frame) {
  if (in_flight_.fetch_add(1) >= max_frames_ || !inbox_.try_push(std::move(frame))) {
    --in_flight_;
    return false;
  }
  return true;
}

// --- Boucle du thread ---

void RingStage::run(const std::stop_token& stop, const ThreadReport& report) {
  while (true) {
    // En attente d'un slot : réveillé toutes les kHealthAfterUs pour demander à la sous-classe si l'appareil
    // répond encore ; sinon, attente simple.
    auto message = [&] {
      if (slot_wait_since_us_ == 0) return inbox_.wait(stop);
      KIRARI_TRACE("ring.slot_wait");
      return inbox_.wait_for(stop, std::chrono::microseconds(kHealthAfterUs));
    }();
    if (!message) {
      if (stop.stop_requested()) return;
      if (slot_wait_since_us_ != 0 && !failed_ && host_now_us() - slot_wait_since_us_ >= kHealthAfterUs) {
        if (auto healthy = health(); !healthy) {
          fail(report, healthy.error());
          slot_wait_since_us_ = 0;
          emit(report);  // l'étage en échec jette ce qui attend
        }
      }
      continue;
    }
    bool quit = false;
    const auto take = [&](StageInbox::Message& taken) {
      std::visit(
          [&](auto& m) {
            using M = std::decay_t<decltype(m)>;
            if constexpr (std::is_same_v<M, DecodedFrame>) {
              pending_.push_back(std::move(m));
            } else if constexpr (std::is_same_v<M, SlotFree>) {
              // Un SlotFree d'un autre ring, ou hors des slots, est ignoré (core/ring.h).
              if (m.generation == generation_ && m.slot < free_.size()) {
                free_[m.slot] = true;
                released_[m.slot] = m.semaphore_value;
              }
            } else if constexpr (std::is_same_v<M, Flush>) {
              epoch_ = m.epoch;
              ended_ = false;
            } else if constexpr (std::is_same_v<M, StreamEnd>) {
              ended_ = m.epoch == epoch_;
            } else {
              quit = quit || std::holds_alternative<cmd::Quit>(m);
            }
          },
          taken);
    };
    take(*message);
    // Tout ce qui attend déjà avant de produire : l'image suivante arrivée derrière la tête est
    // alors dans pending_, et outputs() peut l'ingérer et la mesurer en avance (next()).
    while (!quit) {
      auto more = inbox_.try_pop();
      if (!more) break;
      take(*more);
    }
    if (quit) return;
    emit(report);
  }
}

// --- Émission vers le ring ---

void RingStage::fail(const ThreadReport& report, const Refusal& refusal) {
  failed_ = true;  // une image refusée arrête la vidéo : l'OSD le dit, main arrête la lecture
  if (refusal.code == RefusalCode::SourceResized) {  // main rouvre la chaîne à la nouvelle taille
    report(refusal);
    return;
  }
  // Fatal pour main par sa clé, le code gardé : DeviceLost dit « relancer » et déclenche la relance (A31-01).
  // L'étage nommé par le refus (C09-01) reste dans la clé : main ne retire que lui.
  Refusal fatal = refusal;
  fatal.key = fatal_stage_key(refusal.key);
  report(fatal);
}

RingFrame RingStage::ring_frame(const Output& produced, std::uint32_t epoch, std::uint32_t slot,
                                std::uint64_t ready, std::int64_t submitted_us) const {
  return RingFrame{.slot = slot,
                   .generation = generation_,
                   .pts_us = produced.pts_us,
                   .left = produced.left,
                   .right = produced.right,
                   .repeated = produced.repeated,
                   .uninterpolated = produced.uninterpolated || gap_,
                   .planned_gap_us = planned_gap_us(front_done_),
                   .debanded = produced.debanded,
                   .graded = produced.graded,
                   .epoch = epoch,
                   .ready_value = ready,
                   .submitted_us = submitted_us,
                   .grain = grain_of(produced)};
}

std::shared_ptr<const Av1Grain> RingStage::grain_of(const Output& produced) const {
  // La source left de l'image si elle attend encore, sinon right ; une image intermédiaire prend le grain de
  // sa première source, l'écran le fait varier d'une image montrée à l'autre.
  for (const SourceId id : {produced.left, produced.right}) {
    const auto found = std::ranges::find_if(pending_, [&](const DecodedFrame& f) { return f.id == id; });
    if (found != pending_.end()) return found->grain;
  }
  return pending_.empty() ? nullptr : pending_.front().grain;
}

bool RingStage::waits_ahead() const {
  const std::size_t wanted = frames_ahead();
  if (wanted == 0) return false;
  // Une image d'une autre époque derrière la tête : l'époque de la tête finit, rien de plus ne viendra.
  for (std::size_t i = 1; i < pending_.size(); ++i) {
    if (pending_[i].epoch != pending_[0].epoch) return false;
  }
  if (pending_.size() > wanted) return false;
  return !(ended_.load() && in_flight_.load() <= pending_.size());  // fin du flux : toutes sont là
}

void RingStage::slot_found() {
  if (slot_wait_since_us_ != 0) {
    const std::int64_t waited = host_now_us() - slot_wait_since_us_;
    ++slot_waits_.count;
    slot_waits_.total_us += waited;
    slot_waits_.longest_us = std::max(slot_waits_.longest_us, waited);
  }
  slot_wait_since_us_ = 0;
}

std::uint32_t RingStage::next_free_slot() const {
  // Un slot rendu tôt ne passe pas devant les autres. Le tour repart après le dernier slot écrit.
  const auto count = static_cast<std::uint32_t>(free_.size());
  for (std::uint32_t k = 0; k < count; ++k) {
    const std::uint32_t slot = (next_slot_ + k) % count;
    if (free_[slot]) return slot;
  }
  return count;
}

void RingStage::emit(const ThreadReport& report) {
  while (!pending_.empty()) {
    if (pending_.front().epoch < epoch_ || failed_) {  // d'avant le Flush, ou étage en échec : jetée
      pending_.pop_front();
      front_outputs_ = 0;
      --in_flight_;
      init_.credit();
      continue;
    }
    const DecodedFrame& frame = pending_.front();
    if (front_outputs_ == 0 && waits_ahead()) return;  // attend les suivantes
    if (front_outputs_ == 0 && pending_.size() > 1 && pending_[1].epoch == frame.epoch &&
        passed(frame, pending_[1])) {
      pending_.pop_front();
      --in_flight_;
      init_.credit();
      continue;
    }
    if (front_outputs_ == 0) {
      auto count = outputs(frame);
      if (count && *count > kMaxOutputs) {
        count = std::unexpected(
            Refusal{RefusalCode::FieldOutOfRange,
                    std::format("{} sorties pour une image, au plus {}", *count, kMaxOutputs)});
      }
      if (!count) {
        fail(report, count.error());
        continue;
      }
      front_outputs_ = std::max(*count, 1U);
      front_done_ = 0;
    }
    while (front_done_ < front_outputs_) {
      const Fate verdict = fate(frame, front_done_);
      if (verdict == Fate::Same) {
        skip(frame, front_done_);
        ++front_done_;
        gap_ = true;
        continue;
      }
      if (verdict == Fate::Late) {
        if (auto ok = late(frame, front_done_); !ok) {
          fail(report, ok.error());
          break;
        }
        ++front_done_;
        // Une sortie manquée après l'écart voulu : la prochaine écrite vient après un vrai manque.
        gap_ = false;
        continue;
      }
      const auto count = static_cast<std::uint32_t>(free_.size());
      const std::uint32_t slot = next_free_slot();
      if (slot == count) {  // attend un SlotFree
        if (slot_wait_since_us_ == 0) {
          slot_wait_since_us_ = host_now_us();
          if (auto ok = before_slot_wait(front_done_); !ok) {
            fail(report, ok.error());
            break;
          }
        }
        return;
      }
      slot_found();
      const std::uint64_t ready = released_[slot] + 1;
      const std::int64_t submitted = host_now_us();
      auto produced = produce(frame, front_done_, slot, released_[slot], ready);
      if (!produced) {
        fail(report, produced.error());
        break;
      }
      const RingFrame ring = ring_frame(*produced, frame.epoch, slot, ready, submitted);
      gap_ = false;
      free_[slot] = false;
      next_slot_ = (slot + 1) % count;
      released_[slot] = ready;  // le slot est écrit : sa prochaine attente part de ready + 1
      ++front_done_;
      if (!init_.ring->try_push(ring)) {
        // Boîte de main pleine : contraire au contrat (borne = slots). Le slot ne reviendra
        // jamais ; l'étage s'arrête en le disant plutôt que de se figer après quelques pertes.
        fail(report, Refusal{RefusalCode::SequenceOrder, "boîte de main pleine : RingFrame perdu"});
        break;
      }
    }
    if (failed_) continue;
    pending_.pop_front();
    front_outputs_ = 0;
    --in_flight_;
    init_.credit();
  }
  slot_wait_since_us_ = 0;  // plus rien n'attend de slot
}

}  // namespace kirari::app::play
