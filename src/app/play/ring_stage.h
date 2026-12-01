// Thread gpu de la tranche verticale : une image décodée → une ou plusieurs sorties (RIFE : les
// images intermédiaires, puis elle) → un slot du ring et un RingFrame au thread main chacune.
// Le contrôle de flux et le protocole des slots (core/ring.h) sont ici ; ce que deviennent les
// images (interpolation, agrandissement, simple copie) est l'affaire d'une sous-classe.
//
// Il tient la place du thread du module gpu (Program, ordonnancements S0 à S3) le temps qu'il
// arrive.
//
// Contrôle de flux : au plus kMaxFrames images en vol (dans la boîte ou en attente d'un slot), plus celles
// qu'une sous-classe lit en avance au-delà de la suivante (extra_frames) ; try_push refuse au-delà, et chaque
// image sortie rend un Credit au thread source.
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <expected>
#include <stop_token>
#include <thread>
#include <vector>

#include "app/play/pipeline.h"
#include "app/play/video_stage.h"
#include "core/cadence.h"
#include "core/frame.h"
#include "core/inbox.h"
#include "core/messages.h"
#include "core/ring.h"

namespace kirari::app::play {

class RingStage : public VideoStage, public FrameSink {
 public:
  static constexpr std::size_t kMaxFrames = 4;
  // Une paire de l'accumulateur de cadence au plus (×10) : au-delà, outputs() est refusé.
  static constexpr auto kMaxOutputs = static_cast<std::uint32_t>(core::kMaxInstantsPerPair);

  RingStage(const RingStage&) = delete;
  RingStage& operator=(const RingStage&) = delete;
  ~RingStage() override;

  FrameSink& frames() override { return *this; }
  bool try_push(DecodedFrame&& frame) override;
  bool post(const SlotFree& free) override { return inbox_.try_push(SlotFree{free}); }
  bool post(const Flush& flush) override { return inbox_.try_push(Flush{flush}); }
  bool post(const Command& command) override { return inbox_.try_push(Command{command}); }
  bool post(const StreamEnd& end) override { return inbox_.try_push(StreamEnd{end}); }
  // Les RingFrame partent dans la boîte de main avant que l'image quitte in_flight_.
  bool idle() const override {
    const std::size_t frames = in_flight_.load();
    return frames == 0 || (frames <= frames_ahead() && !ended_.load());
  }
  // Les images en vol au plus : kMaxFrames, plus extra_frames.
  std::size_t max_frames() const { return max_frames_; }

 protected:
  // slots : nombre de slots du ring ; generation : celle du ring. extra_frames : images en vol en plus de
  // kMaxFrames, pour une sous-classe qui lit plus d'une image en avance (frames_ahead).
  RingStage(VideoStageInit init, std::uint32_t slots, std::uint32_t generation, std::size_t extra_frames = 0);
  // Lance le thread ; à appeler à la fin du constructeur de la sous-classe.
  std::expected<void, Refusal> start(std::string_view name);
  // Arrête le thread et l'attend : le destructeur de chaque sous-classe l'appelle d'abord,
  // car le thread appelle produce() tant qu'il tourne.
  void stop();
  // Ce qu'une sortie montre : son instant et les sources qui l'encadrent.
  struct Output {
    std::int64_t pts_us = 0;
    SourceId left;
    SourceId right;
    std::int64_t t_num = 0;  // RingFrame : 0 pour une source, fraction de la paire sinon
    std::int64_t t_den = 1;
    bool uninterpolated = false;  // RingFrame::uninterpolated
    bool debanded = false;        // RingFrame::debanded
    bool graded = false;          // RingFrame::graded
    bool repeated = false;        // RingFrame::repeated : copie d'une image déjà calculée
  };
  // Nombre de sorties de frame (1 à kMaxOutputs), décidé une fois quand elle arrive en tête ;
  // par défaut 1. Un refus arrête la vidéo comme un refus de produce, et plus de kMaxOutputs aussi.
  virtual std::expected<std::uint32_t, Refusal> outputs(const DecodedFrame& /*frame*/) { return 1U; }
  // Les images que l'image en tête attend derrière elle avant outputs : 1 pour DistilDRBA, qui lit l'image
  // d'après la paire (une image de retard), plus pour le Smooth, qui cherche la fin d'un dessin tenu ; 0 par
  // défaut. next(k) les donne pendant outputs et produce : la k-ième après la tête, de la même époque, ou
  // nullptr (époque qui finit avant elle, fin du flux). Sans elles, l'image en tête est produite quand une
  // image d'une autre époque attend derrière, ou à StreamEnd.
  virtual std::size_t frames_ahead() const { return 0; }
  // Vrai : frame, en tête et pas encore produite, est déjà passée (next, la suivante de la même
  // époque, est due) ; elle est sautée sans calcul, et la sous-classe oublie ce qui la supposait.
  // Une chaîne plus lente que la source montre ainsi moins d'images au lieu de retenir la source,
  // et avec elle le son et l'horloge. Par défaut : jamais (export).
  virtual bool passed(const DecodedFrame& /*frame*/, const DecodedFrame& /*next*/) { return false; }
  const DecodedFrame* next(std::size_t k = 1) const {
    if (k == 0 || pending_.size() <= k) return nullptr;
    for (std::size_t i = 1; i <= k; ++i) {
      if (pending_[i].epoch != pending_[0].epoch) return nullptr;
    }
    return &pending_[k];
  }
  // Le destin d'une sortie : Write l'écrit dans un slot, Same la laisse telle que l'écran la montre déjà
  // (aucun slot, aucun RingFrame) ; la sortie suivante qui s'écrit porte alors uninterpolated, car l'écart
  // qui la précède n'est pas un manque. Late (Rapide à pas constant, chantier 7.6) : l'instant serait passé
  // quand l'image paraîtrait ; ni calculé ni écrit, il manque bien (late() à la place de produce).
  enum class Fate : std::uint8_t { Write, Same, Late };
  virtual Fate fate(const DecodedFrame& /*frame*/, std::uint32_t /*output*/) { return Fate::Write; }
  // Appelée à la place de produce pour une sortie Same : la sous-classe tient ses comptes à jour.
  virtual void skip(const DecodedFrame& /*frame*/, std::uint32_t /*output*/) {}
  // Appelée à la place de produce pour une sortie Late ; un refus arrête la vidéo comme un refus de produce.
  virtual std::expected<void, Refusal> late(const DecodedFrame& /*frame*/, std::uint32_t /*output*/) {
    return {};
  }
  // Une sortie jugée Write dont aucun slot n'est libre : une fois au début de l'attente.
  virtual std::expected<void, Refusal> before_slot_wait(std::uint32_t /*output*/) { return {}; }
  // Une image attend un slot depuis plus de kHealthAfterUs : l'appareil est-il encore là (étape 11.5) ? Un
  // refus (DeviceLost) arrête la vidéo comme un refus de produce, au lieu d'attendre un SlotFree qui ne
  // viendra pas. Par défaut : rien à vérifier.
  static constexpr std::int64_t kHealthAfterUs = 200'000;
  virtual std::expected<void, Refusal> health() { return {}; }
  // Mode Rapide : l'écart de pts planifié de la sortie output depuis l'instant d'avant
  // (RingFrame::planned_gap_us) ; 0 par défaut, inconnu.
  virtual std::int64_t planned_gap_us(std::uint32_t /*output*/) const { return 0; }
  // Écrit la sortie output (0 ≤ output < outputs(frame)) dans le slot : attendre wait_value côté
  // GPU, signaler signal_value (impaire).
  virtual std::expected<Output, Refusal> produce(const DecodedFrame& frame, std::uint32_t output,
                                                 std::uint32_t slot, std::uint64_t wait_value,
                                                 std::uint64_t signal_value) = 0;
  // Les attentes d'un slot libre avant une écriture (l'écran ne rendait pas assez vite) : nombre, total et
  // plus longue, pour le journal de fin. Lues par le thread gpu seulement.
  struct SlotWaits {
    std::uint64_t count = 0;
    std::int64_t total_us = 0;
    std::int64_t longest_us = 0;
  };
  const SlotWaits& slot_waits() const { return slot_waits_; }

 private:
  // Un slot s'est libéré pour l'image en tête : son attente, s'il y en a eu une, compte (slot_waits).
  void slot_found();
  using StageInbox = Inbox<DecodedFrame, SlotFree, Command, Flush, StreamEnd>;
  void run(const std::stop_token& stop, const ThreadReport& report);
  void emit(const ThreadReport& report);
  std::uint32_t next_free_slot() const;
  RingFrame ring_frame(const Output& produced, std::uint32_t epoch, std::uint32_t slot, std::uint64_t ready,
                       std::int64_t submitted_us) const;
  void fail(const ThreadReport& report, const Refusal& refusal);

  // Vrai : l'image en tête attend encore des images derrière elle (frames_ahead).
  bool waits_ahead() const;

  VideoStageInit init_;
  std::uint32_t generation_;
  std::size_t max_frames_;
  StageInbox inbox_;
  std::atomic<std::size_t> in_flight_{0};
  std::atomic<bool> ended_{false};  // StreamEnd reçu pour l'époque courante : plus d'image à venir
  // Possédé par le thread gpu.
  std::deque<DecodedFrame> pending_;
  std::uint32_t front_outputs_ = 0;      // sorties de l'image en tête ; 0 : pas encore décidé
  std::uint32_t front_done_ = 0;         // sorties déjà écrites ou laissées telles (Same)
  bool gap_ = false;                     // une sortie Same précède : la prochaine écrite porte uninterpolated
  std::vector<std::uint64_t> released_;  // dernière valeur rendue par slot (0 au premier tour)
  std::vector<bool> free_;
  std::uint32_t next_slot_ = 0;  // le prochain slot essayé : les slots sont pris tour à tour
  std::uint32_t epoch_ = 0;
  bool failed_ = false;
  std::int64_t slot_wait_since_us_ = 0;  // l'image en tête attend un slot depuis cet instant ; 0 : non
  SlotWaits slot_waits_;
  std::jthread thread_;
};

}  // namespace kirari::app::play
