// Économies de l'étage gpu (upscale_stage.h) d'une paire à l'autre.
//
// Mesures en avance : trois images de travail tournent sans copie, la précédente et l'image en
// cours (rgb_), et la suivante (ahead_) ingérée dès qu'elle attend derrière l'image en cours
// (RingStage::next). Ses mesures contre l'image en cours sont enfilées avant RIFE et SPAN de la
// paire en cours : à son tour, scores_take n'attend qu'elles.
//
// Entrée de RIFE : les images de la paire une fois, sur la voie des mesures et dans l'autre des deux
// entrées, puis l'instant seul pour les autres instants.
#include <memory>
#include <span>
#include <utility>

#include "app/play/effect_book.h"
#include "app/play/pair_marks.h"
#include "app/play/upscale_stage.h"
#include "core/log.h"
#include "core/trace.h"
#include "kernels/spec/detect.h"

namespace kirari::app::play {

std::expected<void, Refusal> UpscaleStage::allocate_ahead() {
  gpu::Backend& backend = *setup_.backend;
  const auto alloc = [&](std::unique_ptr<gpu::TensorBuffer>& into, int width,
                         int height) -> std::expected<void, Refusal> {
    auto tensor = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, 3, height, width}});
    if (!tensor) return std::unexpected(std::move(tensor.error()));
    into = std::move(*tensor);
    return {};
  };
  if (auto ok = alloc(ahead_.rgb, setup_.work_width, setup_.work_height); !ok) return ok;
  if (small_[0]) {
    if (auto ok = alloc(ahead_.small, setup_.rife_width, setup_.rife_height); !ok) return ok;
  }
  // Plan par plan : l'étage part sous RIFE (drba() faux), les tampons de DistilDRBA s'ajoutent ici.
  if (setup_.drba_by_shot) {
    if (auto ok = allocate_drba(); !ok) return ok;
  }
  return smooth_possible() ? allocate_smooth() : std::expected<void, Refusal>{};
}

bool UpscaleStage::take_ahead(const DecodedFrame& frame, const gpu::IngestSpec& spec) {
  const bool ready = ahead_.id == frame.id && ahead_.epoch == frame.epoch && ahead_.reduce == spec.reduce;
  ahead_.id.reset();
  adopt_gmfss_ahead(frame, ready);
  if (!ready) {
    ahead_.ticket = 0;
    return false;
  }
  // L'ancien tampon de rgb_[current_] (l'image d'avant la précédente) recevra la suivante.
  std::swap(rgb_[current_], ahead_.rgb);
  debanded_ = ahead_.debanded;
  if (ahead_.small) std::swap(small_[current_], ahead_.small);
  return true;
}

std::expected<bool, Refusal> UpscaleStage::ingest_plain(const DecodedFrame& frame, gpu::IngestSpec spec,
                                                        const gpu::Tensor& rgb) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  spec.deband = wants_deband() && ops.debands_on_ingest();
  if (auto ok = ops.ingest(frame, spec, rgb); !ok) return std::unexpected(std::move(ok.error()));
  return spec.deband ? std::expected<bool, Refusal>{true} : deband_source(rgb);
}

std::expected<bool, Refusal> UpscaleStage::deband_source(const gpu::Tensor& rgb) {
  if (!wants_deband()) return false;
  auto ok = setup_.backend->kernels()->deband(rgb);
  if (ok) return true;
  if (ok.error().code != RefusalCode::FormatUnsupported) return std::unexpected(std::move(ok.error()));
  deband_op_ = false;  // l'écran débande à la place
  return false;
}

std::expected<gpu::PairScores, Refusal> UpscaleStage::pair_scores() {
  KIRARI_TRACE("rife.scores");
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (auto taken = std::exchange(ahead_taken_, std::nullopt);
      taken && previous_ && taken->first == previous_->id)
    return taken->second;  // Smooth : relues en avance
  const std::uint64_t ticket = std::exchange(ahead_.ticket, 0);
  if (ticket != 0 && previous_ && ahead_.left == previous_->id) {
    if (auto taken = ops.scores_take(ticket)) return taken;
  }
  return ops.scores_now(rife_source(current_ ^ 1U), rife_source(current_));
}

bool UpscaleStage::next_pair_measured() const {
  if (setup_.live == nullptr) return true;
  if (setup_.live->hidden()) return false;
  if (setup_.live->free_active()) return true;
  const Factor factor = setup_.live->factor_now();
  return factor.num > factor.den;
}

bool UpscaleStage::motion_direct(float t) const {
  if (!by_motion() || !flow_max_async_ || (setup_.live && setup_.live->keep_poses())) return false;
  if (setup_.gmfss.use == GmfssUse::Middle)
    return false;  // le mélange mesure chaque paire (upscale_gmfss.cpp)
  return (strong_motion_ && intermediates_ > 1) || (intermediates_ == 1 && t != 0.5F);
}

std::expected<void, Refusal> UpscaleStage::look_ahead(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                      bool always_scores) {
  const DecodedFrame* after = next();
  if (after == nullptr || after->width != setup_.source_width || after->height != setup_.source_height)
    return {};
  // Déjà ingérée en avance plus tôt dans cette paire (Smooth) : rien à refaire.
  if (ahead_.id == after->id && ahead_.epoch == after->epoch && ahead_.reduce == spec.reduce) return {};
  gpu::KernelOps& ops = *setup_.backend->kernels();
  auto debanded = ingest_source(*after, spec, ahead_.rgb->tensor());
  if (!debanded) return std::unexpected(std::move(debanded.error()));
  ahead_.debanded = *debanded;
  if (ahead_.small) {
    if (auto ok = ops.ingest(*after, gpu::IngestSpec{}, ahead_.small->tensor()); !ok) return ok;
  }
  ahead_.id = after->id;
  ahead_.epoch = after->epoch;
  ahead_.reduce = spec.reduce;
  ahead_.ticket = 0;
  // La carte de (frame, after), relue quand after sera l'image en cours (scene_map.h) ; jamais d'une époque à
  // l'autre.
  if (after->epoch == frame.epoch)
    scene_.start(ops, rgb_[current_]->tensor(), ahead_.rgb->tensor(), frame.id, after->id, frame.epoch);
  if (effect_lookahead_) return {};  // ce chemin facultatif n'ajoute aucune mesure synchrone de la paire
  if (!ahead_scores_ || !(always_scores || reuse_.measures_pairs() || next_pair_measured())) return {};
  const gpu::Tensor& next_source = ahead_.small ? ahead_.small->tensor() : ahead_.rgb->tensor();
  auto ticket = ops.scores_start(rife_source(current_), next_source);
  if (!ticket) {
    if (ticket.error().code != RefusalCode::FormatUnsupported)
      return std::unexpected(std::move(ticket.error()));
    ahead_scores_ = false;  // l'ingestion en avance sert encore
    return {};
  }
  ahead_.ticket = *ticket;
  ahead_.left = frame.id;
  return {};
}

std::expected<void, Refusal> UpscaleStage::prepare_rife_input() {
  // Le premier instant que RIFE estimera : le milieu pour la variante mouvement, sauf si le
  // mouvement fort de la paire précédente le fait sauter (direct_run_, décidé au premier instant ;
  // rife_time corrige une prévision fausse).
  const bool direct = motion_direct(instants_[0].t);
  const float t = by_motion() && !direct ? 0.5F : instants_[0].t;
  rife_pair_ = (rife_pair_ + 1) % copies_;
  // Échelle par paire : une paire forte prise d'emblée à chaque instant passe au second RIFE (run_strong).
  if (direct && strong_motion_ && halves()) return fill_half_input(t);
  return write_rife_pair(t);
}

std::expected<void, Refusal> UpscaleStage::write_rife_pair(float t) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const gpu::Tensor& a = rife_source(current_ ^ 1U);
  const gpu::Tensor& b = smooth_first_ ? smooth_b_rife() : rife_source(current_);
  std::expected<void, Refusal> ok;
  bool written = false;
  if (rife_mesh_[rife_pair_] && rife_pair_op_) {
    ok = ops.rife_pair(a, b, t, rife_in());
    written = ok || ok.error().code != RefusalCode::FormatUnsupported;
    if (!written) rife_pair_op_ = false;
  }
  if (!written) {
    ok = ops.rife_input(a, b, t, rife_in());
    rife_mesh_[rife_pair_] = ok.has_value();
  }
  // B lissée n'est pas la source current_ : son encodage ne servira pas de A à la paire suivante.
  rife_in_images_[rife_pair_] = {ok ? source_serial_[current_ ^ 1U] : 0U,
                                 ok && !smooth_first_ ? source_serial_[current_] : 0U};
  rife_in_pair_ = ok.has_value();
  rife_in_t_ = t;
  return ok;
}

std::expected<void, Refusal> UpscaleStage::fill_rife_input(float t) {
  KIRARI_TRACE("rife.pair");
  if (rife_in_pair_ && rife_in_t_ == t) return {};
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (rife_in_pair_ && rife_time_) {
    auto ok = ops.rife_time(rife_in(), t);
    if (ok) rife_in_t_ = t;
    if (ok || ok.error().code != RefusalCode::FormatUnsupported) return ok;
    rife_time_ = false;
  }
  return write_rife_pair(t);
}

namespace {
constexpr std::uint64_t kDisagreementsLogged = 100;  // désaccords écrits au journal, les premiers
}  // namespace

// 8.7 : les plans de la pré-analyse décident quand ils couvrent la paire ; RIFE ne fait que signaler, et ne
// l'emporte sur « même plan » que par une coupe isolée (CutBurst, rife_plan.h).
void UpscaleStage::judge_cuts(const DecodedFrame& frame, PairFacts& facts) {
  // Tri des paires (rife_triage.h) : RIFE et GMFSS (seul : par la caméra ; le mélange : sans clé sur une
  // paire fondue), pas DistilDRBA (une image de retard : le warp ne lit pas la paire triée ici).
  facts.flow_triage = setup_.pair_triage && !drba();
  if (!setup_.live || !previous_ || !facts.scores || previous_->pts_us == kNoPts || frame.pts_us == kNoPts)
    return;
  facts.known_cut = setup_.live->cuts().cut_between(previous_->pts_us, frame.pts_us);
  facts.cut_burst = cut_burst_.after_cut(previous_->pts_us);
  const bool measured = measured_cut(facts);
  cut_burst_.note(previous_->pts_us, measured);
  if (!facts.known_cut || *facts.known_cut == measured) return;
  if (!*facts.known_cut && facts.cut_burst)
    ++burst_cuts_;  // « même plan » contre une coupe en rafale : écartée
  // Les premiers au journal : de quoi juger à l'image qui a raison.
  if (++cut_disagreements_ <= kDisagreementsLogged)
    log_channel("gpu")->info("coupes : désaccord {:.3f} s → {:.3f} s, plans : {}, RIFE : {} (score {:.3f})",
                             static_cast<double>(previous_->pts_us) / 1e6,
                             static_cast<double>(frame.pts_us) / 1e6, *facts.known_cut ? "coupe" : "plan",
                             *facts.known_cut ? "plan" : "coupe", facts.scores->scene_score);
}

void UpscaleStage::count_measured(const PairFacts& facts) {
  if (facts.factor > 1) {  // les compteurs ne bougent que pour une paire qui interpole
    ++pairs_;
    if (setup_.live) setup_.live->count_pair();
  }
  if (pair_cut(facts)) {
    forget_motion();
    ++cuts_;
    if (setup_.live) {
      setup_.live->count_cut();
      setup_.live->auto_cut(host_now_us());
      setup_.live->free_cut(host_now_us());
    }
  } else if (facts.scores && kernels::is_held(facts.scores->worst_block)) {
    ++held_;
    if (setup_.live) setup_.live->count_held();
  }
}

// Une paire du Rapide : ses images entrent dans la cadence (FreeRate) et dans le compte de « Couper
// l'interpolation si la carte ne suit pas » (motion_cut.h) : une paire qui bouge doit au moins une
// image interpolée. Une coupe ou un dessin tenu n'en doivent pas ; une paire réduite à sa source parce que
// RIFE est en retard (l'écart du Rapide, ou N = 1 du pas constant) en doit une sans la porter.
void UpscaleStage::count_free(const PairFacts& facts, int written, bool source_only) {
  if (written > 0) setup_.live->free_produced(written, host_now_us());
  if (intermediates_ > 0) {
    setup_.live->count_owed(intermediates_);
    return;
  }
  const bool by_design = facts.scores && (pair_cut(facts) || kernels::is_held(facts.scores->worst_block));
  if (source_only && !by_design) setup_.live->count_owed(0);
}

void UpscaleStage::mark_pair(const DecodedFrame& frame, const PairFacts& facts) {
  if (setup_.live == nullptr || !setup_.live->pair_marks_on() || !facts.scores || !previous_) return;
  const bool cut = pair_cut(facts);
  if (!cut && !kernels::is_held(facts.scores->worst_block)) return;  // une paire qui bouge : rien à montrer
  if (previous_->pts_us == kNoPts || frame.pts_us == kNoPts) return;
  const PairMark mark{.epoch = frame.epoch,
                      .from_us = previous_->pts_us,
                      .to_us = frame.pts_us,
                      .verdict = cut ? PairVerdict::Cut : PairVerdict::Held};
  setup_.live->pair_marks().add(mark);
  log_channel("gpu")->info("{}", pair_mark_line(mark, *facts.scores, facts.known_cut, useful_area_));
}

namespace {

// Le supplément HDR est une preuve de b, pas une classe du dessin a. Ne jamais recycler une carte
// relue en retard pour une autre paire. Sans carte, seule la coupe ou l'identité exacte de a et b se note.
void note_effects(LiveSettings& live, const SceneMap& map, SourceId left, std::int64_t from_us,
                  const DecodedFrame& b, const PairFacts& facts, int width, int height, bool cut,
                  bool input_matches) {
  if (!live.effect_highlights() || !facts.same_epoch || from_us == kNoPts || b.pts_us == kNoPts ||
      b.pts_us <= from_us)
    return;
  const kernels::SceneMotion* scene = facts.scene ? &*facts.scene : nullptr;
  std::span<const std::uint8_t> current_brightening;
  if (input_matches && !b.corrupt && scene != nullptr && map.latest() && map.latest()->left == left &&
      map.latest()->right == b.id && map.latest()->epoch == b.epoch)
    current_brightening = map.latest()->effect_brightening;
  // PairScores::identical ne compare que la luma (parfois réduite) : deux dessins isoluminants peuvent
  // différer. Seule l'identité de la source, jamais une simple égalité de luminance, préserve le guide.
  const bool same_source = input_matches && !b.corrupt && left == b.id;
  auto tiles =
      effect_tiles_for_pair(scene, width, height, facts.gap_us, cut, current_brightening, same_source);
  if (!tiles) return;
  live.effect_book().add(EffectNote{.epoch = b.epoch,
                                    .from_us = from_us,
                                    .to_us = b.pts_us,
                                    .left = left,
                                    .right = b.id,
                                    .tiles = std::make_shared<const render::EffectTiles>(std::move(*tiles))});
}

}  // namespace

// La carte de la scène de la paire (previous_, frame), lancée en avance avec RIFE et GMFSS (look_ahead) et
// avec DistilDRBA (drba_next). Sinon (sans interpolation, image suivante pas encore décodée), la paire est
// lancée ici et sa carte n'arrive qu'à l'image suivante (SceneMap::latest) ; rgb_[current_ ^ 1U] tient alors
// previous_ dans les trois cas (next_source, take_ahead, drba_arrive). D'une époque à l'autre : ni carte ni
// lancement.
PairFacts& UpscaleStage::scene_pair(const DecodedFrame& frame, PairFacts& facts, bool effect_input_matches,
                                    ScenePairRead* read, SceneWaitBudget wait) {
  if (!previous_ || !facts.same_epoch) return facts;
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const bool cut = pair_cut(facts);
  if (!effect_input_matches)
    wait = {.reason = "recette changée"};
  else if (!scene_.on())
    wait = {.reason = "carte inactive"};
  else if (cut || frame.corrupt)
    wait = {.reason = cut ? "coupe" : "source corrompue"};
  // La paire enjambe une coupe : sa carte ne dit rien, la suivante repart sans indices.
  if (scene_.on()) {
    if (!effect_input_matches) {
      // Le b anticipé n'est plus celui effectivement utilisé : ne pas laisser son ancienne luma
      // servir de a à NVOF, ni sa carte/sa caméra entraîner un consommateur de la nouvelle recette.
      scene_.invalidate_input();
      facts.scene.reset();
      if (read != nullptr) *read = {ScenePairRead::State::InputChanged, 0};
    } else {
      if (cut) scene_.cut(previous_->id, frame.id, frame.epoch);
      facts.scene = scene_.for_pair(ops, previous_->id, frame.id, frame.epoch, read, wait.granted_us);
    }
  }
  if (setup_.scene_map_wait_us > 0 && read != nullptr) {
    const std::string_view reason = !effect_input_matches ? "recette changée"
                                    : !scene_.on()        ? "carte inactive"
                                                          : wait.reason;
    log_channel("gpu")->info(
        "admission carte exacte (essai) {}:{}@{}→{}@{} ticket {} : budget {}/{} µs ({}), attente {} µs, "
        "admission {} µs, {} sondages, expiration {}, résultat {}",
        frame.epoch, previous_->id.value, previous_->pts_us, frame.id.value, frame.pts_us, read->ticket,
        wait.granted_us, setup_.scene_map_wait_us, reason, read->waited_us, read->admission_us,
        read->wait_polls, read->wait_expired, read->name());
  }
  if (!effect_input_matches) layers_.forget();
  if (setup_.live != nullptr) {
    note_effects(*setup_.live, scene_, previous_->id, previous_->pts_us, frame, facts,
                 setup_.work_width > 0 ? setup_.work_width : setup_.source_width,
                 setup_.work_height > 0 ? setup_.work_height : setup_.source_height, cut,
                 effect_input_matches);
  }
  // Un refus NVOF interdit tout lancement, mais pas la note de coupe qui efface l'éclat du plan d'avant.
  if (!scene_.on() || !effect_input_matches) return facts;
  // Avec l'image suivante déjà là, look_ahead ou drba_next lance (frame, suivante) plus loin dans cette
  // image : lancer aussi (previous_, frame) en retard, pour latest() seulement, prendrait NVOF à la paire à
  // l'heure (passage 9 : 460 paires sautées sur 473, chacune lancée en retard faisant sauter la suivante).
  const DecodedFrame* after = looks_ahead() || drba() ? next() : nullptr;
  const bool ahead_due = after != nullptr && after->epoch == frame.epoch &&
                         after->width == setup_.source_width && after->height == setup_.source_height;
  if (!ahead_due && !scene_.started(previous_->id, frame.id, frame.epoch)) {
    scene_.start(ops, rgb_[current_ ^ 1U]->tensor(), rgb_[current_]->tensor(), previous_->id, frame.id,
                 frame.epoch);
  }
  return facts;
}

}  // namespace kirari::app::play
