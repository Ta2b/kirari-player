// La réserve dans l'étage gpu (docs/reserve.md, première forme : la VRAM).
//
// Un second décodage du fichier (AheadFeed) court devant la lecture. Quand l'étage attend l'écran
// (before_slot_wait : la chaîne a de la marge), il prend la prochaine image de ce décodage, l'ingère dans sa
// propre fenêtre de TemporalFix et, dès que ses kTemporalFixRadius suivantes y sont, enfile sa passe de
// TemporalFix, puis à l'attente suivante son SPAN, dans un emplacement de la réserve. Ce travail passe sur la
// voie d'avance (gpu::Lane::Ahead), à la plus basse priorité et avec ses propres moteurs (UpscaleSetup::
// ahead_engine…) : le direct passe devant lui à chaque noyau au lieu d'attendre une passe entière.
//
// À son arrivée en tête, une image déjà dans la réserve y reprend son image stabilisée (temporal_settle) et
// sa sortie de SPAN (span_current) : ni passe de TemporalFix ni SPAN. Mêmes images en entrée, mêmes
// moteurs, même fenêtre : la sortie est celle du calcul en direct. Un saut de la lecture vide la réserve et
// relance le second décodage à la nouvelle position.
//
// Première forme : TemporalFix allumé, warp après SPAN (la sortie 4K), ni DistilDRBA, ni Smooth, ni GMFSS.
#include <array>
#include <format>
#include <span>
#include <utility>

#include "app/play/engines/temporal_fix_model.h"
#include "chain/run/upscale_stage.h"
#include "core/log.h"
#include "core/trace.h"

namespace kirari::app::play {
namespace {

constexpr auto kRadius = static_cast<std::size_t>(kTemporalFixRadius);
constexpr auto kFrames = static_cast<std::size_t>(kTemporalFixFrames);

}  // namespace

// --- Mise en place ---

bool UpscaleStage::reserve_possible() const {
  return setup_.ahead != nullptr && temporal_defers() && warps_spanned() && setup_.ahead_engine != nullptr &&
         setup_.ahead_temporal_fix != nullptr &&
         (setup_.temporal_encoder == nullptr) == (setup_.ahead_temporal_encoder == nullptr);
}

std::expected<void, Refusal> UpscaleStage::allocate_reserve() {
  if (!reserve_possible()) return {};
  gpu::Backend& backend = *setup_.backend;
  AheadWork& a = ahead_work_;
  const auto alloc = [&](std::vector<std::unique_ptr<gpu::TensorBuffer>>& into,
                         const gpu::Shape& shape) -> std::expected<void, Refusal> {
    auto tensor = backend.alloc_tensor(gpu::TensorType::F16, shape);
    if (!tensor) return std::unexpected(std::move(tensor.error()));
    into.push_back(std::move(*tensor));
    return {};
  };
  // La fenêtre : les sept images d'une passe et une de jeu.
  a.temporal.window = TemporalWindow(kFrames + 1);
  a.temporal.inputs = temporal_.inputs;
  for (std::size_t i = 0; i < kFrames + 1; ++i) {
    if (auto ok = alloc(a.temporal.rgb, rgb_[0]->tensor().shape); !ok) return ok;
    if (temporal_.features.empty()) continue;
    if (auto ok = alloc(a.temporal.features, temporal_.features[0]->tensor().shape); !ok) return ok;
  }
  std::vector<std::unique_ptr<gpu::TensorBuffer>> stage;
  if (auto ok = alloc(stage, rgb_[0]->tensor().shape); !ok) return ok;
  if (auto ok = alloc(stage, spanned_[0]->tensor().shape); !ok) return ok;
  a.stage_in = std::move(stage[0]);
  a.stage_out = std::move(stage[1]);
  for (std::size_t i = 0; i < kReserveFrames; ++i) {
    if (auto ok = alloc(a.rgb, rgb_[0]->tensor().shape); !ok) return ok;
    if (auto ok = alloc(a.spanned, spanned_[0]->tensor().shape); !ok) return ok;
  }
  a.reserve = SpanReserve(kReserveFrames);
  a.feed = setup_.ahead;
  a.active = true;
  log_channel("gpu")->info("réserve : {} images d'avance (TemporalFix et SPAN), second décodage",
                           kReserveFrames);
  return {};
}

// --- Arrivée d'une image en tête ---

void UpscaleStage::reserve_arrive(const DecodedFrame& frame) {
  AheadWork& a = ahead_work_;
  a.hit.reset();
  if (!a.active || frame.pts_us == kNoPts) return;
  // Début ou saut : le second décodage repart de cette image, la réserve et sa fenêtre sont vidées.
  if (!a.started || frame.epoch != a.live_epoch) {
    a.started = true;
    a.live_epoch = frame.epoch;
    a.feed->restart(++a.epoch, frame.pts_us);
    a.reserve.clear();
    a.temporal.window.clear();
    a.waiting.clear();
    a.spanning.reset();
  }
  a.head_pts = frame.pts_us;
  a.reserve.release_before(frame.pts_us, a.epoch);
  a.hit = a.reserve.find(frame.pts_us, a.epoch);
}

// --- Calcul d'avance ---

std::expected<void, Refusal> UpscaleStage::reserve_step() {
  AheadWork& a = ahead_work_;
  if (!a.active || !a.started || (a.reserve.full() && !a.spanning)) return {};
  KIRARI_TRACE("reserve");
  const gpu::Lane back = lane_;
  use_lane(gpu::Lane::Ahead);  // sous le direct ; la tête attend ce qu'elle lit (gpu/lanes.h)
  const gpu::IngestSpec spec{.reduce = setup_.live ? setup_.live->reduction() : gpu::Reduction{}};
  // Un refus éteint la réserve, pas la lecture : l'étage calcule alors en direct.
  const auto off = [&](const Refusal& refusal) {
    log_channel("gpu")->warn("réserve éteinte : {}", refusal.detail);
    a.active = false;
    a.reserve.clear();
    use_lane(back);
    return std::expected<void, Refusal>{};
  };
  // Second demi-pas : SPAN de l'image stabilisée au pas d'avant, si la tête ne l'a pas dépassée entre-temps.
  if (auto s = std::exchange(a.spanning, std::nullopt)) {
    if (!a.reserve.holds(s->pts_us, a.epoch)) {
      use_lane(back);
      return {};
    }
    const kernels::Filter area = kernels::Filter::Area;
    gpu::KernelOps& ops = *setup_.backend->kernels();
    std::array in{a.stage_in->tensor()};
    std::array out{a.stage_out->tensor()};
    auto ok = ops.resample(a.rgb[s->slot]->tensor(), area, in[0]);
    if (ok) ok = setup_.backend->enqueue(*setup_.ahead_engine, std::span<const gpu::Tensor>(in), out);
    if (ok) ok = ops.resample(out[0], area, a.spanned[s->slot]->tensor());
    if (!ok) return off(ok.error());
    a.reserve.ready(s->slot);
    ++a.computed;
    use_lane(back);
    return {};
  }
  while (a.waiting.size() <= kRadius) {
    std::optional<DecodedFrame> f = a.feed->pop();
    if (!f) break;
    if (f->epoch != a.epoch || f->pts_us == kNoPts || f->width != setup_.source_width ||
        f->height != setup_.source_height)
      continue;
    const std::size_t raw = a.temporal.window.claim(*f, spec.reduce, false);
    auto debanded = ingest_plain(*f, spec, a.temporal.rgb[raw]->tensor());
    if (!debanded) return off(debanded.error());
    a.temporal.window.set_debanded(raw, *debanded);
    if (setup_.ahead_temporal_encoder != nullptr) {
      std::array in{a.temporal.rgb[raw]->tensor()};
      std::array out{a.temporal.features[raw]->tensor()};
      if (auto ok = setup_.backend->enqueue(*setup_.ahead_temporal_encoder, in, out); !ok)
        return off(ok.error());
    }
    a.waiting.push_back({.id = f->id, .pts_us = f->pts_us, .raw = raw});
  }
  if (a.waiting.size() <= kRadius) {
    use_lane(back);
    return {};
  }
  const AheadWork::Waiting center = a.waiting.front();
  a.waiting.pop_front();
  const TemporalWindow::Raw& kept = a.temporal.window.raw(center.raw);
  const auto slot = center.pts_us > a.head_pts && kept.filled && kept.id == center.id
                        ? a.reserve.claim(center.pts_us, a.epoch)
                        : std::nullopt;
  if (!slot) {  // déjà passée, ou plus dans la fenêtre
    use_lane(back);
    return {};
  }
  const std::array<std::size_t, kTemporalFixFrames> chosen = a.temporal.window.window(center.raw);
  std::array<gpu::Tensor, std::size_t{2} * kTemporalFixFrames> slots{};
  const std::span<gpu::Tensor> inputs(slots.data(), setup_.ahead_temporal_fix->input_names().size());
  for (std::size_t k = 0; k < inputs.size(); ++k) {
    const std::size_t at = a.temporal.inputs[k];
    inputs[k] = at < kFrames ? a.temporal.rgb[chosen[at]]->tensor()
                             : a.temporal.features[chosen[at - kFrames]]->tensor();
  }
  std::array stabilized{a.rgb[*slot]->tensor()};
  if (auto ok = setup_.backend->enqueue(*setup_.ahead_temporal_fix, inputs, stabilized); !ok)
    return off(ok.error());
  a.spanning = AheadWork::Spanning{.slot = *slot, .pts_us = center.pts_us};
  use_lane(back);
  return {};
}

void UpscaleStage::log_reserve() const {
  const AheadWork& a = ahead_work_;
  if (a.reserve.capacity() == 0) return;
  log_channel("gpu")->info(
      "réserve : {} images calculées d'avance, {} reprises en tête, {} inutiles (dessin tenu repris)",
      a.computed, a.taken, a.unused);
}

}  // namespace kirari::app::play
