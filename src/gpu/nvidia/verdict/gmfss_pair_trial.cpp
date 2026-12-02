// L'essai au chargement de la paire native de GMFSS (GmfssPairEngine::try_native, docs/moteurs.md) : le
// FeatureNet et le MetricNet natifs réglés au banc, puis deux images de test, la seconde décalée de quelques
// pixels, passent par le moteur TensorRT de la paire entière et par le flot et les réseaux natifs ; le choix
// des sommes de chaque réseau est celui de gmfss_trial.h, chacune des quatorze sorties jugée à part, l'écart
// rapporté à son étendue (au moins 1 : les caractéristiques et les flots ne sont pas des images).
#include <algorithm>
#include <array>
#include <chrono>
#include <cuda_fp16.h>
#include <format>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/gmflow/pair_flow_net.h"
#include "gpu/nvidia/nets/gmfss/engine.h"
#include "gpu/nvidia/nets/gmfss/mix.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/verdict/fixed_choice.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"
#include "gpu/nvidia/verdict/gmfss_trial.h"

namespace kirari::gpu::cuda {
namespace {

std::size_t elements(const Shape& shape) {
  std::size_t count = 1;
  for (const std::int64_t d : shape.dims) count *= static_cast<std::size_t>(d);
  return count;
}

// frames : l'image A aux trois premiers plans, B (A décalée de 4 pixels) aux trois suivants.
std::vector<__half> test_frames(const Shape& shape) {
  const auto h = static_cast<int>(shape.dims[2]);
  const auto w = static_cast<int>(shape.dims[3]);
  std::vector<__half> out(elements(shape));
  std::size_t at = 0;
  for (int plane = 0; plane < static_cast<int>(shape.dims[1]); ++plane)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        out[at++] = __float2half(gmfss_trial::drawing(static_cast<float>(x), static_cast<float>(y), plane % 3,
                                                      plane < 3 ? 0.F : 4.F));
  return out;
}

std::expected<std::vector<__half>, Refusal> read_output(const Tensor& output) {
  std::vector<__half> host(elements(output.shape));
  if (auto ok =
          cuda_check(cudaMemcpy(host.data(), fused_address(output), host.size() * 2, cudaMemcpyDeviceToHost),
                     "GMFSS natif : copie de l'essai");
      !ok)
    return std::unexpected(std::move(ok.error()));
  return host;
}

std::unexpected<Refusal> drain_failed_flow_trial(cudaStream_t stream, Refusal error) {
  // Une soumission partielle doit finir avant de libérer le candidat ou de réutiliser la zone partagée.
  auto drained = drain_trial(stream, "GMFlow : fin de l'essai");
  if (!drained) error = fused_trial::merge(std::move(error), std::move(drained.error()));
  return std::unexpected(std::move(error));
}

std::expected<void, Refusal> prepare_flow_trial(cudaStream_t stream, std::span<const Tensor> outputs,
                                                void* metric, std::size_t metric_bytes) {
  // 0xffff est un NaN FP16. Aucune écriture omise ne doit reprendre la valeur de la passe précédente.
  for (const Tensor& out : outputs) {
    if (auto ok = cuda_check(
            cudaMemsetAsync(fused_address(out), 0xff, elements(out.shape) * sizeof(__half), stream),
            "GMFlow : préparation des sorties de l'essai");
        !ok)
      return ok;
  }
  return cuda_check(cudaMemsetAsync(metric, 0xff, metric_bytes, stream),
                    "GMFlow : préparation de l'entrée du MetricNet");
}

}  // namespace

std::expected<std::vector<std::string>, Refusal> GmfssPairEngine::try_native(
    const prepare::GmfssPairNets& nets_in, std::span<const std::byte> pair,
    const std::shared_ptr<SharedActivations>& shared, double min_db, bool fast,
    const std::filesystem::path& hint_path) {
  gmfss_trial::Scratch scratch;
  const auto device = [&](std::size_t count) -> std::expected<void*, Refusal> {
    void* at = nullptr;
    if (auto ok = cuda_check(cudaMalloc(&at, count * 2), "GMFSS natif : essai de la paire"); !ok)
      return std::unexpected(std::move(ok.error()));
    scratch.buffers.push_back(at);
    return at;
  };
  const Shape frames_shape = full_->input_shape(0);
  const std::vector<__half> frames_host = test_frames(frames_shape);
  auto frames_at = device(frames_host.size());
  if (!frames_at) return std::unexpected(std::move(frames_at.error()));
  if (auto ok = cuda_check(
          cudaMemcpy(*frames_at, frames_host.data(), frames_host.size() * 2, cudaMemcpyHostToDevice),
          "GMFSS natif : essai de la paire");
      !ok)
    return std::unexpected(std::move(ok.error()));
  const Tensor frames{
      .type = TensorType::F16, .shape = frames_shape, .handle = reinterpret_cast<std::uintptr_t>(*frames_at)};
  std::vector<Tensor> outputs(kOutputs);
  for (std::size_t i = 0; i < kOutputs; ++i) {
    auto at = device(elements(full_->output_shape(i)));
    if (!at) return std::unexpected(std::move(at.error()));
    outputs[i] = Tensor{.type = TensorType::F16,
                        .shape = full_->output_shape(i),
                        .handle = reinterpret_cast<std::uintptr_t>(*at)};
  }
  if (auto ok =
          cuda_check(cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking), "cudaStreamCreate");
      !ok)
    return std::unexpected(std::move(ok.error()));
  // Le travail en vol sur les voies finit avant : l'essai écrit dans la zone partagée (comme load).
  if (auto ok = drain_trial_device("GMFSS natif : fin des voies avant essai de la paire"); !ok)
    return std::unexpected(std::move(ok.error()));
  // Quoi qu'il arrive, l'essai laisse la paire à TensorRT ou au natif retenu.
  gmflow_.reset();
  native_.reset();
  native_on_ = false;
  const auto started = std::chrono::steady_clock::now();
  std::string error;
  const auto shapes = gmfss_trial::read_conv_hints(hint_path);
  std::unique_ptr<GmfssPairNativeNet> net =
      GmfssPairNativeNet::create(nets_in, height_, width_, scratch.stream, error, true, shapes);
  if (!net) {
    Refusal reason{RefusalCode::FormatUnsupported, "GMFSS natif : paire : " + error};
    if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
      reason = lost_refusal(lost, "GMFSS natif : réglage de la paire");
    auto drained = drain_trial(scratch.stream, "GMFSS natif : fin du réglage de la paire");
    if (!drained) reason = fused_trial::merge(std::move(reason), std::move(drained.error()));
    gmfss_trial::discard_failed_conv_hints(hint_path, !shapes.empty(), drained.has_value(), reason);
    return std::unexpected(std::move(reason));
  }
  const double tuning = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  native_ = std::move(net);
  const Tensor inputs[]{frames};
  gmfss_trial::Unit unit{
      .name = "paire",
      .width = 2 * width_,
      .height = 2 * height_,
      .parts = native_.get(),
      .stream = scratch.stream,
      .outputs = kOutputs,
      .pass =
          [&](bool native) {
            return native ? enqueue_native(scratch.stream, shared, frames, outputs, nullptr)
                          : full_->enqueue(scratch.stream, shared, inputs, outputs);
          },
      .piece = [&](int piece) { return enqueue_piece(scratch.stream, piece, frames, outputs); },
      .fetch = [&](std::size_t i) { return read_output(outputs[i]); }};
  auto outcome = gmfss_trial::try_mix(unit, min_db, tuning, hint_path);
  auto drained = drain_trial(scratch.stream, "GMFSS natif : fin de l'essai de la paire");
  if (drained) {
    full_->forget_trial_graphs();
    flow_->forget_trial_graphs();
  }
  const bool drain_clean = drained.has_value();
  outcome = fused_trial::finish_outcome(std::move(outcome), std::move(drained));
  if (outcome)
    gmfss_trial::finish_conv_hints(hint_path, native_->tuning(), *outcome);
  else
    gmfss_trial::discard_failed_conv_hints(hint_path, !shapes.empty(), drain_clean, outcome.error());
  if (!outcome && fused_trial::fatal(outcome.error().code))
    return std::unexpected(std::move(outcome.error()));
  if (!outcome || !outcome->keep) native_.reset();
  native_on_ = native_ != nullptr;
  if (!outcome) return std::unexpected(std::move(outcome.error()));
  if (!outcome->keep) return std::move(outcome->lines);

  // Juger GMFlow isolément, avec les mêmes FeatureNet et MetricNet et le même dessin.
  auto result = try_flow_native(pair, scratch.stream, shared, frames, outputs, min_db, fast);
  auto flow_drained = drain_trial(scratch.stream, "GMFlow : fin de l'essai de la paire");
  if (flow_drained) flow_->forget_trial_graphs();
  result = fused_trial::finish_outcome(std::move(result), std::move(flow_drained));
  if (result)
    outcome->lines.push_back(std::move(*result));
  else if (fused_trial::fatal(result.error().code))
    return std::unexpected(std::move(result.error()));
  else
    outcome->lines.push_back("GMFlow natif refusé, flot TensorRT : " + result.error().detail);
  return std::move(outcome->lines);
}

std::expected<std::string, Refusal> GmfssPairEngine::try_flow_native(
    std::span<const std::byte> pair, cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared,
    const Tensor& frames, std::span<const Tensor> outputs, double min_db, bool fast) {
  auto candidate = GmflowPairFlowNet::create(pair, height_, width_, fast);
  if (!candidate) return std::unexpected(std::move(candidate.error()));
  const auto run = [&](const GmflowPairFlowNet* gmflow) {
    return enqueue_native(stream, shared, frames, outputs, gmflow);
  };
  const auto metric_bytes = static_cast<std::size_t>(prepare::kGmfssMetricPlanes) *
                            static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_) *
                            sizeof(__half);
  const auto verify_pass = [&](const GmflowPairFlowNet* gmflow, std::string_view stage) {
    if (auto ok = prepare_flow_trial(stream, outputs, metric_in_, metric_bytes); !ok) return ok;
    if (auto ok = run(gmflow); !ok) return ok;
    return drain_trial(stream, stage);
  };
  if (auto ok = verify_pass(nullptr, "GMFlow : référence"); !ok)
    return drain_failed_flow_trial(stream, std::move(ok.error()));
  std::vector<std::vector<__half>> reference;
  reference.reserve(kOutputs);
  for (std::size_t i = 0; i < kOutputs; ++i) {
    auto found = read_output(outputs[i]);
    if (!found) return std::unexpected(std::move(found.error()));
    reference.push_back(std::move(*found));
  }
  if (auto ok = verify_pass(candidate->get(), "GMFlow : candidat"); !ok)
    return drain_failed_flow_trial(stream, std::move(ok.error()));
  double worst = std::numeric_limits<double>::infinity();
  std::array<double, kOutputs> scores{};
  for (std::size_t i = 0; i < kOutputs; ++i) {
    auto found = read_output(outputs[i]);
    if (!found) return std::unexpected(std::move(found.error()));
    const double db = gmfss_trial::output_db(reference[i], *found);
    scores[i] = db;
    worst = std::min(worst, db);
  }
  const auto names = output_names();
  std::string measured;
  if (fast) {
    // Les flots changent avec les sommes mixtes. Sur la mire, les six sorties motion
    // de la voie rapide tiennent 39 dB dans le suffixe commun.
    constexpr double kGmflowFastMotionMinDb = 38.0;
    for (std::size_t i = 0; i < kOutputs; ++i) {
      measured += std::format(" {} {:.1f} dB", names[i], scores[i]);
    }
    // Le moteur TensorRT peut intercaler les sorties. at_ traduit l'ordre logique du réseau.
    for (std::size_t o = 0; o < kOutputs; ++o) {
      const std::size_t i = at_[o];
      const double floor = o < kMotion ? min_db : kGmflowFastMotionMinDb;
      if (!(scores[i] >= floor))
        return std::format("GMFlow rapide écarté : {:.1f} dB sur {} (seuil {:.0f}), flot TensorRT.{}",
                           scores[i], names[i], floor, measured);
    }
  } else {
    // Le flot ne se juge pas contre TensorRT FP16, moins juste que le natif face au GMFlow FP32 (EPE 0,0057
    // contre 0,0196 px, image du milieu 68,4 contre 60,4 dB sur cinq scènes d'anime, décembre 2026) : leur
    // écart mesure surtout les arrondis de TensorRT (~37 dB sur la mire). Le mouvement garde un garde-fou
    // contre une vraie faute ; les caractéristiques, identiques au bit, gardent min_db.
    constexpr double kGmflowMotionGuardDb = 30.0;
    for (std::size_t o = 0; o < kOutputs; ++o) {
      const std::size_t i = at_[o];
      const double floor = o < kMotion ? min_db : kGmflowMotionGuardDb;
      if (!(scores[i] >= floor))
        return std::format("GMFlow natif écarté : {:.1f} dB sur {} (seuil {:.0f}), flot TensorRT", scores[i],
                           names[i], floor);
    }
  }
  if (!fast && native_choice_fixed()) {
    gmflow_ = std::move(*candidate);
    return std::format("GMFlow natif retenu : {:.1f} dB au pire ; choix fixé de l'architecture, sans chrono",
                       worst);
  }
  auto ms = gmfss_trial::times(
      stream, 2, [&](std::size_t v) { return run(v == 0 ? nullptr : candidate->get()); },
      gmfss_trial::kPieceRounds);
  if (!ms) return drain_failed_flow_trial(stream, std::move(ms.error()));
  if (!gmfss_mix::beats((*ms)[0], (*ms)[1]))
    return std::format("GMFlow natif écarté : {:.2f} ms contre {:.2f} ms, flot TensorRT", (*ms)[1], (*ms)[0]);
  gmflow_ = std::move(*candidate);
  if (fast)
    return std::format(
        "GMFlow rapide retenu à la demande : paire {:.2f} ms contre {:.2f} ms, "
        "{:.1f} dB au pire sur les tenseurs.{}",
        (*ms)[1], (*ms)[0], worst, measured);
  return std::format("GMFlow natif retenu : {:.1f} dB au pire, paire {:.2f} ms contre {:.2f} ms", worst,
                     (*ms)[1], (*ms)[0]);
}

}  // namespace kirari::gpu::cuda
