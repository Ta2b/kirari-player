// La chaîne du RIFE fusionné pour l'essai du natif (RifeFusedEngine::try_native, rife_native_mix.cpp) : la
// sortie de la chaîne entière sur la paire de test, le temps d'une passe de lecture de plusieurs aiguillages
// en tours intercalés, l'aiguillage de chaque morceau vers un réseau natif ou vers TensorRT, et un morceau
// seul (rife_native_trial.h).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cuda_fp16.h>
#include <format>
#include <limits>
#include <utility>

#include "core/log.h"
#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/rife_fused_engine.h"

namespace kirari::gpu::cuda {
namespace {

// La mesure du temps, comme celle du SPAN (span_timing.h) : des tours intercalés, chacun d'une passe de
// chauffe puis de deux passes entre deux événements ; la médiane des tours.
constexpr int kTimeWarmup = 1;
constexpr int kTimeRuns = 2;
constexpr int kTimeRounds = 11;

// Un événement CUDA rendu quoi qu'il arrive.
struct Event {
  cudaEvent_t event = nullptr;
  Event() = default;
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  ~Event() {
    if (event != nullptr) cudaEventDestroy(event);
  }
};

double median(std::vector<double> of) {
  std::ranges::sort(of);
  return of.empty() ? 0.0 : of[of.size() / 2];
}

}  // namespace

void RifeFusedEngine::reset_passes() {
  kept_.reset();
  hint_ = Hint::None;
  warm_ready_ = false;
  warm_next_ = false;
}

Refusal RifeFusedEngine::merge_trial_refusal(Refusal initial, Refusal cleanup) {
  if (initial.code != RefusalCode::DeviceLost && cleanup.code == RefusalCode::DeviceLost) {
    cleanup.detail += "; essai : " + initial.detail;
    return cleanup;
  }
  initial.detail += "; drainage : " + cleanup.detail;
  return initial;
}

std::expected<void, Refusal> RifeFusedEngine::forget_passes(cudaStream_t stream) {
  auto drained = graphs_.clear_and_drain(stream);
  if (partition_stream_ == stream) partition_stream_ = nullptr;  // Scratch va bientôt rendre ce flux
  static_cast<void>(graphs_.take_notice());
  reset_passes();
  if (!drained)
    trial_failure_ = trial_failure_ ? merge_trial_refusal(*trial_failure_, drained.error()) : drained.error();
  if (trial_failure_) return std::unexpected(*trial_failure_);
  return {};
}

std::expected<void, Refusal> RifeFusedEngine::finish_trial(cudaStream_t stream) {
  // Les graphes composés rendent d'abord leurs contextes. L'essai peut aussi avoir passé les moteurs
  // en direct (et les réseaux natifs seuls) : le flux entier est drainé, avant la destruction du Scratch.
  static_cast<void>(forget_passes(stream));
  const auto drain = [&](TrtEngine* engine) {
    if (!engine) return;
    const auto status = engine->finish_trial(stream);
    if (!status.clean()) {
      auto refusal = TrtEngine::trial_refusal(status, "fin d'un sous-moteur RIFE");
      trial_failure_ =
          trial_failure_ ? merge_trial_refusal(*trial_failure_, std::move(refusal)) : std::move(refusal);
    }
  };
  drain(encode_.get());
  drain(encode_body_.get());
  for (auto& block : blocks_) drain(block.get());
  if (trial_failure_) return std::unexpected(*trial_failure_);
  return {};
}

RifeFusedEngine::TrialGuard::~TrialGuard() {
  if (!finished) {
    try {
      static_cast<void>(owner.finish_trial(stream));
    } catch (...) { /* le destructeur ne lève pas */
    }
  }
}

std::expected<void, Refusal> RifeFusedEngine::TrialGuard::finish() {
  auto result = owner.finish_trial(stream);
  finished = true;
  return result;
}

std::expected<std::vector<float>, Refusal> RifeFusedEngine::trial_output(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared, const Tensor& input,
    std::span<const Tensor> outputs, std::size_t elements) {
  if (auto drained = forget_passes(stream); !drained) return std::unexpected(std::move(drained.error()));
  // Quatre passes : direct si nécessaire, warm, capture du graphe, rejeu ; la dernière est comparée. Quand le
  // réseau du dernier bloc refait X à la volée, son flot compact part de NaN avant la dernière passe, puis
  // son flot est relu : un pixel oublié y reste non fini. La sortie ne suffit pas à le voir, la fin d'une
  // variante image ramenant un flot NaN au bord de la fenêtre (warp::tap_at) ; une sortie entière à NaN le
  // rend alors à la comparaison, qui écarte l'option.
  const int last = plan_.blocks - 1;
  const bool glue = glued(last);
  const auto flow_elements =
      static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_) * kRifeCompactFlowPitch;
  const auto x_last = [&] {
    return static_cast<std::byte*>(shared->data()) + scratch_offset_ +
           layout_.x[static_cast<std::size_t>(last)];
  };
  constexpr int kLastPass = 3;
  for (int pass = 0; pass <= kLastPass; ++pass) {
    // Les sorties partent de NaN : un pixel que la fin (à part ou dans la dernière couche) n'écrit pas ne
    // garde pas la valeur d'une passe d'avant, TensorRT compris.
    for (const Tensor& out : pass == kLastPass ? outputs : std::span<const Tensor>{}) {
      std::size_t count = 1;
      for (const auto d : out.shape.dims) count *= static_cast<std::size_t>(d);
      if (auto ok = cuda_check(cudaMemsetAsync(fused_address(out), 0xFF, count * 2U, stream),
                               "RIFE natif : sortie à NaN");
          !ok)
        return std::unexpected(std::move(ok.error()));
    }
    if (pass == kLastPass && glue) {
      if (auto ok = cuda_check(cudaMemsetAsync(x_last(), 0xFF, flow_elements * sizeof(__half), stream),
                               "RIFE natif : X du dernier bloc à NaN");
          !ok)
        return std::unexpected(std::move(ok.error()));
    }
    const Tensor inputs[]{input};
    if (auto ok = enqueue(stream, shared, inputs, outputs); !ok)
      return std::unexpected(std::move(ok.error()));
    if (auto ok = cuda_check(cudaStreamSynchronize(stream), "RIFE natif : essai"); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  // En variante mouvement, la fin sort le flot tel quel : un NaN s'y voit déjà, la relecture n'y sert pas.
  bool unwritten = false;
  if (glue && !motion_) {
    std::vector<__half> flow(flow_elements);
    if (auto ok = cuda_check(
            cudaMemcpy(flow.data(), x_last(), flow_elements * sizeof(__half), cudaMemcpyDeviceToHost),
            "RIFE natif : flot du dernier bloc");
        !ok)
      return std::unexpected(std::move(ok.error()));
    unwritten = !std::ranges::all_of(flow, [](__half v) { return std::isfinite(__half2float(v)); });
  }
  std::vector<__half> half(elements);
  if (auto ok =
          cuda_check(cudaMemcpy(half.data(), fused_address(outputs[0]), elements * 2, cudaMemcpyDeviceToHost),
                     "RIFE natif : copie de l'essai");
      !ok)
    return std::unexpected(std::move(ok.error()));
  std::vector<float> out(elements);
  if (unwritten)
    std::ranges::fill(out, std::numeric_limits<float>::quiet_NaN());
  else
    std::ranges::transform(half, out.begin(), [](__half v) { return __half2float(v); });
  return out;
}

std::expected<std::vector<double>, Refusal> RifeFusedEngine::trial_times(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared, const Tensor& input,
    std::span<const Tensor> outputs, std::span<const TrialRoute> routes) {
  const auto failed = [](cudaError_t error, const char* step) {
    static_cast<void>(cudaGetLastError());
    return std::unexpected(cuda_refusal(error, std::format("RIFE natif : mesure du temps ({})", step)));
  };
  Event start;
  Event stop;
  for (Event* event : {&start, &stop})
    if (const cudaError_t e = cudaEventCreate(&event->event); e != cudaSuccess)
      return failed(e, "cudaEventCreate");
  const Tensor inputs[]{input};
  // Une passe de lecture ×2 : la B d'avant devient A, seule la nouvelle B s'encode. Chaque aiguillage a ses
  // graphes (il est dans leur clé), rejoués comme en lecture une fois capturés.
  const auto pass = [&](bool direct) -> std::expected<void, Refusal> {
    struct Restore {
      bool& flag;
      bool old;
      ~Restore() { flag = old; }
    } restore{trial_direct_, std::exchange(trial_direct_, direct)};
    next_pair_follows();
    return enqueue(stream, shared, inputs, outputs);
  };
  const auto synced_pass = [&](bool direct) -> std::expected<void, Refusal> {
    if (auto ok = pass(direct); !ok) return ok;
    return cuda_check(cudaStreamSynchronize(stream), "RIFE natif : chauffe hors chrono");
  };
  const auto start_route = [&](std::size_t v) -> std::expected<void, Refusal> {
    set_route(routes[v].pieces);
    set_fused_end(routes[v].fused_end);
    // Both est transitoire : amorcer les directs et les deux encodages sans consommer deux jetons
    // de l'encodeur. Les clés mesurées sont les deux Second, chacune avec son emplacement A.
    reset_passes();
    return synced_pass(true);
  };
  bool graph_mode = true;
  for (std::size_t v = 0; v < routes.size(); ++v) {
    if (auto ok = start_route(v); !ok) return std::unexpected(std::move(ok.error()));
    for (int i = 0; i < 4; ++i)
      if (auto ok = synced_pass(false); !ok) return std::unexpected(std::move(ok.error()));
    const auto before = graphs_.counters();
    for (int i = 0; i < 2; ++i)
      if (auto ok = synced_pass(false); !ok) return std::unexpected(std::move(ok.error()));
    const auto after = graphs_.counters();
    graph_mode = graph_mode && after.replays == before.replays + 2 && after.captures == before.captures &&
                 after.launch_failures == before.launch_failures &&
                 after.capture_failures == before.capture_failures;
  }
  if (!graph_mode)
    log_channel("tensorrt")
        ->info(
            "RIFE natif : au moins une route sans deux rejeux prêts, comparaison des routes entièrement "
            "directe");

  // Le lot de l'aiguillage v : préparation symétrique hors mesure puis deux Second réellement rejoués,
  // ou toutes les variantes directes. Un échec pendant le chrono invalide la comparaison.
  const auto batch = [&](std::size_t v, int warm) -> std::expected<double, Refusal> {
    if (auto ok = start_route(v); !ok) return std::unexpected(std::move(ok.error()));
    std::expected<void, Refusal> ok;
    for (int i = 0; i < warm && ok; ++i) ok = synced_pass(!graph_mode);
    const auto before = graphs_.counters();
    cudaError_t e = ok ? cudaEventRecord(start.event, stream) : cudaSuccess;
    for (int i = 0; i < kTimeRuns && ok && e == cudaSuccess; ++i) ok = pass(!graph_mode);
    if (ok && e == cudaSuccess) e = cudaEventRecord(stop.event, stream);
    if (ok && e == cudaSuccess) e = cudaEventSynchronize(stop.event);
    float ms = 0.F;
    if (ok && e == cudaSuccess) e = cudaEventElapsedTime(&ms, start.event, stop.event);
    if (!ok) return std::unexpected(std::move(ok.error()));
    if (e != cudaSuccess) return failed(e, "événement");
    const auto after = graphs_.counters();
    if (graph_mode && (after.replays != before.replays + kTimeRuns || after.captures != before.captures ||
                       after.launch_failures != before.launch_failures ||
                       after.capture_failures != before.capture_failures))
      return refuse(RefusalCode::VendorCallFailed,
                    "RIFE natif : mesure de route mêlant direct et graphe refusée");
    if (!(ms > 0.F)) return refuse(RefusalCode::VendorCallFailed, "RIFE natif : lot mesuré à 0 ms");
    return static_cast<double>(ms) / kTimeRuns;
  };
  std::vector<std::vector<double>> rounds(routes.size());
  for (int round = 0; round < kTimeRounds; ++round)
    for (std::size_t i = 0; i < routes.size(); ++i) {
      const std::size_t v = round % 2 == 0 ? i : routes.size() - 1 - i;  // dans l'ordre, puis l'inverse
      auto ms = batch(v, round == 0 ? 4 : kTimeWarmup);
      if (!ms) return std::unexpected(std::move(ms.error()));
      rounds[v].push_back(*ms);
    }
  std::vector<double> times(rounds.size());
  std::ranges::transform(rounds, times.begin(), median);
  return times;
}

std::expected<std::vector<double>, Refusal> RifeFusedEngine::trial_mix_times(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared, const Tensor& input,
    std::span<const Tensor> outputs, const std::vector<int>& route) {
  set_route(route);
  set_fused_end(true);
  std::vector<TrialRoute> routes{{}, {.pieces = route}};
  auto* base = static_cast<std::byte*>(shared->data()) + scratch_offset_;
  if (fused_end(finish_params(fused_address(input), base, outputs)))
    routes.push_back({.pieces = route, .fused_end = false});
  return trial_times(stream, shared, input, outputs, routes);
}

void RifeFusedEngine::set_route(std::vector<int> route) {
  // Une autre route peut changer le rangement de l'encodage ou les Y gardés.
  if (route != route_) {
    kept_.reset();
    warm_ready_ = false;
  }
  route_ = std::move(route);
  native_on_ = false;
  native_workspace_ = 0;
  route_code_ = 0;
  for (std::size_t p = 0; p < route_.size(); ++p) {
    if (route_[p] < 0) continue;
    native_on_ = true;
    native_workspace_ =
        std::max(native_workspace_, natives_[static_cast<std::size_t>(route_[p])]->workspace_bytes());
    route_code_ |= static_cast<std::uintptr_t>(route_[p] + 1) << (3U * p);
  }
  if (!fused_end_) route_code_ |= kSeparateEnd;
}

void RifeFusedEngine::set_fused_end(bool on) {
  fused_end_ = on;
  route_code_ = on ? route_code_ & ~kSeparateEnd : route_code_ | kSeparateEnd;
}

std::expected<void, Refusal> RifeFusedEngine::run_piece(cudaStream_t stream,
                                                        const std::shared_ptr<SharedActivations>& arena,
                                                        const Tensor& input, int piece,
                                                        const RifeNativeNet* net) {
  if (trial_failure_) return std::unexpected(*trial_failure_);
  arena->used(this, std::max(own_activation_, net ? net->workspace_bytes() : std::int64_t{0}));
  return graphs_.direct(
      [&](Dispatch& dispatch) { return run_piece(dispatch, stream, arena, input, piece, net); });
}

std::expected<void, Refusal> RifeFusedEngine::run_piece(Dispatch& dispatch, cudaStream_t stream,
                                                        const std::shared_ptr<SharedActivations>& arena,
                                                        const Tensor& input, int piece,
                                                        const RifeNativeNet* net) {
  if (trial_failure_) return std::unexpected(*trial_failure_);
  if (piece < 0 || piece > plan_.blocks)
    return refuse(RefusalCode::ShapeInvalid, "RIFE natif : morceau hors de la chaîne");
  auto* base = static_cast<std::byte*>(arena->data()) + scratch_offset_;
  if (piece == 0) {
    if (net != nullptr)
      return cuda_check(net->encode(stream, fused_address(input), base + layout_.encode, arena->data()),
                        "RIFE natif : encodeur");
    const Tensor image = fused_tensor(input.handle, input.offset, 3, height_, width_);
    const Tensor encoded =
        fused_tensor(reinterpret_cast<std::uintptr_t>(base + layout_.encode), 0, 4, height_, width_);
    return run_trt_encoder(dispatch, stream, arena, image, encoded);
  }
  // Un bloc dont un réseau natif sait calculer l'entrée à la volée se mesure colle comprise, quelle que soit
  // l'option (ce réseau sans elle, use_glue, compris) : sans elle, TensorRT et un réseau qui ne la refait pas
  // passeraient pour plus rapides.
  const int b = piece - 1;
  const auto [encode_a, encode_b] = trial_encodes();
  const void* const in = fused_address(input);
  const bool with_glue = std::ranges::any_of(natives_, [b](const auto& n) { return n->can_glue(b); });
  if (with_glue && (net == nullptr || !net->glues(b))) {
    if (auto ok = launch_glue(stream, in, b, base, encode_a, encode_b); !ok) return ok;
  }
  return run_block(dispatch, stream, arena, in, b, base, encode_a, encode_b, net);
}

}  // namespace kirari::gpu::cuda
