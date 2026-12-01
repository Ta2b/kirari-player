// Un contexte TensorRT capturé n'est plus configuré ni enfilé par le contexte direct.
#include <NvInferRuntime.h>
#include <algorithm>
#include <cassert>
#include <format>

#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/cuda_warn.h"
#include "gpu/cuda/backend/trt_engine.h"

namespace kirari::gpu::cuda {
namespace {

// Le résultat d'une API CUDA peut déjà être collant sans apparaître dans cudaGetLastError.
std::expected<void, Refusal> recover(cudaError_t error, std::string_view operation) {
  if (sticky(error)) return std::unexpected(cuda_refusal(error, operation));
  if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
    return std::unexpected(lost_refusal(lost, operation));
  return {};
}

}  // namespace

struct TrtEngine::Capsule {
  GraphKey key;
  std::shared_ptr<SharedActivations> arena;
  TrtCapturedCall call;
  cudaEvent_t done = nullptr;  // fin du warm, puis dernière utilisation après retrait
  cudaGraphExec_t exec = nullptr;
  bool pending = false;  // une utilisation a pu être soumise depuis la dernière preuve de fin
  bool retiring = false;
  bool retired_mark = false;

  Capsule(GraphKey signature, std::shared_ptr<SharedActivations> zone, TrtCapturedCall&& prepared)
      : key(signature), arena(std::move(zone)), call(std::move(prepared)) {}

  ~Capsule() {
    if (pending) {
      cudaError_t error = retired_mark ? cudaEventSynchronize(done) : cudaStreamSynchronize(key.stream);
      // Destruction exceptionnelle après la disparition d'une file d'essai : aucun travail en vol ne
      // doit survivre au contexte. Sur un appareil perdu, seule la destruction best effort est possible.
      if (error != cudaSuccess && !sticky(error) && clear_error() == cudaSuccess)
        error = cudaDeviceSynchronize();
      cuda_warn(error, "fin de capsule TensorRT");
      if (error == cudaSuccess) pending = false;
    }
    if (exec != nullptr) cuda_warn(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy");
    if (!pending) call.prove_idle();  // contexte et auxiliaires disparaissent après l'exec
    if (done != nullptr) cuda_warn(cudaEventDestroy(done), "cudaEventDestroy");
  }
};

TrtEngine::TrtEngine() = default;

TrtEngine::~TrtEngine() {
  // Comme les TensorBuffer, les moteurs peuvent être rendus par un autre thread. Les ressources CUDA
  // (et le plan, détruit après ce corps) doivent être rendues sur l'appareil de leur chargement.
  if (device_ >= 0) cuda_warn(cudaSetDevice(device_), "cudaSetDevice (moteur TensorRT)");
  // L'ICudaEngine vit encore : le graphe et son contexte disparaissent dans cet ordre, après leur travail.
  for (auto& capsule : capsules_) capsule.reset();
  assert(residency_.resident() == 0);  // le détenteur a drainé les chaînes avant les plans
  if (direct_pending_) {
    cudaError_t error =
        direct_marked_ ? cudaEventSynchronize(direct_done_) : cudaStreamSynchronize(direct_stream_);
    if (error != cudaSuccess && !sticky(error) && clear_error() == cudaSuccess)
      error = cudaDeviceSynchronize();
    cuda_warn(error, "fin du contexte direct TensorRT");
  }
  context_.reset();
  for (cudaStream_t aux : aux_streams_) cuda_warn(cudaStreamDestroy(aux), "cudaStreamDestroy");
  if (direct_done_ != nullptr) cuda_warn(cudaEventDestroy(direct_done_), "cudaEventDestroy");
}

TrtEngine::TrialFinish TrtEngine::finish_trial(cudaStream_t stream) noexcept {
  if (stream == nullptr) return trial_failure_;  // aucun flux d'essai n'a été créé
  TrialFinish status = trial_failure_;
  const auto observe = [&](cudaError_t error) {
    if (error == cudaSuccess) return true;
    if (status.error == cudaSuccess)
      status.error = error;
    else
      status.recovery_error = error;
    const cudaError_t lost = sticky(error) ? error : clear_error();
    if (lost != cudaSuccess) {
      status.lost = true;
      if (lost != status.error) status.recovery_error = lost;
    }
    return false;
  };
  const bool bound = observe(cudaSetDevice(device_));
  bool trial_done = bound && observe(cudaStreamSynchronize(stream));
  bool device_done = !trial_done && bound && !status.lost && observe(cudaDeviceSynchronize());
  const auto done = [&](cudaStream_t owner) { return device_done || (trial_done && owner == stream); };
  const auto drain = [&](cudaStream_t owner, cudaEvent_t mark, bool marked) {
    if (done(owner)) return true;
    if (!bound) return false;
    if (observe(marked ? cudaEventSynchronize(mark) : cudaStreamSynchronize(owner))) {
      if (!marked && owner == stream) trial_done = true;
      return true;
    }
    // Même si ce repli prouve la fin, le refus de drain reste fatal pour ce moteur d'essai.
    if (!status.lost && observe(cudaDeviceSynchronize())) {
      device_done = true;
      return true;
    }
    return false;
  };

  // Aucun futur hit ne peut désigner les adresses/flux de l'essai (ni même une ancienne incarnation
  // du même handle CUDA). Effacer TOUS les slots, aussi ceux partiellement chauffés ou en retrait.
  book_.clear();
  static_cast<void>(book_.take_notice());
  for (auto& slot : capsules_) {
    if (!slot) continue;
    if (slot->pending && drain(slot->key.stream, slot->done, slot->retired_mark)) slot->pending = false;
  }
  if (direct_pending_ && drain(direct_stream_, direct_done_, direct_marked_)) direct_pending_ = false;

  // Une marque de contexte ne prouve pas la fin du reste de la chaîne native sur le Scratch. Avant
  // toute destruction, vérifier également ce flux entier et toute utilisation restée non prouvée.
  for (auto& slot : capsules_)
    if (slot && done(slot->key.stream)) slot->pending = false;
  if (direct_pending_ && done(direct_stream_)) direct_pending_ = false;
  bool unresolved = !done(stream) || direct_pending_ ||
                    std::ranges::any_of(capsules_, [](const auto& slot) { return slot && slot->pending; });
  if (unresolved && bound && !status.lost && observe(cudaDeviceSynchronize())) {
    for (auto& slot : capsules_)
      if (slot) slot->pending = false;
    direct_pending_ = false;
    unresolved = false;
  }
  status.unproven = status.unproven || unresolved;
  if (status.unproven && status.error == cudaSuccess) status.error = cudaErrorUnknown;
  for (auto& slot : capsules_)
    slot.reset();  // si fin non prouvée, destruction best effort pendant que le flux existe encore
  direct_pending_ = false;
  direct_marked_ = false;
  direct_stream_ = nullptr;
  direct_warmed_ = false;  // le premier vrai calcul après l'essai rebind les E/S directes
  trial_failure_ = status;
  if (!trial_clean()) {
    // Échec terminal : retirer aussi les ressources directes pendant que le flux d'essai existe encore.
    context_.reset();
    for (cudaStream_t aux : aux_streams_) cuda_warn(cudaStreamDestroy(aux), "cudaStreamDestroy");
    aux_streams_.clear();
    if (direct_done_ != nullptr) cuda_warn(cudaEventDestroy(direct_done_), "cudaEventDestroy");
    direct_done_ = nullptr;
  }
  return status;
}

Refusal TrtEngine::trial_refusal(TrialFinish status, std::string_view operation) {
  Refusal refusal =
      status.unproven || status.lost
          ? Refusal{RefusalCode::DeviceLost,
                    std::format("{} : {} ; premier refus CUDA {} ({})", operation,
                                status.unproven ? "fin GPU non prouvée, backend partagé inutilisable"
                                                : "contexte CUDA perdu",
                                cudaGetErrorName(status.error), cudaGetErrorString(status.error))}
          : cuda_refusal(status.error, operation);
  if (status.recovery_error != cudaSuccess)
    refusal.detail += std::format(" ; drainage/repli CUDA {} ({})", cudaGetErrorName(status.recovery_error),
                                  cudaGetErrorString(status.recovery_error));
  return refusal;
}

std::expected<void, Refusal> TrtEngine::retire(std::size_t index) {
  auto& slot = capsules_[index];
  if (!slot) return {};
  if (!slot->retiring) {
    slot->retiring = true;  // ne pourra plus être rejoué, même si la marque échoue
    if (slot->pending) {
      const cudaError_t error = cudaEventRecord(slot->done, slot->key.stream);
      if (auto ok = recover(error, "retrait de capsule TensorRT"); !ok) return ok;
      slot->retired_mark = error == cudaSuccess;
    }
  }
  if (slot->pending) {
    const cudaError_t done =
        slot->retired_mark ? cudaEventQuery(slot->done) : cudaStreamSynchronize(slot->key.stream);
    if (done == cudaErrorNotReady) return {};  // reste résident, pas de nouvelle capsule dans ce slot
    if (done != cudaSuccess) {
      if (auto ok = recover(done, "fin de capsule TensorRT"); !ok) return ok;
      if (auto ok = cuda_check(cudaStreamSynchronize(slot->key.stream), "fin de capsule TensorRT"); !ok)
        return ok;
    }
    slot->pending = false;
  }
  slot.reset();
  return {};
}

std::expected<void, Refusal> TrtEngine::discard_stale() {
  const bool stale = std::ranges::any_of(capsules_, [](const auto& slot) {
    return slot && !slot->retiring &&
           (slot->arena->generation() != slot->key.generation || slot->arena->data() != slot->key.memory);
  });
  // reserve rend l'ancienne allocation derrière les voies ; la génération interdit tout nouveau rejeu.
  // On réinitialise le registre, mais ses huit emplacements physiques restent occupés jusqu'à leur fin.
  if (stale) book_.clear();
  for (std::size_t i = 0; i < capsules_.size(); ++i) {
    if (capsules_[i] && (stale || capsules_[i]->retiring)) {
      if (auto ok = retire(i); !ok) return ok;
    }
  }
  return {};
}

std::expected<std::unique_ptr<TrtEngine::Capsule>, Refusal> TrtEngine::prepare_capsule(
    const GraphKey& key, const std::shared_ptr<SharedActivations>& arena, std::span<const Tensor> inputs,
    std::span<const Tensor> outputs) {
  auto prepared = prepare_call(key.stream, arena, inputs, outputs);
  if (!prepared) return std::unexpected(std::move(prepared.error().refusal));
  auto result = std::make_unique<Capsule>(key, arena, std::move(*prepared));
  if (auto ok = cuda_check(cudaEventCreateWithFlags(&result->done, cudaEventDisableTiming),
                           "événement capsule TensorRT");
      !ok)
    return std::unexpected(ok.error());
  if (auto ok = TrtCapturedCall::headroom(); !ok) return std::unexpected(ok.error());
  return result;
}

std::expected<TrtCapturedCall, CaptureDenial> TrtEngine::prepare_call(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena, std::span<const Tensor> inputs,
    std::span<const Tensor> outputs) {
  static_assert(kMaxInputs == CaptureSignature::kMaxInputs && kMaxOutputs == CaptureSignature::kMaxOutputs);
  const auto denied = [](CaptureDeny kind, Refusal refusal) {
    return std::unexpected(CaptureDenial{kind, std::move(refusal)});
  };
  if (!trial_clean())
    return denied(CaptureDeny::Fatal, trial_refusal(trial_failure_, "préparation d'une occurrence TensorRT"));
  if (auto valid = validate(inputs, outputs); !valid)
    return denied(CaptureDeny::Fatal, std::move(valid.error()));
  if (!direct_warmed_)
    return denied(CaptureDeny::ColdDirect, {RefusalCode::FeatureUnavailable, "contexte direct non amorcé"});
  if (!shared_ || !arena || !stream)
    return denied(CaptureDeny::Unavailable,
                  {RefusalCode::FeatureUnavailable, "capsule sans zone ou flux propre"});
  const auto signature =
      CaptureSignature::make(this, stream, arena.get(), arena->data(), arena->generation(), inputs, outputs);
  if (!signature) return denied(CaptureDeny::Fatal, signature.error());
  // Aucun reserve ici : la zone/scratch et la comptabilité de la chaîne appartiennent à son propriétaire.
  return TrtCapturedCall::prepare(residency_, *engine_, device_, stream, arena, *signature, inputs_,
                                  outputs_);
}

std::expected<void, Refusal> TrtEngine::dispatch_call(CapturedCalls<TrtCapturedCall>::Dispatch& dispatch,
                                                      cudaStream_t stream,
                                                      const std::shared_ptr<SharedActivations>& arena,
                                                      std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  const auto direct = [&]() -> std::expected<void, Refusal> {
    if (!trial_clean()) return std::unexpected(trial_refusal(trial_failure_, "occurrence TensorRT directe"));
    return enqueue_direct(stream, arena, inputs, outputs);
  };
  const auto prepare = [&] { return prepare_call(stream, arena, inputs, outputs); };
  if (!dispatch.uses_signature()) return dispatch.invoke({}, prepare, direct);
  const auto signature = CaptureSignature::make(this, stream, arena.get(), arena ? arena->data() : nullptr,
                                                arena ? arena->generation() : 0, inputs, outputs);
  if (!signature) return dispatch.fail(signature.error());
  return dispatch.invoke(*signature, prepare, direct);
}

std::expected<void, Refusal> TrtEngine::enqueue(cudaStream_t stream,
                                                const std::shared_ptr<SharedActivations>& arena,
                                                std::span<const Tensor> inputs,
                                                std::span<const Tensor> outputs) {
  if (!trial_clean()) {
    constexpr std::string_view operation = "moteur TensorRT : fin de l'essai refusée";
    return std::unexpected(trial_refusal(trial_failure_, operation));
  }
  // Les contrôles de forme/type et la comptabilité des activations restent vrais aussi sur un hit.
  if (auto ok = validate(inputs, outputs); !ok) return ok;
  const std::shared_ptr<SharedActivations> zone = shared_ && arena ? arena : shared_;
  if (zone) {
    if (auto ok = zone->reserve(activation_bytes()); !ok) return ok;
    zone->used(this, activation_bytes());
  }
  if (auto ok = discard_stale(); !ok) return ok;
  // Un contexte kSTATIC a son propre workspace : ne pas en dupliquer un par clé. Les témoins qui
  // souhaitent capturer sans arène de voie peuvent donner leur arène privée dès load.
  // Chauffer le repli avec le premier calcul réellement demandé, avant de réserver des capsules. Ni
  // travail doublé ni allocation de capture à la première image ; le registre commence ensuite.
  if (!direct_warmed_ || !zone || stream == nullptr || book_.skip())
    return enqueue_direct(stream, zone, inputs, outputs);

  GraphKey key{
      .stream = stream, .arena = zone.get(), .memory = zone->data(), .generation = zone->generation()};
  std::size_t address = 0;
  for (const Tensor& t : inputs) key.addresses[address++] = t.handle + t.offset;
  for (const Tensor& t : outputs) key.addresses[address++] = t.handle + t.offset;
  return launch(book_.next(key), key, zone, inputs, outputs);
}

std::expected<void, Refusal> TrtEngine::launch(const GraphBook<GraphKey>::Pick& pick, const GraphKey& key,
                                               const std::shared_ptr<SharedActivations>& arena,
                                               std::span<const Tensor> inputs,
                                               std::span<const Tensor> outputs) {
  const auto direct = [&] { return enqueue_direct(key.stream, arena, inputs, outputs); };
  if (pick.step == GraphStep::Direct || pick.step == GraphStep::Overflow) return direct();
  auto& slot = capsules_[pick.index];

  if (pick.step == GraphStep::Warm) {
    if (auto ok = retire(pick.index); !ok) return ok;  // une clé périmée perd son graphe dès ce Warm
    if (slot) {
      book_.rewarm(pick.index);
      return direct();  // retrait encore en vol, aucun 9e contexte
    }
    auto prepared = prepare_capsule(key, arena, inputs, outputs);
    if (!prepared) {
      if (prepared.error().code == RefusalCode::DeviceLost) return std::unexpected(prepared.error());
      if (auto ok = recover(cudaSuccess, "préparation de capsule TensorRT"); !ok) return ok;
      book_.defer_warm(pick.index, prepared.error().detail);
      return direct();
    }
    slot = std::move(*prepared);
    slot->pending = true;
    if (auto queued = slot->call.warm(); !queued) {
      if (queued.error().code == RefusalCode::DeviceLost) return queued;
      book_.rewarm(pick.index);
      if (auto ok = retire(pick.index); !ok) return ok;
      return queued;
    }
    const cudaError_t marked = cudaEventRecord(slot->done, key.stream);
    if (marked != cudaSuccess) {
      if (auto ok = recover(marked, "marque warm TensorRT"); !ok) return ok;
      book_.defer_warm(pick.index, "marque de chauffe refusée");
      // Le calcul utile a déjà été enfilé : aucune nouvelle exécution directe de cette image.
      return retire(pick.index);
    }
    return {};
  }

  if (!slot || slot->retiring || slot->key != key) {
    book_.rewarm(pick.index);
    if (auto ok = retire(pick.index); !ok) return ok;
    return direct();
  }
  const auto replay = [&]() -> std::expected<void, Refusal> {
    if (slot->exec == nullptr) {
      book_.rewarm(pick.index);
      if (auto ok = retire(pick.index); !ok) return ok;
      return direct();
    }
    slot->pending = true;
    const cudaError_t launched = cudaGraphLaunch(slot->exec, key.stream);
    if (launched == cudaSuccess) return {};
    if (auto ok = recover(launched, "cudaGraphLaunch"); !ok) return ok;
    book_.launch_failed(pick.index);
    book_.rewarm(pick.index);
    if (auto ok = retire(pick.index); !ok) return ok;
    return direct();
  };
  if (pick.step == GraphStep::Replay) return replay();  // aucun setter sur le contexte capturé

  const cudaError_t warmed = cudaEventQuery(slot->done);
  if (warmed == cudaErrorNotReady) return direct();  // ne pas attendre le GPU sur le chemin de lecture
  if (warmed != cudaSuccess) {
    if (auto ok = recover(warmed, "fin warm TensorRT"); !ok) return ok;
    book_.defer_warm(pick.index, "fin de chauffe refusée");
    if (auto ok = retire(pick.index); !ok) return ok;
    return direct();
  }
  slot->pending = false;
  slot->call.prove_idle();
  const auto admit = [&]() -> std::expected<bool, Refusal> {
    auto headroom = TrtCapturedCall::headroom();
    if (headroom) return true;
    if (headroom.error().code == RefusalCode::DeviceLost) return std::unexpected(headroom.error());
    if (auto ok = recover(cudaSuccess, "admission de capture TensorRT"); !ok)
      return std::unexpected(ok.error());
    book_.defer_warm(pick.index, headroom.error().detail);
    if (auto ok = retire(pick.index); !ok) return std::unexpected(ok.error());
    return false;
  };
  auto admitted = admit();  // chauffe achevée : ses allocations lazy sont maintenant visibles
  if (!admitted) return std::unexpected(admitted.error());
  if (!*admitted) return direct();
  if (auto armed = slot->call.arm_capture(); !armed) {
    book_.defer_warm(pick.index, armed.error().detail);
    if (auto ok = retire(pick.index); !ok) return ok;
    return direct();
  }
  cudaGraph_t captured = nullptr;
  bool queued = false;
  cudaError_t error = cudaStreamBeginCapture(key.stream, cudaStreamCaptureModeThreadLocal);
  if (error == cudaSuccess) {
    queued = slot->call.capture().has_value();
    error = cudaStreamEndCapture(key.stream, &captured);
  }
  if (error == cudaSuccess && queued && captured != nullptr)
    error = cudaGraphInstantiate(&slot->exec, captured, 0);
  if (captured != nullptr) cuda_warn(cudaGraphDestroy(captured), "cudaGraphDestroy");
  if (!queued || error != cudaSuccess || captured == nullptr || slot->exec == nullptr) {
    if (auto ok = recover(error, "capture du graphe TensorRT"); !ok) return ok;
    book_.captured(false, !queued                ? "enqueueV3 a échoué pendant la capture"
                          : error != cudaSuccess ? cudaGetErrorString(error)
                                                 : "graphe vide");
    book_.rewarm(pick.index);
    if (auto ok = retire(pick.index); !ok) return ok;
    // La capture enregistre, sans exécuter le calcul ; le direct fait l'image une seule fois.
    return direct();
  }
  admitted = admit();  // vérifier aussi la réserve persistante de cudaGraphInstantiate, avant tout rejeu
  if (!admitted) return std::unexpected(admitted.error());
  if (!*admitted) return direct();
  book_.captured(true);
  return replay();
}

}  // namespace kirari::gpu::cuda
