#include "gpu/cuda/backend/fused_captured_graphs.h"

#include <algorithm>
#include <format>

#include "core/log.h"
#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/cuda_warn.h"
#include "gpu/cuda/backend/fused_capture_policy.h"
#include "gpu/cuda/backend/shared_activations.h"

namespace kirari::gpu::cuda {
namespace {

using Result = FusedCapturedGraphs::Result;

// Garder le DeviceLost initial ou celui du drainage, et les diagnostics des deux opérations.
Result combine(Result calculation, Result cleanup) {
  if (calculation && cleanup) return {};
  if (cleanup) return std::unexpected(std::move(calculation.error()));
  if (calculation) return std::unexpected(std::move(cleanup.error()));
  if (calculation.error().code != RefusalCode::DeviceLost &&
      cleanup.error().code == RefusalCode::DeviceLost) {
    auto failure = std::move(cleanup.error());
    failure.detail += "; calcul : " + calculation.error().detail;
    return std::unexpected(std::move(failure));
  }
  auto failure = std::move(calculation.error());
  failure.detail += "; retrait : " + cleanup.error().detail;
  return std::unexpected(std::move(failure));
}

Result recover(cudaError_t error, std::string_view where) {
  if (sticky(error)) return std::unexpected(cuda_refusal(error, where));
  if (const auto lost = clear_error(); lost != cudaSuccess) return std::unexpected(lost_refusal(lost, where));
  return {};
}

struct Proof {
  bool done = false, whole_stream = false, whole_device = false;
  Result status;
};

// Rare : frontière explicite ou erreur de marque. Une erreur non collante ne prouve pas une fin.
// Même avec preuve de repli, rendre le premier refus à l'appelant. Sans preuve : backend partagé
// inutilisable, même si aucun code CUDA n'était officiellement collant.
Proof finish(cudaStream_t stream, cudaEvent_t event = nullptr) {
  constexpr std::string_view operation = "fin d'une chaîne CUDA capturée";
  const auto first = event ? cudaEventSynchronize(event) : cudaStreamSynchronize(stream);
  if (first == cudaSuccess) return {.done = true, .whole_stream = event == nullptr};
  if (auto ok = recover(first, operation); !ok) return {.status = std::move(ok)};
  Result prior = std::unexpected(cuda_refusal(first, operation));
  cudaError_t last = first;
  if (event) {
    last = cudaStreamSynchronize(stream);
    if (last == cudaSuccess) return {.done = true, .whole_stream = true, .status = std::move(prior)};
    if (auto ok = recover(last, operation); !ok) return {.status = combine(std::move(prior), std::move(ok))};
  }
  last = cudaDeviceSynchronize();
  if (last == cudaSuccess)
    return {.done = true, .whole_stream = true, .whole_device = true, .status = std::move(prior)};
  if (auto ok = recover(last, operation); !ok) return {.status = combine(std::move(prior), std::move(ok))};
  return {.status = refuse(RefusalCode::DeviceLost,
                           std::format("{} non prouvée, backend partagé inutilisable ({} puis {})", operation,
                                       cudaGetErrorName(first), cudaGetErrorName(last)))};
}

struct CaptureGuard {
  cudaStream_t stream;
  bool active = false;
  cudaGraph_t graph = nullptr;
  ~CaptureGuard() {
    if (active) cuda_warn(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture (exception)");
    if (graph) cuda_warn(cudaGraphDestroy(graph), "cudaGraphDestroy");
  }
  cudaError_t begin() {
    const auto error = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    active = error == cudaSuccess;
    return error;
  }
  cudaError_t end() {
    active = false;
    return cudaStreamEndCapture(stream, &graph);
  }
};

}  // namespace

struct FusedCapturedGraphs::Slot {
  FullKey key;
  std::shared_ptr<SharedActivations> arena;
  Calls calls;
  cudaGraphExec_t exec = nullptr;
  cudaEvent_t done = nullptr;
  std::uint64_t used = 0;
  bool pending = false, retiring = false, marked = false;

  ~Slot() {
    if (pending) {
      auto error = marked ? cudaEventSynchronize(done) : cudaStreamSynchronize(key.stream);
      if (error != cudaSuccess && !sticky(error) && clear_error() == cudaSuccess)
        error = cudaDeviceSynchronize();
      pending = error != cudaSuccess;
      cuda_warn(error, "fin exceptionnelle de chaîne CUDA");
    }
    if (exec) cuda_warn(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy");
    if (!pending) calls.release_after_completion();  // exec → occurrences → auxiliaires
    if (done) cuda_warn(cudaEventDestroy(done), "cudaEventDestroy");
  }
};

FusedCapturedGraphs::FusedCapturedGraphs(std::size_t capacity, std::string who)
    : book_(capacity, 3), slots_(std::max<std::size_t>(capacity, 1)), who_(std::move(who)) {}

FusedCapturedGraphs::~FusedCapturedGraphs() {
  try {
    const auto drained = clear_and_drain();
    if (!drained) log_channel("tensorrt")->warn("{} : {}", who_, drained.error().detail);
    const auto& c = book_.counters();
    if (!who_.empty() &&
        c.replays + c.captures + c.capture_failures + c.overflow + c.preparation_failures + c.forced_direct >
            0)
      log_channel("tensorrt")
          ->info(
              "{} : graphes CUDA, {} rejeux, {} captures, {} refusées, {} rejeux refusés, "
              "{} directs faute de place, {} préparations refusées, {} directs imposés",
              who_, c.replays, c.captures, c.capture_failures, c.launch_failures, c.overflow,
              c.preparation_failures, c.forced_direct);
  } catch (...) { /* le destructeur ne lève pas */
  }
}

FusedCapturedGraphs::Result FusedCapturedGraphs::remember(Result result) {
  if (!result && result.error().code == RefusalCode::DeviceLost &&
      (!failure_ || failure_->code != RefusalCode::DeviceLost))
    failure_ = result.error();
  return result;
}

FusedCapturedGraphs::Result FusedCapturedGraphs::invoke(Dispatch& dispatch, const void* cookie, Body body) {
  if (auto queued = body(cookie, dispatch); !queued)
    static_cast<void>(dispatch.fail(std::move(queued.error())));
  return dispatch.finish();
}

FusedCapturedGraphs::Result FusedCapturedGraphs::direct_impl(const void* cookie, Body body) {
  if (failure_) return std::unexpected(*failure_);
  Calls calls;
  auto dispatch = calls.dispatch(CaptureMode::Direct);
  return remember(invoke(dispatch, cookie, body));
}

FusedCapturedGraphs::Result FusedCapturedGraphs::retire(std::size_t index) {
  auto& slot = slots_[index];
  if (!slot || slot->retiring) return {};
  slot->retiring = true;
  ++retiring_;
  if (!slot->pending) {
    slot.reset();
    --retiring_;
    return {};
  }
  // Marque indépendante du warm, mais même objet événement. Elle est derrière tous les rejeux
  // de cette chaîne sur son stream d'origine, y compris ceux dont aucun événement n'a été posé.
  const auto error = cudaEventRecord(slot->done, slot->key.stream);
  slot->marked = error == cudaSuccess;
  return remember(recover(error, "marque de retrait de chaîne CUDA"));
}

FusedCapturedGraphs::Result FusedCapturedGraphs::collect() {
  if (retiring_ == 0) return {};
  for (auto& slot : slots_) {
    if (!slot || !slot->retiring) continue;
    const auto queried = slot->marked ? cudaEventQuery(slot->done) : cudaErrorInvalidResourceHandle;
    if (queried == cudaErrorNotReady) continue;
    if (queried != cudaSuccess) {
      if (auto ok = recover(queried, "retrait de chaîne CUDA"); !ok) return remember(std::move(ok));
      auto proof = finish(slot->key.stream);
      if (proof.done) {
        slot->pending = false;
        slot.reset();
        --retiring_;
      }
      if (!proof.status) return remember(std::move(proof.status));
    } else {
      slot->pending = false;
      slot.reset();
      --retiring_;
    }
  }
  return {};
}

FusedCapturedGraphs::Result FusedCapturedGraphs::clear() {
  book_.clear();
  last_arena_ = nullptr;
  Result status;
  for (std::size_t i = 0; i < slots_.size(); ++i) status = combine(std::move(status), retire(i));
  if (status) status = collect();
  return remember(std::move(status));
}

FusedCapturedGraphs::Result FusedCapturedGraphs::clear_and_drain(cudaStream_t trial) {
  book_.clear();
  last_arena_ = nullptr;
  Result status;
  bool bound = true;
  if (device_ >= 0) {
    const auto error = cudaSetDevice(device_);
    bound = error == cudaSuccess;
    if (!bound)
      status = refuse(RefusalCode::DeviceLost,
                      std::format("appareil de chaîne inaccessible au drain : {}", cudaGetErrorName(error)));
  }
  bool device_done = false, trial_done = trial == nullptr;
  if (trial && bound) {
    auto proof = finish(trial);
    trial_done = proof.done;
    device_done = proof.whole_device;
    status = combine(std::move(status), std::move(proof.status));
  }
  for (auto& slot : slots_) {
    if (!slot) continue;
    if (device_done || (trial && trial_done && slot->key.stream == trial)) slot->pending = false;
    if (slot->pending && bound) {
      auto proof = finish(slot->key.stream, slot->retiring && slot->marked ? slot->done : nullptr);
      if (proof.done) slot->pending = false;
      if (proof.whole_device) device_done = true;
      if (proof.whole_stream && slot->key.stream == trial) trial_done = true;
      status = combine(std::move(status), std::move(proof.status));
    }
  }
  if (device_done) {
    trial_done = true;
    for (auto& slot : slots_)
      if (slot) slot->pending = false;
  }
  const bool unresolved =
      !trial_done || std::ranges::any_of(slots_, [](const auto& slot) { return slot && slot->pending; });
  if (unresolved && (status || status.error().code != RefusalCode::DeviceLost))
    status = combine(std::move(status),
                     refuse(RefusalCode::DeviceLost, "fin GPU de chaîne non prouvée, backend inutilisable"));
  for (auto& slot : slots_) slot.reset();
  retiring_ = 0;
  // Tout échec explicite de drainage rend le détenteur impropre à la réutilisation. Préserver le
  // diagnostic existant de DeviceLost si une autre erreur suit.
  if (failure_) status = combine(std::unexpected(*failure_), std::move(status));
  if (!status) failure_ = status.error();
  return status;
}

void FusedCapturedGraphs::force_direct() {
  if (book_.forced()) return;
  const auto before = book_.counters();
  const auto status = clear();
  if (!status && !failure_) failure_ = status.error();
  book_.force_direct();
  try {
    log_channel("tensorrt")
        ->info(
            "{} : --no-fused-graphs, exécution directe après qualification "
            "({} captures, {} rejeux pendant le chargement) ; compteurs de lecture remis à zéro",
            who_, before.captures, before.replays);
  } catch (...) { /* la mesure reste directe même sans journal */
  }
}

FusedCapturedGraphs::Result FusedCapturedGraphs::evict_stale(const void* owner) {
  std::vector<CaptureVictim> candidates;
  for (std::size_t i = 0; i < slots_.size(); ++i) {
    const auto& slot = slots_[i];
    if (slot && !slot->retiring && slot->calls.holds(owner))
      candidates.push_back({.index = i, .last_used = slot->used, .holds_owner = true});
  }
  if (auto victim = oldest_stale_capture(candidates, tick_)) {
    book_.rewarm(*victim);  // invalider avant la marque, jamais un hit sur un slot en retrait
    return retire(*victim);
  }
  return {};
}

FusedCapturedGraphs::Result FusedCapturedGraphs::defer(std::size_t index, std::string_view reason,
                                                       const void* saturated_owner) {
  book_.defer_warm(index, reason,
                   saturated_owner ? kFusedCaptureSaturationRetry : GraphBook<FullKey>::kRetryAfterDirect);
  auto retired = retire(index);
  if (!retired) return retired;
  if (saturated_owner) return evict_stale(saturated_owner);
  return {};
}

FusedCapturedGraphs::Result FusedCapturedGraphs::warm(std::size_t index, const FullKey& key,
                                                      const std::shared_ptr<SharedActivations>& arena,
                                                      const void* cookie, Body body) {
  if (auto ok = retire(index); !ok) return ok;
  if (slots_[index]) {
    book_.rewarm(index);  // ancien index en retrait, aucun nouvel emplacement physique
    return direct_impl(cookie, body);
  }
  auto slot = std::make_unique<Slot>();
  slot->key = key;
  slot->arena = arena;
  slot->used = tick_;
  if (const auto error = cudaEventCreateWithFlags(&slot->done, cudaEventDisableTiming);
      error != cudaSuccess) {
    if (auto ok = recover(error, "événement chaîne CUDA"); !ok) return remember(std::move(ok));
    book_.defer_warm(index, "événement de chaîne refusé");
    return direct_impl(cookie, body);
  }
  slots_[index] = std::move(slot);
  auto& current = *slots_[index];
  current.pending = true;
  auto dispatch = current.calls.dispatch(CaptureMode::Warm);
  auto result = invoke(dispatch, cookie, body);
  if (!result) {
    book_.rewarm(index);
    return remember(combine(std::move(result), retire(index)));  // préfixe possible, pas de rerun
  }
  const auto marked = cudaEventRecord(current.done, key.stream);
  if (marked != cudaSuccess) {
    if (auto ok = recover(marked, "marque warm de chaîne"); !ok) return remember(std::move(ok));
    return defer(index, "marque de chaîne refusée");  // calcul déjà enfilé
  }
  if (dispatch.denied()) {
    const auto& denied = *dispatch.denied();
    if (denied.kind == CaptureDeny::ColdDirect) {
      book_.rewarm(index);  // direct amorcé utilement, réessayer au prochain ticket
      return retire(index);
    }
    return defer(index, denied.refusal.detail,
                 denied.kind == CaptureDeny::Saturated ? dispatch.denied_owner() : nullptr);
  }
  return {};
}

FusedCapturedGraphs::Result FusedCapturedGraphs::capture(std::size_t index, const void* cookie, Body body) {
  auto& slot = *slots_[index];
  const auto queried = cudaEventQuery(slot.done);
  if (queried == cudaErrorNotReady) return direct_impl(cookie, body);  // garder warm, pas d'attente hôte
  if (queried != cudaSuccess) {
    if (auto ok = recover(queried, "fin warm de chaîne"); !ok) return remember(std::move(ok));
    if (auto ok = defer(index, "fin warm de chaîne refusée"); !ok) return ok;
    return direct_impl(cookie, body);
  }
  slot.pending = false;
  const auto admit = [&]() -> std::expected<bool, Refusal> {
    if (slot.calls.size() == 0) return true;  // natif pur : pas de réserve de contextes
    if (auto ok = TrtCapturedCall::headroom(); !ok) {
      if (ok.error().code == RefusalCode::DeviceLost) return std::unexpected(ok.error());
      if (auto recovered = recover(cudaSuccess, "marge capture de chaîne"); !recovered)
        return std::unexpected(recovered.error());
      if (auto deferred = defer(index, ok.error().detail); !deferred)
        return std::unexpected(deferred.error());
      return false;
    }
    return true;
  };
  auto admitted = admit();
  if (!admitted) return remember(std::unexpected(admitted.error()));
  if (!*admitted) return direct_impl(cookie, body);
  if (auto armed = slot.calls.arm_after_warm(); !armed) {
    if (armed.error().code == RefusalCode::DeviceLost) return remember(std::move(armed));
    if (auto ok = defer(index, armed.error().detail); !ok) return ok;
    return direct_impl(cookie, body);
  }
  Result queued;
  CaptureGuard guard{slot.key.stream};
  auto error = guard.begin();
  if (error == cudaSuccess) {
    auto dispatch = slot.calls.dispatch(CaptureMode::Capture);
    queued = invoke(dispatch, cookie, body);
    error = guard.end();
  }
  if (error == cudaSuccess && queued && guard.graph) error = cudaGraphInstantiate(&slot.exec, guard.graph, 0);
  const bool nonempty = guard.graph != nullptr;
  if (guard.graph) {
    const auto destroyed = cudaGraphDestroy(std::exchange(guard.graph, nullptr));
    if (sticky(destroyed))
      return remember(
          combine(std::move(queued), std::unexpected(cuda_refusal(destroyed, "cudaGraphDestroy"))));
    if (error == cudaSuccess) error = destroyed;
  }
  if (!queued && queued.error().code == RefusalCode::DeviceLost) return remember(std::move(queued));
  if (error != cudaSuccess || !queued || !nonempty || !slot.exec) {
    if (auto ok = recover(error, "capture de chaîne CUDA"); !ok) return remember(std::move(ok));
    book_.captured(false, !queued                ? std::string_view(queued.error().detail)
                          : error != cudaSuccess ? std::string_view(cudaGetErrorString(error))
                                                 : std::string_view("graphe vide"));
    book_.rewarm(index);
    if (auto ok = retire(index); !ok) return ok;
    return direct_impl(cookie, body);  // aucun calcul n'a tourné pendant la capture
  }
  // Le graphe source est déjà rendu ; l'admission refusée pourra rendre l'exec puis les contextes.
  admitted = admit();
  if (!admitted) return remember(std::unexpected(admitted.error()));
  if (!*admitted) return direct_impl(cookie, body);
  book_.captured(true);
  return replay(index, cookie, body);
}

FusedCapturedGraphs::Result FusedCapturedGraphs::replay(std::size_t index, const void* cookie, Body body) {
  auto& slot = *slots_[index];
  slot.pending = true;
  const auto error = cudaGraphLaunch(slot.exec, slot.key.stream);
  if (error == cudaSuccess) return {};
  if (auto ok = recover(error, "rejeu de chaîne CUDA"); !ok) return remember(std::move(ok));
  book_.launch_failed(index);
  book_.rewarm(index);
  if (auto ok = retire(index); !ok) return ok;
  return direct_impl(cookie, body);
}

FusedCapturedGraphs::Result FusedCapturedGraphs::launch_impl(cudaStream_t stream,
                                                             const std::shared_ptr<SharedActivations>& arena,
                                                             const Key& key, const void* cookie, Body body) {
  if (failure_) return std::unexpected(*failure_);
  if (auto ok = collect(); !ok) return ok;
  if (!stream || !arena || book_.skip()) return direct_impl(cookie, body);
  if (device_ < 0) {
    if (auto ok = cuda_check(cudaGetDevice(&device_), "appareil de capture composée"); !ok)
      return remember(std::move(ok));
  }
  const FullKey physical{key, stream, arena.get(), arena->data(), arena->generation()};
  if (last_arena_ && (last_arena_ != physical.arena || last_memory_ != physical.memory ||
                      last_generation_ != physical.generation)) {
    if (auto ok = clear(); !ok) return ok;
  }
  last_arena_ = physical.arena;
  last_memory_ = physical.memory;
  last_generation_ = physical.generation;
  ++tick_;
  const auto pick = book_.next(physical);
  if (pick.step == GraphStep::Direct || pick.step == GraphStep::Overflow) return direct_impl(cookie, body);
  if (pick.step == GraphStep::Warm) return warm(pick.index, physical, arena, cookie, body);
  auto& slot = slots_[pick.index];
  if (!slot || slot->retiring || slot->key != physical || (pick.step == GraphStep::Replay && !slot->exec)) {
    book_.rewarm(pick.index);
    if (auto ok = retire(pick.index); !ok) return ok;
    return direct_impl(cookie, body);
  }
  slot->used = tick_;
  return pick.step == GraphStep::Capture ? capture(pick.index, cookie, body)
                                         : replay(pick.index, cookie, body);
}

}  // namespace kirari::gpu::cuda
