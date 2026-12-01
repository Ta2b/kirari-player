// Registre des chaînes mixtes TensorRT/CUDA : chaque exec possède ses occurrences et survit jusque
// derrière sa dernière utilisation. FusedGraphs reste provisoirement le chemin historique des
// familles non migrées ; aucun moteur n'utilise simultanément les deux registres.
#pragma once

#include <array>
#include <cuda_runtime_api.h>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gpu/cuda/backend/trt_captured_call.h"
#include "gpu/graph_book.h"

namespace kirari::gpu::cuda {

class FusedCapturedGraphs {
 public:
  using Calls = CapturedCalls<TrtCapturedCall>;
  using Dispatch = Calls::Dispatch;
  using Result = std::expected<void, Refusal>;
  struct Key {
    std::array<std::uintptr_t, 7> values{};  // discriminants historiques de la famille
    std::size_t scratch_offset = 0;
    std::uint64_t route_extra = 0;
    std::size_t l2_persisting = 0, l2_window = 0;
    friend bool operator==(const Key&, const Key&) = default;
  };

  FusedCapturedGraphs(std::size_t capacity, std::string who);
  ~FusedCapturedGraphs();
  FusedCapturedGraphs(const FusedCapturedGraphs&) = delete;
  FusedCapturedGraphs& operator=(const FusedCapturedGraphs&) = delete;

  // Run(Dispatch&) : le corps ne pose jamais de bindings pendant Capture. Le registre termine la
  // passe (contrôle de cardinalité), et sur Replay ne rappelle aucun corps, ni alloc ni événement.
  template <class Run>
  Result launch(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena, const Key& key,
                const Run& run) {
    return launch_impl(stream, arena, key, &run, [](const void* cookie, Dispatch& dispatch) {
      return (*static_cast<const Run*>(cookie))(dispatch);
    });
  }

  // Amorçage utile / comparaison symétrique directe des essais, sans désactiver le registre de lecture.
  template <class Run>
  Result direct(const Run& run) {
    return direct_impl(&run, [](const void* cookie, Dispatch& dispatch) {
      return (*static_cast<const Run*>(cookie))(dispatch);
    });
  }

  [[nodiscard]] Result clear();  // invalide et marque le retrait, normalement sans attente hôte
  [[nodiscard]] Result clear_and_drain(cudaStream_t trial = nullptr);  // frontière de durée de vie
  void force_direct();  // ablation historique ; un refus de drain est retenu pour le prochain appel
  std::string take_notice() { return book_.take_notice(); }
  const GraphCounters& counters() const { return book_.counters(); }
  std::size_t logical_keys() const { return book_.size(); }

 private:
  struct FullKey {
    Key logical;
    cudaStream_t stream = nullptr;
    const SharedActivations* arena = nullptr;
    const void* memory = nullptr;
    std::uint64_t generation = 0;
    friend bool operator==(const FullKey&, const FullKey&) = default;
  };
  struct Slot;
  using Body = Result (*)(const void*, Dispatch&);
  Result launch_impl(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena, const Key& key,
                     const void* cookie, Body body);
  Result direct_impl(const void* cookie, Body body);
  static Result invoke(Dispatch& dispatch, const void* cookie, Body body);
  Result warm(std::size_t index, const FullKey& key, const std::shared_ptr<SharedActivations>& arena,
              const void* cookie, Body body);
  Result capture(std::size_t index, const void* cookie, Body body);
  Result replay(std::size_t index, const void* cookie, Body body);
  Result retire(std::size_t index);
  Result collect();
  Result evict_stale(const void* owner);
  Result defer(std::size_t index, std::string_view reason, const void* saturated_owner = nullptr);
  Result remember(Result result);

  GraphBook<FullKey> book_;
  std::vector<std::unique_ptr<Slot>> slots_;
  std::size_t retiring_ = 0;
  std::uint64_t tick_ = 0;
  const SharedActivations* last_arena_ = nullptr;
  const void* last_memory_ = nullptr;
  std::uint64_t last_generation_ = 0;
  int device_ = -1;
  std::optional<Refusal> failure_;
  std::string who_;
};

}  // namespace kirari::gpu::cuda
