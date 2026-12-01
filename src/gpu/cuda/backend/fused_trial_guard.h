// Frontière d'un essai composé sur un Scratch. Réutilise les drains du registre et des moteurs A.
#pragma once

#include <optional>
#include <span>
#include <string_view>

#include "gpu/cuda/backend/fused_captured_graphs.h"
#include "gpu/cuda/backend/fused_trial_refusal.h"
#include "gpu/cuda/backend/trt_engine.h"

namespace kirari::gpu::cuda::fused_trial {

class Guard {
 public:
  // Déclarer après l'arène privée éventuelle, le scratch, le registre et le tableau motors ;
  // les poids et toutes les E/S restent vivants jusqu'au drainage. Le refus de nettoyage survit
  // dans failure chez le moteur parent même si l'essai local disparaît.
  Guard(FusedCapturedGraphs& graphs, std::span<TrtEngine* const> motors, cudaStream_t stream,
        std::optional<Refusal>& failure, std::string_view operation)
      : graphs_(&graphs), motors_(motors), stream_(stream), failure_(failure), operation_(operation) {}
  // Encodeur sans graphe composé : finish_trial du moteur direct prouve aussi la fin du flux entier,
  // même si la dernière passe était native. Garder au moins un moteur dans motors.
  Guard(std::span<TrtEngine* const> motors, cudaStream_t stream, std::optional<Refusal>& failure,
        std::string_view operation)
      : graphs_(nullptr), motors_(motors), stream_(stream), failure_(failure), operation_(operation) {}
  Guard(const Guard&) = delete;
  Guard& operator=(const Guard&) = delete;
  ~Guard() {
    if (!finished_) {
      try {
        static_cast<void>(finish());
      } catch (...) { /* le destructeur ne lève pas */
      }
    }
  }

  [[nodiscard]] Result finish() {
    if (!finished_) {
      // Avant les contextes directs : le registre possède les contextes des occurrences, qui
      // doivent disparaître avant tout moteur. Le drain du flux entier couvre même le natif pur.
      if (graphs_)
        if (auto done = graphs_->clear_and_drain(stream_); !done) record(std::move(done.error()));
      for (TrtEngine* motor : motors_) {
        if (!motor) continue;
        const auto status = motor->finish_trial(stream_);
        if (!status.clean()) record(TrtEngine::trial_refusal(status, operation_));
      }
      finished_ = true;
    }
    if (failure_) return std::unexpected(*failure_);
    return {};
  }

 private:
  void record(Refusal refusal) {
    failure_ = failure_ ? merge(std::move(*failure_), std::move(refusal)) : std::move(refusal);
  }
  FusedCapturedGraphs* graphs_;
  std::span<TrtEngine* const> motors_;
  cudaStream_t stream_;
  std::optional<Refusal>& failure_;
  std::string_view operation_;
  bool finished_ = false;
};

}  // namespace kirari::gpu::cuda::fused_trial
