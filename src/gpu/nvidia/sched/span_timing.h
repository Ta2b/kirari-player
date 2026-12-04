// Le temps du SPAN FP8 et de sa variante à accumulateur f16, pour la porte de vitesse de la dérivation
// (nets/span/backend.cpp, C02-01) : les deux mesurés de la même façon, dans le même processus, sur le même
// flux.
//
//   - comme en lecture : le corps du réseau rejoué par un graphe CUDA, la queue lancée en direct
//     (nets/span/engine.cpp) ;
//   - des événements CUDA autour de chaque lot, chaque retour vérifié (C02-06) : un événement qui échoue
//     refuse la mesure, il ne compte pas 0 ms ;
//   - des tours intercalés (FP8, f16 puis f16, FP8…), pour qu'une charge qui passe les touche
//     également ; la médiane des tours ;
//   - de petits lots (kTimingWarmup + kTimingRuns passes), chacun suivi d'un rapport « mesure du temps » : la
//     préparation qui tourne pendant la lecture y rend la carte (pause_for_playback, C02-02).
#pragma once

#include <cuda_runtime_api.h>
#include <expected>

#include "core/types.h"
#include "gpu/backend.h"

namespace kirari::gpu::cuda {

class SpanFp8Net;

// Une passe de chauffe, puis deux passes chronométrées, par lot ; onze tours.
inline constexpr int kTimingWarmup = 1;
inline constexpr int kTimingRuns = 2;
inline constexpr int kTimingRounds = 11;

// Ce qui se mesure : input en FP16 NCHW 1×3×H×W ; output_fp8 en 1×3×2H×2W. fp8_acc16 peut manquer (rien n'est
// alors mesuré pour lui, 0 ms).
struct SpanTimingSet {
  SpanFp8Net* fp8 = nullptr;
  SpanFp8Net* fp8_acc16 = nullptr;
  int width = 0;
  int height = 0;
  void* input = nullptr;
  void* output_fp8 = nullptr;
};

struct SpanTimes {
  double fp8_ms = 0.0;
  double fp8_acc16_ms = 0.0;
};

// Les médianes d'une passe de chaque réseau, mesurées sur stream (la priorité la plus basse, celle de la
// dérivation). progress.report reçoit « mesure du temps » après chaque lot ; Cancelled si progress.stop le
// demande. Refus : un lancement, une capture de graphe ou un événement CUDA qui échoue.
std::expected<SpanTimes, Refusal> time_span_set(const SpanTimingSet& set, cudaStream_t stream,
                                                Progress& progress, float from, float to);

}  // namespace kirari::gpu::cuda
