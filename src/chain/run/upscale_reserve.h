// L'état de la réserve dans l'étage gpu (upscale_reserve.cpp) : ses tampons, sa propre fenêtre de
// TemporalFix et le second décodage qui la nourrit. Les comptes des emplacements : span_reserve.h.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <vector>

#include "chain/run/ahead_feed.h"
#include "chain/run/span_reserve.h"
#include "chain/run/temporal_window.h"
#include "core/frame.h"
#include "gpu/tensor.h"

namespace kirari::app::play {

// Images de la réserve : une seconde à 24 i/s, ~62 Mo chacune en 1080p vers 4K (l'image stabilisée et la
// sortie de SPAN en FP16).
inline constexpr std::size_t kReserveFrames = 24;

struct AheadWork {
  AheadFeed* feed = nullptr;
  bool active = false;  // fixé à l'allocation (UpscaleStage::reserve_possible)
  SpanReserve reserve;
  std::vector<std::unique_ptr<gpu::TensorBuffer>> rgb;      // image stabilisée, à la taille de travail
  std::vector<std::unique_ptr<gpu::TensorBuffer>> spanned;  // sortie de SPAN, non gradée
  TemporalBuffers temporal;                                 // la fenêtre du second décodage
  // L'entrée et la sortie de SPAN, fixes : le SPAN natif garde un graphe CUDA par jeu d'adresses (quatre au
  // plus), vingt-quatre emplacements l'en priveraient. Copiées depuis et vers l'emplacement.
  std::unique_ptr<gpu::TensorBuffer> stage_in;
  std::unique_ptr<gpu::TensorBuffer> stage_out;
  // L'image dont TemporalFix est enfilé et SPAN attend l'attente suivante : deux demi-pas, pour qu'une image
  // en direct n'attende jamais qu'une moitié du travail d'avance.
  struct Spanning {
    std::size_t slot = 0;
    std::int64_t pts_us = kNoPts;
  };
  std::optional<Spanning> spanning;
  // Les images reçues, déjà ingérées dans la fenêtre, qui attendent leurs kTemporalFixRadius suivantes.
  struct Waiting {
    SourceId id;
    std::int64_t pts_us = kNoPts;
    std::size_t raw = 0;
  };
  std::deque<Waiting> waiting;
  std::uint32_t epoch = 0;       // époque du second décodage
  std::uint32_t live_epoch = 0;  // époque de la lecture qui lui correspond
  bool started = false;
  std::int64_t head_pts = kNoPts;  // l'image en tête de la lecture
  std::optional<std::size_t> hit;  // son emplacement, s'il est prêt
  // Bilan : images calculées d'avance, reprises par la tête, et calculées pour rien (dessin tenu repris).
  std::uint64_t computed = 0;
  std::uint64_t taken = 0;
  std::uint64_t unused = 0;
};

}  // namespace kirari::app::play
