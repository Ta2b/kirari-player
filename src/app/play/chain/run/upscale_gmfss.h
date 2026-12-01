// GMFSS Fortuna Union dans l'étage gpu (upscale_stage.h, upscale_gmfss.cpp) : les tenseurs de ses deux
// graphes et de ses splats, l'image du milieu d'une paire forte (le mélange) et l'entrée de RIFE sur ses
// demi-paires.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/cadence.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"
#include "kernels/spec/gmfss.h"

namespace kirari::app::play {

// Le choix de l'étage (UpscaleSetup::gmfss) : rien ou GMFSS seul, une fusion à chaque instant.
enum class GmfssUse : std::uint8_t { Off, Only };

struct GmfssSetup {
  GmfssUse use = GmfssUse::Off;
  gpu::Engine* pair = nullptr;
  gpu::Engine* fusion = nullptr;
  bool direct_splats = false;
};

struct GmfssBuffers {
  struct FeatureViews {
    using Planes = std::array<gpu::Tensor, kernels::kGmfssLevels>;
    std::array<Planes, 4> banks;
    std::array<std::array<std::size_t, kernels::kGmfssLevels>, 2> outputs{};
    std::array<std::array<std::size_t, 2>, 2> bound{{{0, 1}, {2, 3}}};
    bool present = false;
    bool moved = false;
  };

  // Un splat du lot : le côté (0 depuis a, 1 depuis b), sa source, son mouvement et sa tranche de warped.
  struct Splat {
    int side = 0;
    gpu::Tensor source;
    gpu::Tensor motion;
    gpu::Tensor warped;
  };
  std::unique_ptr<gpu::TensorBuffer> frames;  // 1 × 6 × ph × pw
  // Tenseurs des graphes. Les sorties de la paire sont en double (« half0 » et « half0#1 ») : la paire
  // suivante, sur sa voie (gpu::Lane::Pair), écrit l'autre jeu pendant que les fusions lisent celui-ci ;
  // warped et time sont communs. set : le jeu de la paire en cours.
  std::vector<std::pair<std::string, std::unique_ptr<gpu::TensorBuffer>>> named;
  std::array<std::vector<gpu::Tensor>, 2> pair_outputs;  // ordre du moteur, par jeu
  std::array<std::vector<gpu::Tensor>, 2> fusion_inputs;
  std::array<std::vector<Splat>, 2> splats;
  FeatureViews features;  // quatre banques existantes, liées par côté pour éviter la copie de A
  std::uint32_t set = 0;
  std::vector<gpu::KernelOps::SplatJob> jobs;
  gpu::Tensor time;                        // l'entrée « time » de la fusion
  std::unique_ptr<gpu::TensorBuffer> out;  // sortie de la fusion, 1 × 3 × ph × pw
  bool pair_ready = false;
  std::uint64_t pairs = 0;            // passes du graphe « paire »
  std::uint64_t last_pair_right = 0;  // numéro de B à la dernière passe, zéro tant qu'elle est en avance
  std::uint64_t fusions = 0;          // passes de la fusion
  // La paire suivante en avance (upscale_gmfss.cpp, run_gmfss_ahead) : dès que l'image d'après est ingérée en
  // avance, son graphe « paire » part dans l'autre jeu, derrière le travail de la paire en cours. À son
  // arrivée, la paire n'attend plus ses 12 à 35 ms : le pic tombe pendant la paire d'avant.
  bool ahead_queued = false;
  std::uint32_t ahead_frame = 0;  // SourceId::value de l'image d'après
  std::uint32_t ahead_epoch = 0;
  std::uint64_t ahead_left = 0;   // numéro de l'image de gauche (source_serial_)
  std::uint64_t ahead_pairs = 0;  // paires lancées en avance
  std::uint64_t ahead_used = 0;   // et reprises à l'arrivée de leur image
  // Une paire reprise sans fusion (calme, tenue, ou sans crédit) a coûté sa paire pour rien ; la suivante
  // attend alors une fusion faite à la demande avant de repartir en avance.
  bool ahead_adopted = false;
  std::uint64_t fusions_seen = 0;
  bool ahead_cool = false;
  std::uint64_t ahead_wasted = 0;
  std::uint64_t ahead_adopted_all_late = 0;  // avance reprise, puis tous les intermédiaires en retard
  std::uint64_t ahead_declined_expired = 0;  // avance évitée, source droite déjà derrière l'horloge
  // Passes à l'arrivée (GMFSS seul, upscale_early.cpp) : la fusion de chaque instant de la paire, enfilée dès
  // outputs() dans son tampon (1 × 3 × ph × pw) au lieu d'une au slot, recadrée au slot. early_t[k] < 0 :
  // rien d'enfilé pour la sortie k.
  std::array<std::unique_ptr<gpu::TensorBuffer>, core::kMaxInstantsPerPair> early;
  std::array<float, core::kMaxInstantsPerPair> early_t{};
  std::uint64_t early_fusions = 0;
};

}  // namespace kirari::app::play
