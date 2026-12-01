// L'interpolation par calques et la plaque de décor dans l'étage gpu (upscale_stage.h, docs/calques.md) :
// l'état d'une lecture, les décisions de layer_plan.h appliquées au GPU, et le journal de fin.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string_view>

#include "app/play/layer_plan.h"
#include "app/play/rife_plan.h"
#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

struct LayerSetup {
  // play.toml [interpolation] layers : les calques sur les images intermédiaires.
  bool layers = false;
  // La plaque (play.toml [interpolation] background_plate) : la sortie du SPAN de la lecture sur l'image clé,
  // reprise par les sources suivantes du plan.
  bool plate = false;
  bool fused = false;  // essai de warp et calques en un passage
  bool nvof_guard = false;
  bool trace = false;  // diagnostic par paire uniquement, aucune décision ne le lit
  constexpr bool plate_on() const { return plate; }
};

struct LayerTraceSource {
  SourceId id;
  std::int64_t pts_us;
  std::uint32_t epoch;
};

struct LayerTracePair {
  LayerTraceSource left;
  LayerTraceSource right;
  std::string_view scene_read;
  std::uint64_t ticket;
};

// Les images intermédiaires écrites directement dans le slot (BackendCaps::ring_targets) : pas avec les
// calques, qui composent sur place dans un tenseur avant l'écriture du slot.
constexpr bool layers_ring_direct(const LayerSetup& setup, bool direct) {
  return direct && !setup.layers;
}

// Cible facultative du warp fusionné. Le repli écrit le tenseur intermédiaire et laisse le slot à
// l'appelant. Seul un succès de warp_layered_ring consomme le protocole du slot.
struct LayerRingOutput {
  const gpu::RingTarget& target;
  bool written = false;
};

class LayerStage {
 public:
  // La taille de travail (work_shape, celle de la carte) ; le tenseur de la plaque, à la taille de sortie de
  // SPAN (out_shape), quand elle tourne.
  std::expected<void, Refusal> allocate(gpu::Backend& backend, const LayerSetup& setup,
                                        const gpu::Shape& work_shape, const gpu::Shape& out_shape,
                                        bool spanned);
  // La paire (a, b) arrive : sa carte (facts.scene) décide les calques de ses images intermédiaires et la
  // plaque de b ; une autre époque ou une coupe (pair_cut) repart de zéro. smooth_first ou smooth_second
  // (« Lisser les dessins tenus » mène la paire, ses instants ne sont plus ceux de la caméra) : ni calques ni
  // plaque. late_neighbour : caméra relue tard de la paire immédiatement précédente, même époque et plan,
  // certifiés par l'appelant ; elle reste soumise à l'accord de with_neighbour.
  void arrive(const PairFacts& facts, const LayerSetup& setup, bool smooth_first, bool smooth_second,
              const std::optional<NeighbourCamera>& late_neighbour = std::nullopt,
              const std::optional<LayerTracePair>& trace = std::nullopt);
  // Un saut, une nouvelle époque : la plaque et la paire s'oublient.
  void forget();
  bool pair_active() const { return pair_.has_value() || secondary_.has_value(); }
  // L'image intermédiaire à l'instant t, déjà dans out (warp de RIFE) : son décor repris de a et b.
  std::expected<void, Refusal> compose_pair(gpu::KernelOps& ops, const gpu::Tensor& a, const gpu::Tensor& b,
                                            const gpu::Tensor& out, float t, bool cubic);
  // true : warp et calques écrits. false : le chemin habituel reste à exécuter.
  std::expected<bool, Refusal> warp_pair(gpu::KernelOps& ops, const gpu::Tensor& a, const gpu::Tensor& b,
                                         const gpu::Tensor& out, const gpu::Motion& motion,
                                         const gpu::Motion* previous, float t, bool poses, bool cubic,
                                         LayerRingOutput* ring = nullptr);
  // SPAN de b vient d'être enfilé dans spanned : la clé copie sa sortie avant le grade. Pour une reprise,
  // seule l'éligibilité de cette source est notée ; aucune composition sur le tampon canonique.
  std::expected<void, Refusal> after_span(gpu::Backend& backend, const LayerSetup& setup,
                                          const gpu::Tensor& spanned);
  // Aucun grade de source rejouable à l'identique sur une deuxième image : une source gradée avant le warp
  // (ou dont le grade a été refusé) reste présentée sans plaque.
  void suppress_plate_for_grade();
  // Exclusivement pour le slot d'une source, sur la voie de SPAN : une copie distincte éventuellement
  // composée. Une source sans SPAN frais, une rupture ou un refus rendent le canonique inchangé.
  const gpu::Tensor& source_for_presentation(gpu::Backend& backend, const LayerSetup& setup,
                                             const gpu::Tensor& spanned, bool cubic);
  // Le journal de fin : paires avec calques, sans (par raison), clés et sources de la plaque.
  void log_summary(const LayerSetup& setup) const;

 private:
  // Miroir diagnostic uniquement de la clé effectivement copiée, distinct de celle prévue par PlateTrack.
  std::optional<LayerTracePair> trace_pair_;
  std::optional<LayerTraceSource> trace_key_;
  std::optional<LayerTraceSource> trace_pending_key_;
  void trace_forget(std::string_view why);
  void trace_plate(std::string_view action) const;
  std::optional<PairLayers> pair_;
  std::optional<PairLayers> secondary_;  // jamais de plaque persistante ni de warp fusionné multi-plans
  bool pair_layers_ = false;             // pair_ sert aussi aux images intermédiaires (setup.layers)
  bool fused_ = false;
  std::optional<std::array<std::uintptr_t, 2>> fused_sources_;
  PlateTrack plate_track_;
  NeighbourCameras neighbours_;
  PlateStep plate_step_;
  std::unique_ptr<gpu::TensorBuffer> plate_;
  std::unique_ptr<gpu::TensorBuffer> presentation_;  // jamais une entrée de warp, allouée au premier Use
  bool plate_ready_ = false;                         // plate_ tient la clé du suivi (sa copie est faite)
  bool key_pending_ = false;                         // la clé de la paire attend sa copie (after_span)
  bool plate_source_ready_ = false;                  // SPAN frais de la source de la paire actuelle
  bool presentation_ready_ = false;                  // la copie de cette source a été composée
  bool plate_refused_ = false;
  void refuse_plate(const Refusal& why, std::string_view where);
  struct Counts {
    std::uint64_t pairs = 0;            // paires qui ont des calques
    std::uint64_t borrowed = 0;         // dont avec la caméra lk d'une paire voisine
    std::uint64_t secondary_pairs = 0;  // avec un second plan qualifié, jamais par le warp fusionné
    std::uint64_t composed = 0;         // images intermédiaires composées
    std::uint64_t fused_composed = 0;
    std::uint64_t roundtrip_edges = 0;
    std::uint64_t roundtrip_camera_edges = 0;
    std::uint64_t roundtrip_camera_pairs = 0;
    std::uint64_t roundtrip_pairs = 0;
    std::uint64_t roundtrip_protected = 0;
    std::array<std::uint64_t, kLayerSkipCount> skipped{};
    std::uint64_t smooth = 0;  // paires menées par le Smooth
    double share = 0.0;        // somme des parts de décor des paires avec calques
    std::uint64_t keys = 0;    // images clés de la plaque
    std::uint64_t plated = 0;  // sources dont le décor vient de la plaque
    std::uint64_t plate_grade_skips = 0;
    std::uint64_t refused = 0;
  } counts_;
  int work_width_ = 0;
  int work_height_ = 0;
  bool refused_ = false;  // un refus du backend coupe calques et plaque pour la lecture
};

}  // namespace kirari::app::play
