// Banc de l'étage gpu (upscale_stage.h) sans GPU : un backend factice dont les noyaux et les
// moteurs enregistrent leurs appels au lieu de calculer, les mesures de chaque paire dictées par
// le test, des images hôte vides, et une boîte de main qui garde les RingFrame reçus. Ce qui se
// teste : le nombre de sorties par image, leurs pts et leurs sources, coupes et dessins tenus,
// le facteur changé en direct, le seek, le protocole des slots et des sémaphores.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/pipeline.h"
#include "app/play/upscale_stage.h"
#include "app/play/video_stage.h"
#include "core/frame.h"
#include "core/ring.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"
#include "gpu/rife_features.h"
#include "kernels/spec/scene_flow.h"
#include "kernels/spec/span_tiles.h"

namespace kirari::app::play::test {

// Un moteur nommé par ses entrées et sorties ; l'étage ne fait que l'enfiler.
class FakeEngine final : public gpu::Engine, public gpu::RifeFeatureHints {
 public:
  FakeEngine(std::string name, std::vector<std::string> inputs, std::vector<std::string> outputs)
      : name_(std::move(name)), inputs_(std::move(inputs)), outputs_(std::move(outputs)) {}
  const std::string& name() const { return name_; }
  // next_warm accepté (comme le RIFE fusionné de Vulkan) ; faux par défaut. warm_asked : ses appels.
  void offer_warm(bool on) { warm_ = on; }
  int warm_asked() const { return warm_asked_; }
  bool next_warm() override {
    ++warm_asked_;
    return warm_;
  }
  // Ce que l'étage annonce de l'encodage gardé (RIFE fusionné) : même paire, paire qui suit.
  void next_times_only() override { ++times_only_; }
  void next_pair_follows() override { ++follows_; }
  int times_only() const { return times_only_; }
  int follows() const { return follows_; }
  void next_rife_features(gpu::RifeFeatureRequest request) override { features_.push_back(request); }
  const auto& feature_requests() const { return features_; }
  void offer_gmfss_reuse() { gmfss_reuse_ = true; }
  bool next_gmfss_pair(bool follows) override { return gmfss_reuse_ && follows; }
  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  // Les tuiles qui bougent : la grille offerte (aucune par défaut) ; chaque demande acceptée garde le tenseur
  // de sa sortie d'avant (0 : nul), lu par le test une fois l'étage arrêté.
  void offer_tiles(const kernels::SpanTileGrid& grid) { grid_ = grid; }
  kernels::SpanTileGrid span_tile_grid() const override { return grid_; }
  bool next_span_tiles(std::span<const std::uint8_t> core, int /*shift_x*/, int /*shift_y*/,
                       const gpu::Tensor* previous) override {
    if (!grid_.usable() || core.empty()) return false;  // vide : une demande annulée
    tiles_from_.push_back(previous != nullptr ? previous->handle : 0U);
    return true;
  }
  const std::vector<std::uintptr_t>& tiles_from() const { return tiles_from_; }

 private:
  std::string name_;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
  kernels::SpanTileGrid grid_;
  std::vector<std::uintptr_t> tiles_from_;
  bool warm_ = false;
  bool gmfss_reuse_ = false;
  int warm_asked_ = 0;
  std::vector<gpu::RifeFeatureRequest> features_;
  int times_only_ = 0;
  int follows_ = 0;
};

// Une écriture du ring, telle que le backend l'a reçue.
struct RingWritten {
  std::uint32_t slot = 0;
  std::uint64_t wait_value = 0;
  std::uint64_t signal_value = 0;
  std::uint32_t source = 0;
  bool plated = false;
};

// Une écriture YUV de l'export (write_yuv), telle que le backend l'a reçue.
struct YuvWritten {
  std::uintptr_t luma = 0;  // l'image de la cible
  std::uint64_t done_value = 0;
};

// Le backend et ses noyaux : chaque appel va dans le journal (« ingest 3 », « engine span »,
// « rife_input »…), les mesures d'une paire viennent du test par l'identité des images ingérées
// dans les tenseurs mesurés, tout le reste réussit sans rien calculer.
class FakeBackend final : public gpu::Backend, public gpu::KernelOps {
 public:
  // Mesures de la paire (left, right) ; sans entrée, une paire qui bouge (ni coupe ni dessin tenu).
  void score(SourceId left, SourceId right, double scene_score, std::uint32_t worst_block,
             bool identical = false);
  // L'écart de chaque bloc (PairScores::blocks), donné à chaque paire mesurée ; vide par défaut.
  void offer_blocks(std::vector<std::uint32_t> blocks, std::uint32_t cols) {
    const std::scoped_lock lock(mutex_);
    blocks_ = std::move(blocks);
    blocks_x_ = cols;
  }
  // scores_start et scores_take offerts ; faux : refusés comme par un backend qui ne les a pas.
  void offer_ahead(bool on) { ahead_ = on; }
  // Le nombre de voies de calcul que disent les capacités ; 1 par défaut.
  void offer_lanes(int lanes) { lanes_ = lanes; }
  // Le contrat CUDA (sans aucun GPU réel), pour les politiques réservées à ce backend.
  void offer_cuda(bool on) { cuda_ = on; }
  // Cette image est refusée à l'ingestion (VendorCallFailed).
  void refuse_ingest(SourceId id) { refused_ = id; }
  // Ce moteur (« span », « rife »…) refuse chaque lancement (VendorCallFailed).
  void refuse_engine(std::string name) {
    const std::scoped_lock lock(mutex_);
    refused_engine_ = std::move(name);
  }
  // rife_pair offert ; faux par défaut : refusé comme par un backend qui ne l'a pas.
  void offer_rife_pair(bool on) { rife_pair_ = on; }
  // BackendCaps::ring_targets : warp_blend_ring et les autres écrivent le slot (written()) au lieu
  // d'un tenseur ; faux par défaut.
  void offer_ring_targets(bool on) { ring_targets_ = on; }
  void offer_layered(bool on) { layered_ = on; }
  // BackendCaps::yuv_targets : write_yuv écrit la cible (yuv_written()) et la signale aussitôt ;
  // faux par défaut.
  void offer_yuv_targets(bool on) { yuv_targets_ = on; }
  // Le débandage à l'ingestion ; faux par défaut.
  void offer_deband_on_ingest(bool on) { grade_ = on; }
  bool debands_on_ingest() const override { return grade_; }
  // Le mouvement maximal que rendent flow_max_now et flow_max_take, en pixels ; 0 par défaut.
  void motion_max(float pixels) {
    const std::scoped_lock lock(mutex_);
    motion_max_ = pixels;
  }

  std::vector<std::string> log() const;
  std::size_t count(std::string_view entry) const;  // entrées du journal égales à entry
  // Le même journal, chaque entrée précédée de la voie où elle a été enfilée (« measure ingest 3 »,
  // « upscale engine span », « interpolate rife_input »).
  std::vector<std::string> laned() const;
  // Le tenseur écrit par chaque appel de rife_crop ou rife_input, dans l'ordre.
  std::vector<std::uintptr_t> targets(std::string_view entry) const;
  std::vector<RingWritten> written() const;
  std::vector<YuvWritten> yuv_written() const;

  // gpu::Backend
  gpu::BackendCaps capabilities() const override {
    return {.name = cuda_ ? "cuda" : "factice",
            .device_name = "aucun",
            .lanes = lanes_,
            .ring_targets = ring_targets_,
            .yuv_targets = yuv_targets_};
  }
  gpu::DeviceMatch match(const DeviceUuid& /*render_device*/) const override {
    return gpu::DeviceMatch::Same;
  }
  std::expected<gpu::Artifact, Refusal> build(const gpu::ModelSpec& model, const gpu::ShapeSet& /*shapes*/,
                                              gpu::Progress& /*progress*/) override;
  std::expected<std::unique_ptr<gpu::Engine>, Refusal> load(const gpu::Artifact& artifact) override;
  std::expected<std::unique_ptr<gpu::TensorBuffer>, Refusal> alloc_tensor(gpu::TensorType type,
                                                                          const gpu::Shape& shape) override;
  gpu::KernelOps* kernels() override { return this; }
  void use_lane(gpu::Lane lane) override {
    const std::scoped_lock lock(mutex_);
    lane_ = lane;
  }
  std::expected<void, Refusal> enqueue(gpu::Engine& engine, std::span<const gpu::Tensor> inputs,
                                       std::span<gpu::Tensor> outputs) override;
  // Note « enqueue_ring » puis le chemin commun (enqueue et write_ring, chacun dans le journal).
  std::expected<void, Refusal> enqueue_ring(gpu::Engine& engine, std::span<const gpu::Tensor> inputs,
                                            std::span<gpu::Tensor> outputs,
                                            const gpu::RingTarget& target) override {
    if (auto ok = note("enqueue_ring"); !ok) return ok;
    return gpu::Backend::enqueue_ring(engine, inputs, outputs, target);
  }
  std::expected<gpu::Fence, Refusal> signal() override { return gpu::Fence{.handle = 1, .value = ++fence_}; }
  std::expected<void, Refusal> wait(const gpu::Fence& /*fence*/) override { return {}; }

  // gpu::KernelOps
  std::expected<void, Refusal> ingest(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                      const gpu::Tensor& rgb) override;
  // La composition des calques et de la plaque : provenance du tenseur modifié, sans calcul RGB factice.
  std::expected<void, Refusal> compose_layers(const LayerJob& job) override;
  std::expected<void, Refusal> warp_layered(const LayerJob& job, const gpu::Motion& /*motion*/,
                                            const gpu::Motion* /*previous*/, float /*t*/, bool /*poses*/,
                                            bool same_sources) override {
    if (!layered_) return refuse(RefusalCode::FormatUnsupported, "pas de warp avec calques");
    return note(same_sources ? "warp_layered reprise" : "warp_layered", job.out.handle);
  }
  std::expected<void, Refusal> warp_layered_ring(const LayerJob& /*job*/, const gpu::Motion& /*motion*/,
                                                 const gpu::Motion* /*previous*/, float /*t*/, bool /*poses*/,
                                                 bool same_sources, const gpu::RingTarget& ring) override {
    if (!layered_ || !ring_targets_)
      return refuse(RefusalCode::FormatUnsupported, "pas de warp avec calques dans le ring");
    if (ring.sync.signal_value <= ring.sync.wait_value)
      return refuse(RefusalCode::SequenceOrder, "protocole de ring refusé");
    return note_ring(same_sources ? "warp_layered_ring reprise" : "warp_layered_ring", ring);
  }
  // La sortie porte l'image de l'entrée, comme SPAN (l'ancre de la reprise, upscale_reuse.h).
  std::expected<void, Refusal> resample(const gpu::Tensor& in, kernels::Filter filter,
                                        const gpu::Tensor& out) override;
  std::expected<void, Refusal> gmfss_frames(const gpu::Tensor& a, const gpu::Tensor& b,
                                            const gpu::Tensor& /*frames*/) override {
    note_pair(a, b, gmfss_pairs_);
    return note("gmfss_frames");
  }
  // Les deux sources de chaque entrée du graphe « paire » de GMFSS, dans l'ordre.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> gmfss_pairs() const {
    const std::scoped_lock lock(mutex_);
    return gmfss_pairs_;
  }
  // L'instant de chaque lot de splats (soft_splat_fill), dans l'ordre.
  std::expected<void, Refusal> soft_splat_fill(std::span<const gpu::KernelOps::SplatJob> jobs,
                                               const gpu::Tensor& /*time*/, float t) override {
    // La composition : quatre splats sur la grille du mouvement, avec leur couverture, notés à part.
    const bool covered = std::ranges::all_of(jobs, [](const SplatJob& job) { return job.coverage; });
    if (jobs.size() == 4 && covered) return note("soft_splat_grid");
    if (jobs.size() != 8)
      return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "huit splats attendus"});
    note_t(splat_ts_, t);
    for (std::size_t i = 0; i < jobs.size(); ++i) {
      if (auto ok = note(std::format("splat GMFSS source {}", i), jobs[i].source.handle); !ok) return ok;
    }
    return note("soft_splat_fill");
  }
  std::expected<void, Refusal> gmfss_compose(const ComposeJob& job) override {
    return note("gmfss_compose", job.out.handle);
  }
  std::expected<void, Refusal> gmfss_still(const StillJob& job) override {
    return note("gmfss_still", job.key.handle);
  }
  std::vector<float> splat_ts() const {
    const std::scoped_lock lock(mutex_);
    return splat_ts_;
  }
  std::expected<void, Refusal> rife_crop(const gpu::Tensor& /*padded*/, const gpu::Tensor& out) override {
    return note("rife_crop", out.handle);
  }
  std::expected<void, Refusal> warp_blend(const gpu::Tensor& a, const gpu::Tensor& b,
                                          const gpu::Motion& /*motion*/, float t,
                                          const gpu::Tensor& /*out*/) override {
    note_warp(a, b);
    note_t(warp_ts_, t);
    return note("warp_blend");
  }
  // Les images (left, right) que lit chaque warp, dans l'ordre : celles ingérées dans a et b, ou passées
  // par SPAN jusqu'à eux ; 0 pour un tenseur sans image.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> warp_pairs() const {
    const std::scoped_lock lock(mutex_);
    return warp_pairs_;
  }
  struct WarpRead {
    std::uint32_t left = 0, right = 0;
    bool left_plated = false, right_plated = false;
    bool operator==(const WarpRead&) const = default;
  };
  std::vector<WarpRead> warp_reads() const {
    const std::scoped_lock lock(mutex_);
    return warp_reads_;
  }
  std::vector<std::uint32_t> plate_writes() const {
    const std::scoped_lock lock(mutex_);
    return plate_writes_;
  }
  // L'instant de chaque warp_blend, dans l'ordre.
  std::vector<float> warp_ts() const {
    const std::scoped_lock lock(mutex_);
    return warp_ts_;
  }
  std::expected<void, Refusal> write_ring(const gpu::Tensor& rgb, const RingSlotDesc& slot,
                                          const gpu::RingWrite& sync) override;
  std::expected<void, Refusal> rife_input(const gpu::Tensor& a, const gpu::Tensor& b, float t,
                                          const gpu::Tensor& input) override {
    note_t(rife_ts_, t);
    note_pair(a, b);
    return note("rife_input", input.handle);
  }
  // Les deux sources de chaque rife_input, dans l'ordre (0 : un tenseur qui n'a pas été ingéré).
  std::vector<std::pair<std::uint32_t, std::uint32_t>> rife_pairs() const {
    const std::scoped_lock lock(mutex_);
    return rife_pairs_;
  }
  std::expected<void, Refusal> rife_time(const gpu::Tensor& /*input*/, float t) override {
    note_t(rife_ts_, t);
    return note("rife_time");
  }
  // L'instant de chaque entrée de RIFE (rife_input, rife_time), dans l'ordre.
  std::vector<float> rife_ts() const {
    const std::scoped_lock lock(mutex_);
    return rife_ts_;
  }
  std::expected<void, Refusal> rife_pair(const gpu::Tensor& /*a*/, const gpu::Tensor& /*b*/, float /*t*/,
                                         const gpu::Tensor& input) override {
    if (!rife_pair_) return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "rife_pair : absent"});
    return note("rife_pair", input.handle);
  }
  // La hauteur des deux images de chaque mesure de paire, dans l'ordre (A09-18).
  std::vector<int> scored_heights() const {
    const std::scoped_lock lock(mutex_);
    return scored_heights_;
  }
  std::expected<gpu::PairScores, Refusal> scores_now(const gpu::Tensor& a, const gpu::Tensor& b) override;
  std::expected<std::uint64_t, Refusal> scores_start(const gpu::Tensor& a, const gpu::Tensor& b) override;
  std::expected<gpu::PairScores, Refusal> scores_take(std::uint64_t ticket) override;
  std::expected<float, Refusal> flow_max_now(const gpu::Motion& /*motion*/) override {
    const std::scoped_lock lock(mutex_);
    push("flow_max_now");
    return motion_max_;
  }
  std::expected<std::uint64_t, Refusal> flow_max_start(const gpu::Motion& /*motion*/) override {
    const std::scoped_lock lock(mutex_);
    if (!ahead_) return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "flow_max_start : absent"});
    push("flow_max_start");
    flow_tickets_[next_ticket_] = motion_max_;
    return next_ticket_++;
  }
  std::expected<float, Refusal> flow_max_take(std::uint64_t ticket) override {
    const std::scoped_lock lock(mutex_);
    const auto found = flow_tickets_.find(ticket);
    if (found == flow_tickets_.end())
      return std::unexpected(Refusal{RefusalCode::SequenceOrder, "flow_max_take : ticket inconnu"});
    const float value = found->second;
    flow_tickets_.erase(found);
    push("flow_max_take");
    return value;
  }
  // La carte de la scène : chaque paire lancée au journal (« scene_flow_start a b »). Jamais relue, sauf avec
  // offer_still_scene : relue aussitôt, une scène où rien n'est mesuré (ni mouvement, ni changement).
  void offer_still_scene(bool on) { still_scene_ = on; }
  // Preuve de l'image réelle donnée par le test pour une paire précise, jamais une autre paire.
  void offer_scene(SourceId left, SourceId right, kernels::SceneFlowTiles tiles,
                   kernels::SceneCameraRefined refined);
  void on_scene_start(std::function<void(SourceId, SourceId)> hook) { scene_start_hook_ = std::move(hook); }
  std::expected<std::uint64_t, Refusal> scene_flow_start(const gpu::Tensor& a, const gpu::Tensor& b,
                                                         bool restart) override {
    gpu::PairScores ids;
    std::uint64_t ticket = 0;
    {
      const std::scoped_lock lock(mutex_);
      ids = scores_of(a, b);
      push(std::format("scene_flow_start {} {}", ids.left.value, ids.right.value));
      if (restart) push(std::format("scene_flow_restart {} {}", ids.left.value, ids.right.value));
      flow_size_ = {static_cast<int>(a.shape.dims[3]), static_cast<int>(a.shape.dims[2])};
      ticket = next_ticket_++;
      if (!scene_fixtures_.empty())
        scene_ticket_pairs_.emplace(ticket, PairKey{ids.left.value, ids.right.value});
    }
    if (scene_start_hook_) scene_start_hook_(ids.left, ids.right);
    return ticket;
  }
  std::expected<std::optional<kernels::SceneFlowTiles>, Refusal> scene_flow_take(
      std::uint64_t ticket) override {
    const std::scoped_lock lock(mutex_);
    if (!scene_fixtures_.empty()) {
      const auto pair = scene_ticket_pairs_.find(ticket);
      if (pair == scene_ticket_pairs_.end()) return std::optional<kernels::SceneFlowTiles>{};
      const auto fixture = scene_fixtures_.find(pair->second);
      if (fixture == scene_fixtures_.end()) return std::optional<kernels::SceneFlowTiles>{};
      return std::optional{fixture->second.tiles};
    }
    if (!still_scene_) return std::optional<kernels::SceneFlowTiles>{};
    const int cols = kernels::span_tiles_along(flow_size_.first, kernels::kSceneTileFlowPixels);
    const int rows = kernels::span_tiles_along(flow_size_.second, kernels::kSceneTileFlowPixels);
    return kernels::SceneFlowTiles{.flow_width = flow_size_.first,
                                   .flow_height = flow_size_.second,
                                   .cols = cols,
                                   .rows = rows,
                                   .tiles = std::vector<kernels::SceneTileSums>(
                                       static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows))};
  }
  std::expected<std::uint64_t, Refusal> scene_camera_start(
      std::uint64_t ticket, const kernels::SceneCameraRequest& request) override;
  std::expected<std::optional<kernels::SceneCameraRefined>, Refusal> scene_camera_take(
      std::uint64_t ticket) override;
  std::size_t pending_flow_tickets() const {
    const std::scoped_lock lock(mutex_);
    return flow_tickets_.size();
  }
  std::expected<void, Refusal> warp_blend_poses(const gpu::Tensor& a, const gpu::Tensor& b,
                                                const gpu::Motion& /*motion*/,
                                                const gpu::Motion* /*previous*/, float /*t*/,
                                                const gpu::Tensor& /*out*/) override {
    note_warp(a, b);
    return note("warp_blend_poses");
  }
  std::expected<void, Refusal> warp_blend_ring(const gpu::Tensor& a, const gpu::Tensor& b,
                                               const gpu::Motion& /*motion*/, float /*t*/,
                                               const gpu::RingTarget& ring) override {
    note_warp(a, b);
    return note_ring("warp_blend_ring", ring);
  }
  std::expected<void, Refusal> warp_blend_poses_ring(const gpu::Tensor& a, const gpu::Tensor& b,
                                                     const gpu::Motion& /*motion*/,
                                                     const gpu::Motion* /*previous*/, float /*t*/,
                                                     const gpu::RingTarget& ring) override {
    note_warp(a, b);
    return note_ring("warp_blend_poses_ring", ring);
  }
  std::expected<void, Refusal> write_yuv(const gpu::Tensor& rgb, const gpu::YuvTarget& target) override;

 private:
  using PairKey = std::pair<std::uint32_t, std::uint32_t>;
  std::expected<void, Refusal> note(std::string entry, std::uintptr_t target = 0);
  // Comme write_ring : entry au journal et l'écriture du slot dans written() ; refusé sans
  // offer_ring_targets.
  std::expected<void, Refusal> note_ring(std::string entry, const gpu::RingTarget& ring);
  void push(std::string entry);  // sous le verrou
  gpu::PairScores scores_of(const gpu::Tensor& a, const gpu::Tensor& b);

  void note_t(std::vector<float>& into, float t) {
    const std::scoped_lock lock(mutex_);
    into.push_back(t);
  }
  void note_pair(const gpu::Tensor& a, const gpu::Tensor& b) { note_pair(a, b, rife_pairs_); }
  void note_pair(const gpu::Tensor& a, const gpu::Tensor& b,
                 std::vector<std::pair<std::uint32_t, std::uint32_t>>& into) {
    const std::scoped_lock lock(mutex_);
    const gpu::PairScores ids = scores_of(a, b);
    into.emplace_back(ids.left.value, ids.right.value);
  }
  void note_warp(const gpu::Tensor& a, const gpu::Tensor& b) {
    const std::scoped_lock lock(mutex_);
    const auto id = [this](const gpu::Tensor& t) {
      const auto found = ingested_.find(t.handle);
      return found == ingested_.end() ? 0U : found->second.value;
    };
    warp_pairs_.emplace_back(id(a), id(b));
    warp_reads_.push_back({id(a), id(b), plated_.contains(a.handle), plated_.contains(b.handle)});
  }
  std::vector<float> warp_ts_;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> warp_pairs_;
  std::vector<WarpRead> warp_reads_;
  std::vector<std::uint32_t> plate_writes_;
  std::vector<float> rife_ts_;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> rife_pairs_;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> gmfss_pairs_;
  mutable std::mutex mutex_;
  std::vector<std::string> log_;
  std::vector<std::string> laned_;
  std::vector<float> splat_ts_;
  std::map<std::string, std::vector<std::uintptr_t>, std::less<>> targets_;
  int lanes_ = 1;
  bool cuda_ = false;
  gpu::Lane lane_ = gpu::Lane::Upscale;
  std::vector<RingWritten> written_;
  std::vector<YuvWritten> yuv_written_;
  std::map<std::uintptr_t, SourceId> ingested_;  // tenseur → dernière image ingérée dedans
  std::set<std::uintptr_t> plated_;              // provenance : ce contenu a été modifié par la plaque
  std::map<PairKey, gpu::PairScores> scores_;
  std::vector<std::uint32_t> blocks_;
  std::uint32_t blocks_x_ = 0;
  std::map<std::uint64_t, gpu::PairScores> tickets_;
  std::vector<int> scored_heights_;
  std::map<std::uint64_t, float> flow_tickets_;
  float motion_max_ = 0.0F;
  std::uintptr_t next_handle_ = 1;
  std::uint64_t next_ticket_ = 1;
  std::uint64_t fence_ = 0;
  bool ahead_ = true;
  bool rife_pair_ = false;
  bool ring_targets_ = false;
  bool layered_ = false;
  bool yuv_targets_ = false;
  bool grade_ = false;
  std::atomic<bool> still_scene_{false};
  struct SceneFixture {
    kernels::SceneFlowTiles tiles;
    kernels::SceneCameraRefined refined;
  };
  std::map<PairKey, SceneFixture> scene_fixtures_;
  std::map<std::uint64_t, PairKey> scene_ticket_pairs_;
  std::map<std::uint64_t, kernels::SceneCameraRefined> scene_refines_;
  std::function<void(SourceId, SourceId)> scene_start_hook_;
  std::pair<int, int> flow_size_{0, 0};  // l'image de la dernière carte lancée
  std::optional<SourceId> refused_;
  std::string refused_engine_;
};

// La boîte de main : les RingFrame dans l'ordre, et l'attente qu'il en arrive n.
class FrameRecord final : public RingSink {
 public:
  bool try_push(const RingFrame& frame) override;
  // Vrai dès que n images sont arrivées ; faux après le délai.
  bool wait_for(std::size_t n, std::chrono::milliseconds timeout) const;
  std::vector<RingFrame> frames() const;

 private:
  mutable std::mutex mutex_;
  mutable std::condition_variable arrived_;
  std::vector<RingFrame> frames_;
};

// Une image hôte vide de la taille donnée : le backend factice n'en lit pas les pixels.
DecodedFrame host_frame(std::uint32_t id, int width, int height, std::int64_t pts_us,
                        std::uint32_t epoch = 0);

// L'étage et ce qui l'entoure : le backend, la boîte de main, les refus rapportés, les crédits
// rendus au thread source.
struct StageRig {
  FakeBackend backend;
  FrameRecord sink;
  std::vector<Refusal> refusals;  // sous le verrou de refusals_mutex
  std::mutex refusals_mutex;
  std::atomic<std::uint32_t> credits{0};
  std::unique_ptr<VideoStage> stage;

  VideoStageInit init(const MasterClock* clock = nullptr);
  static std::vector<RingSlotDesc> slots(std::uint32_t count, int width, int height);
  // Pousse l'image, en réessayant tant que l'étage est plein ; faux après le délai.
  bool push(DecodedFrame frame, std::chrono::milliseconds timeout = std::chrono::seconds(2));
  // Attend n images dans la boîte, en rendant chaque slot reçu dès son arrivée si release.
  bool collect(std::size_t n, bool release = true,
               std::chrono::milliseconds timeout = std::chrono::seconds(20));
  // Rend les slots des images reçues et pas encore rendues ; combien.
  std::size_t release_all();
  std::vector<Refusal> reported();

 private:
  std::size_t released_ = 0;  // images de la boîte dont le slot est rendu
};

}  // namespace kirari::app::play::test
