// Rig for the gpu stage (upscale_stage.h) without a GPU: a fake backend whose kernels and engines record
// their calls instead of computing, each pair's measurements dictated by the test, empty host frames, and a
// main box that keeps the RingFrames received. What is tested: the number of outputs per frame, their pts and
// their sources, cuts and held drawings, the factor changed live, the seek, the protocol of slots and
// semaphores.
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
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/player/pipeline.h"
#include "chain/run/upscale_stage.h"
#include "chain/run/video_stage.h"
#include "core/frame.h"
#include "core/ring.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"
#include "kernels/spec/span_tiles.h"

namespace kirari::app::play::test {

// An engine named by its inputs and outputs; the stage only queues it.
class FakeEngine final : public gpu::Engine {
 public:
  FakeEngine(std::string name, std::vector<std::string> inputs, std::vector<std::string> outputs)
      : name_(std::move(name)), inputs_(std::move(inputs)), outputs_(std::move(outputs)) {}
  const std::string& name() const { return name_; }
  // What the stage announces about the kept encoding (fused RIFE): same pair, next pair.
  void next_times_only() override { ++times_only_; }
  void next_pair_follows() override { ++follows_; }
  int times_only() const { return times_only_; }
  int follows() const { return follows_; }
  void offer_gmfss_reuse() { gmfss_reuse_ = true; }
  bool next_gmfss_pair(bool follows) override { return gmfss_reuse_ && follows; }
  // A fusion of GMFSS that does the splats itself: it takes the instants, read by the test once the stage is
  // stopped.
  void offer_instants() { takes_instants_ = true; }
  bool next_instant(float t) override {
    if (takes_instants_) instants_.push_back(t);
    return takes_instants_;
  }
  const std::vector<float>& instants() const { return instants_; }
  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  // Moving tiles: the grid offered (none by default); each accepted request keeps the tensor of its previous
  // output (0: null), read by the test once the stage is stopped.
  void offer_tiles(const kernels::SpanTileGrid& grid) { grid_ = grid; }
  kernels::SpanTileGrid span_tile_grid() const override { return grid_; }
  bool next_span_tiles(std::span<const std::uint8_t> core, int /*shift_x*/, int /*shift_y*/,
                       const gpu::Tensor* previous) override {
    if (!grid_.usable() || core.empty()) return false;  // empty: a cancelled request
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
  bool gmfss_reuse_ = false;
  bool takes_instants_ = false;
  std::vector<float> instants_;
  int times_only_ = 0;
  int follows_ = 0;
};

// A ring write, as the backend received it.
struct RingWritten {
  std::uint32_t slot = 0;
  std::uint64_t wait_value = 0;
  std::uint64_t signal_value = 0;
};

// An export YUV write (write_yuv), as the backend received it.
struct YuvWritten {
  std::uintptr_t luma = 0;  // the target's frame
  std::uint64_t done_value = 0;
};

// The backend and its kernels: each call goes into the log ("ingest 3", "engine span", "rife_input"…), a
// pair's measurements come from the test through the identity of the frames ingested into the measured
// tensors, everything else succeeds without computing anything.
class FakeBackend final : public gpu::Backend, public gpu::KernelOps {
 public:
  // Measurements of the pair (left, right); without an entry, a moving pair (neither cut nor held drawing).
  void score(SourceId left, SourceId right, double scene_score, std::uint32_t worst_block);
  // The difference of each block (PairScores::blocks), given to each measured pair; empty by default.
  void offer_blocks(std::vector<std::uint32_t> blocks, std::uint32_t cols) {
    const std::scoped_lock lock(mutex_);
    blocks_ = std::move(blocks);
    blocks_x_ = cols;
  }
  // scores_start and scores_take offered; false: refused as by a backend that lacks them.
  void offer_ahead(bool on) { ahead_ = on; }
  // scores_take refuses each read-back (VendorCallFailed), like a measurement lost by the backend.
  void refuse_scores_take(bool on) { refuse_take_ = on; }
  // The same for flow_max_take.
  void refuse_flow_take(bool on) { refuse_flow_take_ = on; }
  // The number of compute lanes the capabilities give; 1 by default.
  void offer_lanes(int lanes) { lanes_ = lanes; }
  // This frame is refused at ingestion (VendorCallFailed).
  void refuse_ingest(SourceId id) { refused_ = id; }
  // This engine ("span", "rife"…) refuses each launch (VendorCallFailed).
  void refuse_engine(std::string name) {
    const std::scoped_lock lock(mutex_);
    refused_engine_ = std::move(name);
  }
  // The kernels whose log name starts with this ("warp_blend" takes its poses variant too, "rife_input"…)
  // refuse each call (VendorCallFailed).
  void refuse_op(std::string name) {
    const std::scoped_lock lock(mutex_);
    refused_op_ = std::move(name);
  }
  // rife_pair offered; false by default: refused as by a backend that lacks it. The same for rife_frames.
  void offer_rife_pair(bool on) { rife_pair_ = on; }
  void offer_rife_frames(bool on) { rife_frames_ = on; }
  // BackendCaps::ring_targets: warp_blend_ring and the others write the slot (written()) instead of a tensor;
  // false by default.
  void offer_ring_targets(bool on) { ring_targets_ = on; }
  // BackendCaps::yuv_targets: write_yuv writes the target (yuv_written()) and signals it at once; false by
  // default.
  void offer_yuv_targets(bool on) { yuv_targets_ = on; }
  // Debanding at ingestion; false by default.
  void offer_deband_on_ingest(bool on) { grade_ = on; }
  bool debands_on_ingest() const override { return grade_; }
  // The maximum motion flow_max_now and flow_max_take return, in pixels; 0 by default.
  void motion_max(float pixels) {
    const std::scoped_lock lock(mutex_);
    motion_max_ = pixels;
  }

  std::vector<std::string> log() const;
  std::size_t count(std::string_view entry) const;  // log entries equal to entry
  // The same log, each entry preceded by the lane it was queued on ("measure ingest 3", "upscale engine
  // span", "interpolate rife_input").
  std::vector<std::string> laned() const;
  // The tensor written by each call of rife_crop, rife_input or rife_frames, in order.
  std::vector<std::uintptr_t> targets(std::string_view entry) const;
  std::vector<RingWritten> written() const;
  std::vector<YuvWritten> yuv_written() const;

  // gpu::Backend
  gpu::BackendCaps capabilities() const override {
    return {.name = "fake",
            .device_name = "none",
            .lanes = lanes_,
            .ring_targets = ring_targets_,
            .yuv_targets = yuv_targets_};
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
  gpu::Lane lane() const {  // the lane of the following calls
    const std::scoped_lock lock(mutex_);
    return lane_;
  }
  std::expected<void, Refusal> enqueue(gpu::Engine& engine, std::span<const gpu::Tensor> inputs,
                                       std::span<gpu::Tensor> outputs) override;
  // Notes "enqueue_ring" then the common path (enqueue and write_ring, each in the log).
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
  // The output carries the input's frame, like SPAN (the resume anchor, upscale_reuse.h).
  std::expected<void, Refusal> resample(const gpu::Tensor& in, kernels::Filter filter,
                                        const gpu::Tensor& out) override;
  std::expected<void, Refusal> gmfss_frames(const gpu::Tensor& a, const gpu::Tensor& b,
                                            const gpu::Tensor& /*frames*/) override {
    note_pair(a, b, gmfss_pairs_);
    return note("gmfss_frames");
  }
  // The two sources of each input of GMFSS's "pair" graph, in order.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> gmfss_pairs() const {
    const std::scoped_lock lock(mutex_);
    return gmfss_pairs_;
  }
  // The instant of each splat batch (soft_splat_fill), in order.
  std::expected<void, Refusal> soft_splat_fill(std::span<const gpu::KernelOps::SplatJob> jobs,
                                               const gpu::Tensor& /*time*/, float t) override {
    if (jobs.size() != 8)
      return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "eight splats expected"});
    note_t(splat_ts_, t);
    for (std::size_t i = 0; i < jobs.size(); ++i) {
      if (auto ok = note(std::format("splat GMFSS source {}", i), jobs[i].source.handle); !ok) return ok;
    }
    return note("soft_splat_fill");
  }
  std::vector<float> splat_ts() const {
    const std::scoped_lock lock(mutex_);
    return splat_ts_;
  }
  // The motion before (none after a held pair), the one of the pair and the ratios, under those names; then
  // the instant of each set of scaled motions, in order.
  std::expected<void, Refusal> gmfss_pose_ratios(const gpu::Tensor& before, const gpu::Tensor& /*from_a*/,
                                                 const gpu::Tensor& from_b,
                                                 const gpu::Tensor& /*ratios*/) override {
    if (auto ok = note("GMFSS ratios before", before.handle); !ok) return ok;
    if (auto ok = note("GMFSS ratios from b", from_b.handle); !ok) return ok;
    return note(before.handle != 0 ? "gmfss_pose_ratios" : "gmfss_pose_ratios held");
  }
  std::expected<void, Refusal> gmfss_pose_motions(const gpu::Tensor& /*ratios*/,
                                                  std::span<const gpu::KernelOps::PosedMotion> motions,
                                                  float t) override {
    if (motions.size() != kMaxPosedMotions)
      return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "six motions expected"});
    note_t(posed_ts_, t);
    for (const auto& [side, motion, out] : motions) {
      if (auto ok = note(std::format("GMFSS posed side {}", side), out.handle); !ok) return ok;
    }
    return note("gmfss_pose_motions");
  }
  std::vector<float> posed_ts() const {
    const std::scoped_lock lock(mutex_);
    return posed_ts_;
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
  // The frames (left, right) each warp reads, in order: those ingested into a and b, or passed through SPAN
  // up to them; 0 for a tensor without a frame.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> warp_pairs() const {
    const std::scoped_lock lock(mutex_);
    return warp_pairs_;
  }
  // The instant of each warp_blend, in order.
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
  std::expected<void, Refusal> rife_frames(const gpu::Tensor& a, const gpu::Tensor& b, float t,
                                           const gpu::Tensor& input) override {
    if (!rife_frames_)
      return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "rife_frames : absent"});
    note_t(rife_ts_, t);
    note_pair(a, b);
    return note("rife_frames", input.handle);
  }
  // The two sources of each rife_input or rife_frames, in order (0: a tensor that was not ingested).
  std::vector<std::pair<std::uint32_t, std::uint32_t>> rife_pairs() const {
    const std::scoped_lock lock(mutex_);
    return rife_pairs_;
  }
  std::expected<void, Refusal> rife_time(const gpu::Tensor& /*input*/, float t) override {
    note_t(rife_ts_, t);
    return note("rife_time");
  }
  // The instant of each RIFE input (rife_input, rife_frames, rife_time), in order.
  std::vector<float> rife_ts() const {
    const std::scoped_lock lock(mutex_);
    return rife_ts_;
  }
  std::expected<void, Refusal> rife_pair(const gpu::Tensor& /*a*/, const gpu::Tensor& /*b*/, float /*t*/,
                                         const gpu::Tensor& input) override {
    if (!rife_pair_) return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "rife_pair : absent"});
    return note("rife_pair", input.handle);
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
    if (refuse_flow_take_)
      return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "flow_max_take: refused"});
    const auto found = flow_tickets_.find(ticket);
    if (found == flow_tickets_.end())
      return std::unexpected(Refusal{RefusalCode::SequenceOrder, "flow_max_take: unknown ticket"});
    const float value = found->second;
    flow_tickets_.erase(found);
    push("flow_max_take");
    return value;
  }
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
  // Like write_ring: entry in the log and the slot write in written(); refused without offer_ring_targets.
  std::expected<void, Refusal> note_ring(std::string entry, const gpu::RingTarget& ring);
  void push(std::string entry);  // under the lock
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
  }
  std::vector<float> warp_ts_;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> warp_pairs_;
  std::vector<float> rife_ts_;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> rife_pairs_;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> gmfss_pairs_;
  mutable std::mutex mutex_;
  std::vector<std::string> log_;
  std::vector<std::string> laned_;
  std::vector<float> splat_ts_;
  std::vector<float> posed_ts_;
  std::map<std::string, std::vector<std::uintptr_t>, std::less<>> targets_;
  int lanes_ = 1;
  gpu::Lane lane_ = gpu::Lane::Upscale;
  std::vector<RingWritten> written_;
  std::vector<YuvWritten> yuv_written_;
  std::map<std::uintptr_t, SourceId> ingested_;  // tensor → last frame ingested into it
  std::map<PairKey, gpu::PairScores> scores_;
  std::vector<std::uint32_t> blocks_;
  std::uint32_t blocks_x_ = 0;
  std::map<std::uint64_t, gpu::PairScores> tickets_;
  std::map<std::uint64_t, float> flow_tickets_;
  float motion_max_ = 0.0F;
  std::uintptr_t next_handle_ = 1;
  std::uint64_t next_ticket_ = 1;
  std::uint64_t fence_ = 0;
  bool ahead_ = true;
  bool refuse_take_ = false;
  bool refuse_flow_take_ = false;
  bool rife_pair_ = false;
  bool rife_frames_ = false;
  bool ring_targets_ = false;
  bool yuv_targets_ = false;
  bool grade_ = false;
  std::optional<SourceId> refused_;
  std::string refused_engine_;
  std::string refused_op_;
};

// main's box: the RingFrames in order, and the wait for n of them to arrive.
class FrameRecord final : public RingSink {
 public:
  bool try_push(const RingFrame& frame) override;
  // True as soon as n frames have arrived; false after the timeout.
  bool wait_for(std::size_t n, std::chrono::milliseconds timeout) const;
  std::vector<RingFrame> frames() const;

 private:
  mutable std::mutex mutex_;
  mutable std::condition_variable arrived_;
  std::vector<RingFrame> frames_;
};

// An empty host frame of the given size: the fake backend does not read its pixels.
DecodedFrame host_frame(std::uint32_t id, int width, int height, std::int64_t pts_us,
                        std::uint32_t epoch = 0);

// The stage and what surrounds it: the backend, main's box, the refusals reported, the credits returned to
// the source thread.
struct StageRig {
  FakeBackend backend;
  FrameRecord sink;
  std::vector<Refusal> refusals;  // under refusals_mutex's lock
  std::mutex refusals_mutex;
  std::atomic<std::uint32_t> credits{0};
  std::unique_ptr<VideoStage> stage;

  VideoStageInit init(const MasterClock* clock = nullptr);
  static std::vector<RingSlotDesc> slots(std::uint32_t count, int width, int height);
  // Pushes the frame, retrying while the stage is full; false after the timeout.
  bool push(DecodedFrame frame, std::chrono::milliseconds timeout = std::chrono::seconds(2));
  // Waits for n frames in the box, returning each slot received as soon as it arrives if release.
  bool collect(std::size_t n, bool release = true,
               std::chrono::milliseconds timeout = std::chrono::seconds(20));
  // Returns the slots of frames received and not yet returned; how many. release_first: among the first
  // `received`, to leave its slot to a frame that arrives meanwhile.
  std::size_t release_all();
  std::size_t release_first(std::size_t received);
  std::vector<Refusal> reported();

 private:
  std::size_t released_ = 0;  // box frames whose slot is returned
};

}  // namespace kirari::app::play::test
