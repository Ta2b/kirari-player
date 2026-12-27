// GMFSS Fortuna Union in the gpu stage (upscale_stage.h, kernels/spec/gmfss.h). The "pair" graph once per
// pair, on a and b at the working size; at each wanted frame, the "fusion" graph, which receives the instant.
// Between them, eight splats (the image and the level 1 features, levels 2 and 3, two sides): the engine of
// the fusion does them itself (Engine::next_instant), or reads those of the backend.
//
// GMFSS alone (GmfssUse::Only): the fusion at each instant, like RIFE image, without RIFE.
//
// Held drawings, as under RIFE motion: Smooth gives the pair its right frame and its instants
// (upscale_smooth.h); keep the poses scales the motions before the splats (kernels/spec/gmfss_poses.h), from
// how much each point moved in the previous pair, whose motion is still in the other tensor set.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "chain/run/upscale_ahead.h"
#include "chain/run/upscale_grid.h"
#include "chain/run/upscale_shared.h"
#include "chain/run/upscale_smooth.h"
#include "core/cadence.h"
#include "core/frame.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "kernels/spec/gmfss.h"

namespace kirari::app::play {

// The tensors of the two graphs and of the splats between them.
struct GmfssGraphs {
  struct FeatureViews {
    using Planes = std::array<gpu::Tensor, kernels::kGmfssLevels>;
    using Ranks = std::array<std::array<std::size_t, kernels::kGmfssLevels>, 2>;  // per side
    std::array<Planes, 4> banks;
    Ranks outputs{};  // among those of the pair
    Ranks inputs{};   // among those of a fusion that does the splats
    std::array<std::array<std::size_t, 2>, 2> bound{{{0, 1}, {2, 3}}};
    bool present = false;
    bool moved = false;
  };

  // A splat of the batch: the side (0 from a, 1 from b), its source, its motion and its slice of warped.
  struct Splat {
    int side = 0;
    int level = 1;
    gpu::Tensor source;
    gpu::Tensor motion;
    gpu::Tensor warped;
  };
  // Keep the poses: the ratios of the pair, and its motions scaled for one instant, which take the place of
  // those of the set in what the fusion or the splats read.
  struct Poses {
    std::unique_ptr<gpu::TensorBuffer> ratios;
    std::array<std::unique_ptr<gpu::TensorBuffer>, gpu::KernelOps::kMaxPosedMotions> motions;
    std::array<std::vector<gpu::KernelOps::PosedMotion>, 2> jobs;  // per set
    std::array<gpu::Tensor, 2> right;                              // motion1_1 of each set
    std::vector<gpu::Tensor> inputs;                               // of the fusion, one instant
    std::vector<std::pair<std::size_t, std::size_t>> ranks;        // among those inputs, of motions
  };
  std::unique_ptr<gpu::TensorBuffer> frames;  // 1 × 6 × ph × pw
  // The pair's outputs are doubled ("half0" and "half0#1"): the next pair, on its lane (gpu::Lane::Pair),
  // writes the other set while the fusions read this one; warped and time are shared.
  std::vector<std::pair<std::string, std::unique_ptr<gpu::TensorBuffer>>> named;
  std::array<std::vector<gpu::Tensor>, 2> pair_outputs;  // engine order, per set
  std::array<std::vector<gpu::Tensor>, 2> fusion_inputs;
  FeatureViews features;  // four existing banks, linked by side to avoid copying A
  // For a fusion that reads the splats of the backend.
  bool pushed_before = false;
  std::array<std::vector<Splat>, 2> splats;
  std::vector<gpu::KernelOps::SplatJob> jobs;
  Poses poses;
  gpu::Tensor time;                        // the fusion's "time" input
  std::unique_ptr<gpu::TensorBuffer> out;  // output of the fusion, 1 × 3 × ph × pw
};

class GmfssStage {
 public:
  GmfssStage(StageShared& shared, const LookAhead& next, const SmoothHold& smooth, const OutputGrid& grid)
      : shared_(shared), next_(next), smooth_(smooth), grid_(grid) {}
  std::expected<void, Refusal> allocate();

  // --- The arriving frame ---

  // Another working frame at the head: its pair must be done, unless it was ahead; taken: the frame is the
  // one LookAhead had ingested.
  void arrive(const DecodedFrame& frame, bool taken);
  // The pair is judged. runs: it is interpolated; before_held: the previous one held its drawing.
  void new_pair(bool runs, bool before_held);
  // All the intermediate instants of the pair are skipped for being late.
  void all_late() {
    if (ahead_adopted_) ++ahead_adopted_all_late_;
  }
  // At the arrival of the pair, if allowed: the fusion of each instant into its buffer, cropped at the slot.
  std::expected<void, Refusal> early(bool allowed);
  // The next pair ahead: as soon as the frame after is ingested ahead, its "pair" graph goes into the other
  // set, behind the work of the current pair. At its arrival, the pair does not wait for its 12 to 35 ms: the
  // peak falls during the previous pair.
  std::expected<void, Refusal> run_ahead(bool allowed);

  // The frame at instant t, cropped into into.
  std::expected<void, Refusal> interpolate(float t, const gpu::Tensor& into);
  void log() const;

 private:
  // What the poses know of the previous pair. Unknown (a cut, a jump, a pair never computed): the instant of
  // the pair everywhere, like the plain warp.
  enum class Before : std::uint8_t { Unknown, Still, Moving };

  std::expected<void, Refusal> run_pair();      // of the current pair, in the other set
  std::expected<void, Refusal> settle_pair();   // the "pair" graph and its ratios, unless already there
  std::expected<void, Refusal> write_ratios();  // of the current pair, once, if it keeps its poses
  std::expected<void, Refusal> splat(float t);  // the splats of instant t, by the backend
  // The "pair" graph of (a, b), on its lane, in set.
  std::expected<void, Refusal> enqueue_pair(const WorkFrame& a, const WorkFrame& b, std::uint32_t set);
  bool next_expired() const;  // the deadline of the next pair has passed
  std::expected<void, Refusal> fuse(float t, const gpu::Tensor& padded);  // the fusion, without cropping

  StageShared& shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  const SourceFrames& frames_ = shared_.frames;
  const LookAhead& next_;
  const SmoothHold& smooth_;
  const OutputGrid& grid_;
  GmfssGraphs graphs_;
  std::uint32_t set_ = 0;  // the tensor set of the current pair
  bool pair_ready_ = false;
  std::uint64_t last_right_ = 0;          // number of B at the last pass of the pair, zero while it is ahead
  std::uint64_t pair_hold_ = 0;           // the hold that the current set goes through (SmoothHold::blended)
  std::array<std::uint64_t, 2> right_{};  // number of B in each set
  Before before_ = Before::Unknown;
  bool runs_ = false;    // the current pair is interpolated
  bool ratios_ = false;  // write_ratios has passed on the current pair
  bool posed_ = false;   // and the pair keeps its poses
  std::uint64_t posed_pairs_ = 0;
  std::uint64_t pairs_ = 0;  // passes of the "pair" graph
  std::uint64_t fusions_ = 0;

  bool ahead_queued_ = false;
  SourceId ahead_frame_;  // the frame after
  std::uint32_t ahead_epoch_ = 0;
  std::uint64_t ahead_left_ = 0;   // number of the left frame
  std::uint64_t ahead_pairs_ = 0;  // pairs launched ahead
  std::uint64_t ahead_used_ = 0;   // and taken over at the arrival of their frame
  // A pair taken over without a fusion (calm, held, or without credit) cost its pair for nothing; the next
  // one then waits for an on-demand fusion before going ahead again.
  bool ahead_adopted_ = false;
  std::uint64_t fusions_seen_ = 0;
  bool ahead_cool_ = false;
  std::uint64_t ahead_wasted_ = 0;
  std::uint64_t ahead_adopted_all_late_ = 0;  // lead taken over, then all intermediate frames late
  std::uint64_t ahead_declined_expired_ = 0;  // lead avoided, right source already behind the clock

  // The fusions queued at the arrival of the pair: 1 × 3 × ph × pw per output; early_t_[k] < 0: none for
  // output k.
  std::array<std::unique_ptr<gpu::TensorBuffer>, core::kMaxInstantsPerPair> early_;
  std::array<float, core::kMaxInstantsPerPair> early_t_{};
  bool early_refused_ = false;  // an allocation refused: the fusions come back to the slot
  std::uint64_t early_fusions_ = 0;
};

}  // namespace kirari::app::play
