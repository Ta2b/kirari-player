// GMFSS Fortuna Union in the gpu stage (upscale_stage.h, upscale_gmfss.cpp): the tensors of its two graphs
// and of its splats, the pair launched ahead and the fusions queued at the arrival of the pair.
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

// The stage's choice (UpscaleSetup::gmfss): nothing or GMFSS alone, one fusion at each instant.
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

  // A splat of the batch: the side (0 from a, 1 from b), its source, its motion and its slice of warped.
  struct Splat {
    int side = 0;
    gpu::Tensor source;
    gpu::Tensor motion;
    gpu::Tensor warped;
  };
  std::unique_ptr<gpu::TensorBuffer> frames;  // 1 × 6 × ph × pw
  // The graphs' tensors. The pair's outputs are doubled ("half0" and "half0#1"): the next pair, on its lane
  // (gpu::Lane::Pair), writes the other set while the fusions read this one; warped and time are shared. set:
  // the set of the current pair.
  std::vector<std::pair<std::string, std::unique_ptr<gpu::TensorBuffer>>> named;
  std::array<std::vector<gpu::Tensor>, 2> pair_outputs;  // engine order, per set
  std::array<std::vector<gpu::Tensor>, 2> fusion_inputs;
  std::array<std::vector<Splat>, 2> splats;
  FeatureViews features;  // four existing banks, linked by side to avoid copying A
  std::uint32_t set = 0;
  std::vector<gpu::KernelOps::SplatJob> jobs;
  gpu::Tensor time;                        // the fusion's "time" input
  std::unique_ptr<gpu::TensorBuffer> out;  // output of the fusion, 1 × 3 × ph × pw
  bool pair_ready = false;
  std::uint64_t pairs = 0;            // passes of the "pair" graph
  std::uint64_t last_pair_right = 0;  // number of B at the last pass, zero while it is ahead
  std::uint64_t fusions = 0;          // passes of the fusion
  // The next pair ahead (upscale_gmfss.cpp, run_gmfss_ahead): as soon as the frame after is ingested ahead,
  // its "pair" graph goes into the other set, behind the work of the current pair. At its arrival, the pair
  // does not wait for its 12 to 35 ms: the peak falls during the previous pair.
  bool ahead_queued = false;
  std::uint32_t ahead_frame = 0;  // SourceId::value of the frame after
  std::uint32_t ahead_epoch = 0;
  std::uint64_t ahead_left = 0;   // number of the left frame (source_serial_)
  std::uint64_t ahead_pairs = 0;  // pairs launched ahead
  std::uint64_t ahead_used = 0;   // and taken over at the arrival of their frame
  // A pair taken over without a fusion (calm, held, or without credit) cost its pair for nothing; the next
  // one then waits for an on-demand fusion before going ahead again.
  bool ahead_adopted = false;
  std::uint64_t fusions_seen = 0;
  bool ahead_cool = false;
  std::uint64_t ahead_wasted = 0;
  std::uint64_t ahead_adopted_all_late = 0;  // lead taken over, then all intermediate frames late
  std::uint64_t ahead_declined_expired = 0;  // lead avoided, right source already behind the clock
  // Passes at arrival (GMFSS alone, upscale_early.cpp): the fusion of each instant of the pair, queued from
  // outputs() into its buffer (1 × 3 × ph × pw) instead of one at the slot, cropped at the slot. early_t[k] <
  // 0: nothing queued for output k.
  std::array<std::unique_ptr<gpu::TensorBuffer>, core::kMaxInstantsPerPair> early;
  std::array<float, core::kMaxInstantsPerPair> early_t{};
  std::uint64_t early_fusions = 0;
};

}  // namespace kirari::app::play
