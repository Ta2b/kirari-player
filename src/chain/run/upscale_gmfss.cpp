#include "chain/run/upscale_gmfss.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <span>
#include <string>
#include <string_view>

#include "chain/run/stage_blame.h"
#include "core/log.h"
#include "core/trace.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- Named tensors and splats ---

namespace {

// The planes [first, first + count) of an F16 1 × c × h × w tensor: the planes follow each other in memory,
// the slice is the same buffer offset by first planes.
gpu::Tensor channel_slice(const gpu::Tensor& whole, std::int64_t first, std::int64_t count) {
  gpu::Tensor slice = whole;
  const std::int64_t plane = whole.shape.dims[2] * whole.shape.dims[3];
  slice.shape.dims[1] = count;
  slice.offset += static_cast<std::uint64_t>(first * plane) * sizeof(std::uint16_t);
  return slice;
}

// GMFSS's padded planes: RIFE's size at a multiple of kGmfssAlign (GMFlow divides by 64, and the RIFE of a
// fusion with IFNet replaced works at half size at 1/64).
kernels::RifeGeometry gmfss_geometry(int width, int height) {
  return kernels::rife_geometry(width, height, kernels::kGmfssAlign);
}

// What the mode asks of the stage: both graphs, without other interpolation, at the working size.
std::expected<void, Refusal> gmfss_fits(const UpscaleSetup& s) {
  if (s.gmfss.pair == nullptr || s.gmfss.fusion == nullptr)
    return refuse(RefusalCode::FieldMissing, "GMFSS: the \"pair\" and \"fusion\" graphs are missing");
  const bool alone = s.rife == nullptr && s.rife_motion == nullptr && s.distil_drba == nullptr;
  if (s.gmfss.use == GmfssUse::Only &&
      (!alone || s.rife_width != s.work_width || s.rife_height != s.work_height))
    return refuse(RefusalCode::FieldOutOfRange, "GMFSS alone: without RIFE or DistilDRBA, at the work size");
  if (s.gmfss.pair->input_names().size() != 1 || s.gmfss.fusion->output_names().size() != 1)
    return refuse(RefusalCode::GraphInvalid,
                  "GMFSS: one input to the pair, one output from the fusion expected");
  return {};
}

// The named tensors of both graphs, at padded planes g: per side, half and feature at 1/2, then per level l
// (1/2, 1/4, 1/8) source (levels 2 and 3), motion and warped; finally time, 1 × 1 × 1 × 1.
std::expected<void, Refusal> allocate_named(gpu::Backend& backend, GmfssGraphs& gmfss,
                                            const kernels::RifeGeometry& g) {
  std::vector<std::pair<std::string, std::array<int, 2>>> wanted;  // name, planes and divisor
  for (int side = 0; side < 2; ++side) {
    wanted.push_back({std::format("half{}", side), {kernels::kGmfssImagePlanes, 2}});
    wanted.push_back({std::format("feature{}_1", side), {kernels::kGmfssFeaturePlanes, 2}});
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const int channels = kernels::gmfss_warped_channels(level);
      if (level > 1) wanted.push_back({std::format("source{}_{}", side, level), {channels, 1 << level}});
      wanted.push_back(
          {std::format("motion{}_{}", side, level), {kernels::kGmfssMotionChannels, 1 << level}});
      wanted.push_back({std::format("warped{}_{}", side, level), {channels, 1 << level}});
    }
  }
  for (const auto& [name, dims] : wanted) {
    const bool doubled = !name.starts_with("warped");  // an output of the pair: one tensor per set
    for (int set = 0; set < (doubled ? 2 : 1); ++set) {
      std::unique_ptr<gpu::TensorBuffer> tensor;
      const int scale = dims[1];
      if (auto ok = alloc_planes(backend, tensor, dims[0], g.padded_width / scale, g.padded_height / scale);
          !ok)
        return ok;
      gmfss.named.emplace_back(set == 0 ? name : name + "#1", std::move(tensor));
    }
  }
  std::unique_ptr<gpu::TensorBuffer> time;
  if (auto ok = alloc_planes(backend, time, 1, 1, 1); !ok) return ok;
  gmfss.named.emplace_back("time", std::move(time));
  return {};
}

const gpu::Tensor* named_tensor(const GmfssGraphs& gmfss, std::string_view name) {
  const auto found = std::ranges::find(gmfss.named, name, [](const auto& entry) { return entry.first; });
  return found == gmfss.named.end() ? nullptr : &found->second->tensor();
}

// The tensor name of set set: its "#1" copy in the second set, otherwise the shared one (warped, time).
const gpu::Tensor* set_tensor(const GmfssGraphs& gmfss, std::string_view name, std::uint32_t set) {
  if (set == 1) {
    if (const gpu::Tensor* own = named_tensor(gmfss, std::string(name) + "#1")) return own;
  }
  return named_tensor(gmfss, name);
}

// The tensors in the order the engine says; an unknown name comes from another export.
std::expected<void, Refusal> order_tensors(const GmfssGraphs& gmfss, std::uint32_t set,
                                           std::span<const std::string> names, std::vector<gpu::Tensor>& into,
                                           std::string_view graph) {
  for (const std::string& name : names) {
    const gpu::Tensor* found = set_tensor(gmfss, name, set);
    if (found == nullptr)
      return refuse(RefusalCode::GraphInvalid,
                    std::format("GMFSS: tensor \"{}\" unknown in graph {}", name, graph));
    into.push_back(*found);
  }
  return {};
}

// Each side pushes its sources by its motion; at level 1, the image then the features, each in its slice of
// warped{k}_1.
void list_splats(GmfssGraphs& gmfss, std::uint32_t set) {
  const auto at = [&](const std::string& name) { return *set_tensor(gmfss, name, set); };
  std::vector<GmfssGraphs::Splat>& splats = gmfss.splats[set];
  for (int side = 0; side < 2; ++side) {
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const gpu::Tensor motion = at(std::format("motion{}_{}", side, level));
      const gpu::Tensor warped = at(std::format("warped{}_{}", side, level));
      if (level > 1) {
        splats.push_back({.side = side,
                          .source = at(std::format("source{}_{}", side, level)),
                          .motion = motion,
                          .warped = warped});
        continue;
      }
      splats.push_back({.side = side,
                        .source = at(std::format("half{}", side)),
                        .motion = motion,
                        .warped = channel_slice(warped, 0, kernels::kGmfssImagePlanes)});
      splats.push_back(
          {.side = side,
           .source = at(std::format("feature{}_1", side)),
           .motion = motion,
           .warped = channel_slice(warped, kernels::kGmfssImagePlanes, kernels::kGmfssFeaturePlanes)});
    }
  }
}

void record_feature_views(GmfssGraphs& gmfss, std::span<const std::string> names) {
  auto& views = gmfss.features;
  for (std::size_t side = 0; side < 2; ++side) {
    for (std::size_t level = 0; level < kernels::kGmfssLevels; ++level) {
      const std::string name = std::format("{}{}_{}", level == 0 ? "feature" : "source", side, level + 1);
      const auto found = std::ranges::find(names, name);
      if (found == names.end()) return;
      const auto index = static_cast<std::size_t>(found - names.begin());
      views.outputs[side][level] = index;
      for (std::size_t set = 0; set < 2; ++set)
        views.banks[views.bound[set][side]][level] = gmfss.pair_outputs[set][index];
    }
  }
  views.present = true;
}

void bind_feature_views(GmfssGraphs& gmfss, std::uint32_t set, bool reuse) {
  auto& views = gmfss.features;
  if (!views.present || (!views.moved && !reuse)) return;
  views.moved = true;
  const auto previous = views.bound[set ^ 1U];
  std::array<std::size_t, 2> free{};
  std::size_t count = 0;
  // The previous pair may still be used on the interpolation lane. Its B only becomes a read of A. The new
  // outputs are written into the two banks that this pair does not read.
  for (std::size_t bank = 0; bank < views.banks.size(); ++bank) {
    if (bank != previous[0] && bank != previous[1]) free[count++] = bank;
  }
  views.bound[set] = {reuse ? previous[1] : free[0], free[1]};
  for (std::size_t side = 0; side < 2; ++side) {
    const auto& planes = views.banks[views.bound[set][side]];
    for (std::size_t level = 0; level < planes.size(); ++level) {
      gmfss.pair_outputs[set][views.outputs[side][level]] = planes[level];
      // list_splats puts the image before the three feature levels, for each side.
      gmfss.splats[set][side * (planes.size() + 1) + level + 1].source = planes[level];
    }
  }
}

}  // namespace

// --- Allocation and "pair" graph ---

std::expected<void, Refusal> GmfssStage::allocate() {
  early_t_.fill(-1.0F);
  if (setup_.gmfss.use == GmfssUse::Off) return {};
  if (auto ok = gmfss_fits(setup_); !ok) return ok;
  gpu::Backend& backend = *setup_.backend;
  const kernels::RifeGeometry g = gmfss_geometry(setup_.rife_width, setup_.rife_height);
  if (auto ok =
          alloc_planes(backend, graphs_.frames, kernels::kGmfssFramePlanes, g.padded_width, g.padded_height);
      !ok)
    return ok;
  if (auto ok = alloc_planes(backend, graphs_.out, 3, g.padded_width, g.padded_height); !ok) return ok;
  if (auto ok = allocate_named(backend, graphs_, g); !ok) return ok;
  graphs_.time = *named_tensor(graphs_, "time");
  const auto pair_outputs = setup_.gmfss.pair->output_names();
  const auto fusion_inputs = setup_.gmfss.fusion->input_names();
  for (std::uint32_t set = 0; set < 2; ++set) {
    if (auto ok = order_tensors(graphs_, set, pair_outputs, graphs_.pair_outputs[set], "pair"); !ok)
      return ok;
    if (auto ok = order_tensors(graphs_, set, fusion_inputs, graphs_.fusion_inputs[set], "fusion"); !ok)
      return ok;
    list_splats(graphs_, set);
  }
  record_feature_views(graphs_, pair_outputs);
  return {};
}

std::expected<void, Refusal> GmfssStage::enqueue_pair(const WorkFrame& a, const WorkFrame& b,
                                                      std::uint32_t set, std::uint64_t left) {
  const gpu::Lane back = shared_.lane.now();
  shared_.lane.use(gpu::Lane::Pair);
  auto ok = setup_.backend->kernels()->gmfss_frames(a.at_rife(), b.at_rife(), graphs_.frames->tensor());
  if (ok) {
    const bool reuse = setup_.gmfss.pair->next_gmfss_pair(left != 0 && left == last_right_);
    bind_feature_views(graphs_, set, reuse);
    const std::array inputs{graphs_.frames->tensor()};
    ok = blame_stage(setup_.backend->enqueue(*setup_.gmfss.pair, inputs, graphs_.pair_outputs[set]),
                     kMotionRefusalKey);
  }
  shared_.lane.use(back);
  return ok;
}

std::expected<void, Refusal> GmfssStage::run_pair() {
  // On its lane and in the other tensor set: the pair runs during the fusions of the previous pair still
  // queued, which read their set (gpu/lanes.h: the backend sets the waits between lanes, on the input frames
  // written by the measurement and on the set that fusions still read).
  set_ ^= 1U;
  auto ok = enqueue_pair(frames_.before(), frames_.now(), set_, frames_.serial_before());
  last_right_ = ok ? frames_.serial_now() : 0;
  if (!ok) return ok;
  pair_ready_ = true;
  ++pairs_;
  return {};
}

// --- Pair ahead ---

void GmfssStage::arrive(const DecodedFrame& frame, bool taken) {
  // The left frame is the previous one. The pair done ahead is used if the frame after is indeed this one,
  // taken as ingested ahead, to the right of the same frame.
  const bool same = taken && ahead_queued_ && ahead_frame_ == frame.id && ahead_epoch_ == frame.epoch &&
                    ahead_left_ == frames_.serial_before();
  ahead_queued_ = false;
  pair_ready_ = same;
  if (!same) return;
  set_ ^= 1U;
  last_right_ = frames_.serial_now();
  ahead_adopted_ = true;
  ++ahead_used_;
}

bool GmfssStage::next_expired() const {
  const DecodedFrame* after = shared_.next(1);
  return after != nullptr && next_.id() == after->id && grid_.expired(*after);
}

std::expected<void, Refusal> GmfssStage::run_ahead(bool allowed) {
  // The current pair has had its "pair" graph (otherwise the set on the other side could still serve it).
  if (setup_.gmfss.use == GmfssUse::Off) return {};
  // Has the current pair had a fusion since the last pass? (ahead_cool_)
  if (fusions_ != fusions_seen_) {
    ahead_cool_ = false;
  } else if (ahead_adopted_) {
    ahead_cool_ = true;
    ++ahead_wasted_;
  }
  fusions_seen_ = fusions_;
  ahead_adopted_ = false;
  if (!allowed || !pair_ready_ || ahead_queued_ || ahead_cool_ || !next_.id()) return {};
  if (next_expired()) {
    ++ahead_declined_expired_;
    return {};
  }
  auto ok = enqueue_pair(frames_.now(), next_.frame(), set_ ^ 1U, frames_.serial_now());
  last_right_ = 0;
  if (!ok) return ok;
  ahead_queued_ = true;
  ahead_frame_ = *next_.id();
  ahead_epoch_ = next_.epoch();
  ahead_left_ = frames_.serial_now();
  ++ahead_pairs_;
  return {};
}

// --- Fusion of an instant ---

std::expected<void, Refusal> GmfssStage::interpolate(float t, const gpu::Tensor& into) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // Fusion already queued at the arrival of the pair (early).
  for (std::size_t k = 0; k < early_t_.size(); ++k) {
    if (early_t_[k] == t) return ops.rife_crop(early_[k]->tensor(), into);
  }
  if (auto ok = fuse(t, graphs_.out->tensor()); !ok) return ok;
  return ops.rife_crop(graphs_.out->tensor(), into);
}

std::expected<void, Refusal> GmfssStage::fuse(float t, const gpu::Tensor& padded) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (!pair_ready_) {  // the "pair" graph serves all the frames of the pair
    if (auto ok = run_pair(); !ok) return ok;
  }
  graphs_.jobs.clear();
  for (const GmfssGraphs::Splat& splat : graphs_.splats[set_]) {
    graphs_.jobs.push_back({.source = splat.source,
                            .motion = splat.motion,
                            .s = kernels::gmfss_side_time(splat.side, t),
                            .out = splat.warped});
  }
  std::array results{padded};
  const std::vector<gpu::Tensor>& inputs = graphs_.fusion_inputs[set_];
  static const bool packed = [] {
    const char* value = std::getenv("KIRARI_AB_GMFSS_PACKED_SPLATS");  // env: bench
    return value != nullptr && (std::string_view(value) == "1" || std::string_view(value) == "2");
  }();
  if (packed || setup_.gmfss.direct_splats) {
    auto fused = ops.gmfss_fuse_splats(*setup_.gmfss.fusion, graphs_.jobs, graphs_.time, t, inputs, results);
    if (fused) {
      ++fusions_;
      return {};
    }
    if (fused.error().code != RefusalCode::FormatUnsupported)
      return blame_stage(std::move(fused), kMotionRefusalKey);
  }
  {
    KIRARI_TRACE("gmfss.splats");  // Nsight Systems: sending the eight splats and the instant
    if (auto ok = ops.soft_splat_fill(graphs_.jobs, graphs_.time, t); !ok) return ok;
  }
  if (auto ok =
          blame_stage(setup_.backend->enqueue(*setup_.gmfss.fusion, inputs, results), kMotionRefusalKey);
      !ok)
    return ok;
  ++fusions_;
  return {};
}

// --- Fusions at the arrival of the pair ---

std::expected<void, Refusal> GmfssStage::early(bool allowed) {
  // Like the passes at RIFE's arrival (upscale_early.cpp): without them, a fusion would go at each slot
  // returned by the display and the GPU would wait between them. The splats and the fusion of an instant
  // follow each other on the interpolation lane, in order: warped and time serve in turn without stepping on
  // each other.
  early_t_.fill(-1.0F);
  const OutputPlan& plan = grid_.outputs();
  // In Instant mode, fate may abandon the instant while waiting for the slot. The on-demand fusion keeps the
  // same instant and the same inputs, and launches nothing before the verdict.
  if (!allowed || early_refused_ || !shared_.engines.gmfss_only() || !frames_.previous ||
      plan.intermediates == 0)
    return {};
  const gpu::Lane back = shared_.lane.now();
  shared_.lane.use(gpu::Lane::Interpolate);
  std::expected<void, Refusal> ok;
  const kernels::RifeGeometry g = gmfss_geometry(setup_.rife_width, setup_.rife_height);
  for (std::uint32_t k = 0; k < plan.outputs && ok; ++k) {
    const float t = plan.instants[k].t;
    if (t <= 0.0F || t >= 1.0F) continue;
    if (!early_[k]) {
      if (auto made = alloc_planes(*setup_.backend, early_[k], 3, g.padded_width, g.padded_height); !made) {
        log_channel("gpu")->warn("GMFSS: fusion buffers on arrival refused ({}), fusions at the slot",
                                 made.error().detail);
        early_refused_ = true;
        break;
      }
    }
    ok = fuse(t, early_[k]->tensor());
    if (ok) {
      early_t_[k] = t;
      ++early_fusions_;
    }
  }
  shared_.lane.use(back);
  return ok;
}

// --- Summary in the log ---

void GmfssStage::log() const {
  if (setup_.gmfss.use == GmfssUse::Off) return;
  log_channel("gpu")->info(
      "GMFSS union: {} pairs, {} fusions ({} on arrival), {} pairs ahead of which {} reused and {} without "
      "fusion",
      pairs_ + ahead_pairs_, fusions_, early_fusions_, ahead_pairs_, ahead_used_, ahead_wasted_);
  log_channel("gpu")->info(
      "GMFSS alone: {} advances reused without an instant in time, {} advances avoided (deadline passed)",
      ahead_adopted_all_late_, ahead_declined_expired_);
}

}  // namespace kirari::app::play
