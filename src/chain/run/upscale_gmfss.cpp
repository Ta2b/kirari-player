// GMFSS Fortuna Union in the gpu stage (upscale_stage.h, kernels/spec/gmfss.h). The "pair" graph once per
// pair, on a and b at RIFE's size; at each wanted frame, eight splats (the image and the level 1 features,
// levels 2 and 3, two sides) then the "fusion" graph, which receives the instant.
//
// GMFSS alone (GmfssUse::Only): the fusion at each instant, like RIFE image, without RIFE.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <span>
#include <string>
#include <string_view>

#include "chain/run/frame_latency.h"
#include "chain/run/stage_blame.h"
#include "chain/run/upscale_stage.h"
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

std::expected<void, Refusal> alloc_f16(gpu::Backend& backend, std::unique_ptr<gpu::TensorBuffer>& into,
                                       int channels, int width, int height) {
  auto tensor = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, channels, height, width}});
  if (!tensor) return std::unexpected(std::move(tensor.error()));
  into = std::move(*tensor);
  return {};
}

// What the mode asks of the stage: both graphs, without other interpolation, at the working size.
std::expected<void, Refusal> gmfss_fits(const UpscaleSetup& s, bool by_motion, bool drba) {
  if (s.gmfss.pair == nullptr || s.gmfss.fusion == nullptr)
    return refuse(RefusalCode::FieldMissing, "GMFSS : les graphes « paire » et « fusion » manquent");
  const bool alone = s.rife == nullptr && !by_motion && !drba;
  if (s.gmfss.use == GmfssUse::Only &&
      (!alone || s.rife_width != s.work_width || s.rife_height != s.work_height))
    return refuse(RefusalCode::FieldOutOfRange,
                  "GMFSS seul : sans RIFE ni DistilDRBA, à la taille de travail");
  if (s.gmfss.pair->input_names().size() != 1 || s.gmfss.fusion->output_names().size() != 1)
    return refuse(RefusalCode::GraphInvalid,
                  "GMFSS : une entrée à la paire, une sortie à la fusion attendues");
  return {};
}

// The named tensors of both graphs, at padded planes g: per side, half and feature at 1/2, then per level l
// (1/2, 1/4, 1/8) source (levels 2 and 3), motion and warped; finally time, 1 × 1 × 1 × 1.
std::expected<void, Refusal> allocate_named(gpu::Backend& backend, GmfssBuffers& gmfss,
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
      if (auto ok = alloc_f16(backend, tensor, dims[0], g.padded_width / scale, g.padded_height / scale); !ok)
        return ok;
      gmfss.named.emplace_back(set == 0 ? name : name + "#1", std::move(tensor));
    }
  }
  std::unique_ptr<gpu::TensorBuffer> time;
  if (auto ok = alloc_f16(backend, time, 1, 1, 1); !ok) return ok;
  gmfss.named.emplace_back("time", std::move(time));
  return {};
}

const gpu::Tensor* named_tensor(const GmfssBuffers& gmfss, std::string_view name) {
  const auto found = std::ranges::find(gmfss.named, name, [](const auto& entry) { return entry.first; });
  return found == gmfss.named.end() ? nullptr : &found->second->tensor();
}

// The tensor name of set set: its "#1" copy in the second set, otherwise the shared one (warped, time).
const gpu::Tensor* set_tensor(const GmfssBuffers& gmfss, std::string_view name, std::uint32_t set) {
  if (set == 1) {
    if (const gpu::Tensor* own = named_tensor(gmfss, std::string(name) + "#1")) return own;
  }
  return named_tensor(gmfss, name);
}

// The tensors in the order the engine says; an unknown name comes from another export.
std::expected<void, Refusal> order_tensors(const GmfssBuffers& gmfss, std::uint32_t set,
                                           std::span<const std::string> names, std::vector<gpu::Tensor>& into,
                                           std::string_view graph) {
  for (const std::string& name : names) {
    const gpu::Tensor* found = set_tensor(gmfss, name, set);
    if (found == nullptr)
      return refuse(RefusalCode::GraphInvalid,
                    std::format("GMFSS : tenseur « {} » inconnu dans le graphe {}", name, graph));
    into.push_back(*found);
  }
  return {};
}

// Each side pushes its sources by its motion; at level 1, the image then the features, each in its slice of
// warped{k}_1.
void list_splats(GmfssBuffers& gmfss, std::uint32_t set) {
  const auto at = [&](const std::string& name) { return *set_tensor(gmfss, name, set); };
  std::vector<GmfssBuffers::Splat>& splats = gmfss.splats[set];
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

void record_feature_views(GmfssBuffers& gmfss, std::span<const std::string> names) {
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

void bind_feature_views(GmfssBuffers& gmfss, std::uint32_t set, bool reuse) {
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

std::expected<void, Refusal> enqueue_pair(const UpscaleSetup& setup, GmfssBuffers& gmfss, std::uint32_t set,
                                          std::uint64_t left) {
  const bool reuse = setup.gmfss.pair->next_gmfss_pair(left != 0 && left == gmfss.last_pair_right);
  bind_feature_views(gmfss, set, reuse);
  const std::array inputs{gmfss.frames->tensor()};
  return blame_stage(setup.backend->enqueue(*setup.gmfss.pair, inputs, gmfss.pair_outputs[set]),
                     kMotionRefusalKey);
}

}  // namespace

// --- Allocation and "pair" graph ---

std::expected<void, Refusal> UpscaleStage::allocate_gmfss() {
  if (auto ok = allocate_half(); !ok) return ok;  // called at the end of allocate, after the scale per pair
  gmfss_.early_t.fill(-1.0F);
  const GmfssSetup& setup = setup_.gmfss;
  if (setup.use == GmfssUse::Off) return {};
  if (auto ok = gmfss_fits(setup_, by_motion(), drba()); !ok) return ok;
  gpu::Backend& backend = *setup_.backend;
  const kernels::RifeGeometry g = gmfss_geometry(setup_.rife_width, setup_.rife_height);
  if (auto ok =
          alloc_f16(backend, gmfss_.frames, kernels::kGmfssFramePlanes, g.padded_width, g.padded_height);
      !ok)
    return ok;
  if (auto ok = alloc_f16(backend, gmfss_.out, 3, g.padded_width, g.padded_height); !ok) return ok;
  if (auto ok = allocate_named(backend, gmfss_, g); !ok) return ok;
  gmfss_.time = *named_tensor(gmfss_, "time");
  for (std::uint32_t set = 0; set < 2; ++set) {
    if (auto ok = order_tensors(gmfss_, set, setup.pair->output_names(), gmfss_.pair_outputs[set], "paire");
        !ok)
      return ok;
    if (auto ok =
            order_tensors(gmfss_, set, setup.fusion->input_names(), gmfss_.fusion_inputs[set], "fusion");
        !ok)
      return ok;
    list_splats(gmfss_, set);
  }
  record_feature_views(gmfss_, setup.pair->output_names());
  return {};
}

std::expected<void, Refusal> UpscaleStage::run_gmfss(float t, const gpu::Tensor& into) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // Fusion already queued at the arrival of the pair (run_gmfss_early).
  for (std::size_t k = 0; k < gmfss_.early_t.size(); ++k) {
    if (gmfss_.early_t[k] == t) return ops.rife_crop(gmfss_.early[k]->tensor(), into);
  }
  if (auto ok = fuse_gmfss(t, gmfss_.out->tensor()); !ok) return ok;
  return ops.rife_crop(gmfss_.out->tensor(), into);
}

std::expected<void, Refusal> UpscaleStage::run_gmfss_pair() {
  // On its lane and in the other tensor set: the pair runs during the fusions of the previous pair still
  // queued, which read their set (gpu/lanes.h: the backend sets the waits between lanes, on the input frames
  // written by the measurement and on the set that fusions still read).
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const gpu::Lane back = lane_;
  gmfss_.set ^= 1U;
  use_lane(gpu::Lane::Pair);
  auto ok = ops.gmfss_frames(rife_source(current_ ^ 1U), rife_source(current_), gmfss_.frames->tensor());
  if (ok) ok = enqueue_pair(setup_, gmfss_, gmfss_.set, source_serial_[current_ ^ 1U]);
  use_lane(back);
  gmfss_.last_pair_right = ok ? source_serial_[current_] : 0;
  if (!ok) return ok;
  gmfss_.pair_ready = true;
  ++gmfss_.pairs;
  return {};
}

// --- Paire en avance ---

bool UpscaleStage::gmfss_ahead_expired() const {
  if (!gmfss_only() || setup_.clock == nullptr || (setup_.live && setup_.live->free_active())) return false;
  const DecodedFrame* after = next();
  if (after == nullptr || ahead_.id != after->id || after->pts_us == kNoPts) return false;
  const ClockSnapshot clock = setup_.clock->snapshot();
  if (!clock.valid || clock.epoch != after->epoch || !(clock.rate > 0.0)) return false;
  const auto host = host_now_us();
  // The intermediate frames of the fixed grid come before the right source.
  if (after->pts_us < clock.media_at(host)) return true;
  if (!cadence_) return false;
  // Replaying the grid on a copy leaves the on-demand lane available if the clock realigns.
  auto projected = *cadence_;
  const auto future = projected.push(core::stamp_of(*after));
  if (future.event != core::GridEvent::Pair) return false;
  const auto factor = projected.factor();
  const auto period =
      std::max<std::int64_t>(pts_gap_us(head_.pts_us, after->pts_us), 0) * factor.den / factor.num;
  const auto ready = ready_media_us(clock, host, period, latency_us());
  return std::ranges::none_of(future.instants(), [ready](const core::OutputInstant& at) {
    return !at.is_source() && (!at.pts_us || *at.pts_us >= ready);
  });
}

std::expected<void, Refusal> UpscaleStage::run_gmfss_ahead() {
  // The current pair has had its "pair" graph (otherwise the set on the other side could still serve it).
  // Nothing during a smoothed hold, where the frame after is not the B of the next pair.
  if (setup_.gmfss.use == GmfssUse::Off) return {};
  // Has the current pair had a fusion since the last pass? (ahead_cool)
  if (gmfss_.fusions != gmfss_.fusions_seen) {
    gmfss_.ahead_cool = false;
  } else if (gmfss_.ahead_adopted) {
    gmfss_.ahead_cool = true;
    ++gmfss_.ahead_wasted;
  }
  gmfss_.fusions_seen = gmfss_.fusions;
  gmfss_.ahead_adopted = false;
  if (late_fate_now_) return {};
  if (!gmfss_.pair_ready || gmfss_.ahead_queued || gmfss_.ahead_cool) return {};
  if (smooth_first_ || smooth_second_ || !ahead_.id) return {};
  if (gmfss_ahead_expired()) {
    ++gmfss_.ahead_declined_expired;
    return {};
  }
  gpu::KernelOps& ops = *setup_.backend->kernels();
  const std::uint32_t set = gmfss_.set ^ 1U;
  const gpu::Tensor& next = ahead_.small ? ahead_.small->tensor() : ahead_.rgb->tensor();
  const gpu::Lane back = lane_;
  use_lane(gpu::Lane::Pair);
  auto ok = ops.gmfss_frames(rife_source(current_), next, gmfss_.frames->tensor());
  if (ok) ok = enqueue_pair(setup_, gmfss_, set, source_serial_[current_]);
  use_lane(back);
  gmfss_.last_pair_right = 0;
  if (!ok) return ok;
  gmfss_.ahead_queued = true;
  gmfss_.ahead_frame = ahead_.id->value;
  gmfss_.ahead_epoch = ahead_.epoch;
  gmfss_.ahead_left = source_serial_[current_];
  ++gmfss_.ahead_pairs;
  return {};
}

void UpscaleStage::adopt_gmfss_ahead(const DecodedFrame& frame, bool taken) {
  // next_source just passed: the left frame is current_ ^ 1. The pair done ahead is used if the frame after
  // is indeed this one, taken as ingested ahead, to the right of the same frame.
  const bool same = taken && gmfss_.ahead_queued && gmfss_.ahead_frame == frame.id.value &&
                    gmfss_.ahead_epoch == frame.epoch && gmfss_.ahead_left == source_serial_[current_ ^ 1U];
  gmfss_.ahead_queued = false;
  if (!same) return;
  gmfss_.set ^= 1U;
  gmfss_.last_pair_right = source_serial_[current_];
  gmfss_.pair_ready = true;
  gmfss_.ahead_adopted = true;
  ++gmfss_.ahead_used;
}

// --- Fusion of an instant ---

std::expected<void, Refusal> UpscaleStage::fuse_gmfss(float t, const gpu::Tensor& padded) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  if (!gmfss_.pair_ready) {  // the "pair" graph serves all the frames of the pair
    if (auto ok = run_gmfss_pair(); !ok) return ok;
  }
  gmfss_.jobs.clear();
  for (const GmfssBuffers::Splat& splat : gmfss_.splats[gmfss_.set]) {
    gmfss_.jobs.push_back({.source = splat.source,
                           .motion = splat.motion,
                           .s = kernels::gmfss_side_time(splat.side, t),
                           .out = splat.warped});
  }
  std::array results{padded};
  const std::vector<gpu::Tensor>& inputs = gmfss_.fusion_inputs[gmfss_.set];
  static const bool packed = [] {
    const char* value = std::getenv("KIRARI_AB_GMFSS_PACKED_SPLATS");  // env: banc
    return value != nullptr && (std::string_view(value) == "1" || std::string_view(value) == "2");
  }();
  if (packed || setup_.gmfss.direct_splats) {
    auto fused = ops.gmfss_fuse_splats(*setup_.gmfss.fusion, gmfss_.jobs, gmfss_.time, t, inputs, results);
    if (fused) {
      ++gmfss_.fusions;
      return {};
    }
    if (fused.error().code != RefusalCode::FormatUnsupported)
      return blame_stage(std::move(fused), kMotionRefusalKey);
  }
  {
    KIRARI_TRACE("gmfss.splats");  // Nsight Systems: sending the eight splats and the instant
    if (auto ok = ops.soft_splat_fill(gmfss_.jobs, gmfss_.time, t); !ok) return ok;
  }
  if (auto ok =
          blame_stage(setup_.backend->enqueue(*setup_.gmfss.fusion, inputs, results), kMotionRefusalKey);
      !ok)
    return ok;
  ++gmfss_.fusions;
  return {};
}

// --- Fusions at the arrival of the pair ---

std::expected<void, Refusal> UpscaleStage::run_gmfss_early() {
  // Like the passes at RIFE's arrival (upscale_early.cpp): without them, a fusion would go at each slot
  // returned by the display and the GPU would wait between them. The splats and the fusion of an instant
  // follow each other on the interpolation lane, in order: warped and time serve in turn without stepping on
  // each other.
  gmfss_.early_t.fill(-1.0F);
  // In Instant mode, fate may abandon the instant while waiting for the slot. The on-demand fusion keeps the
  // same instant and the same inputs, and launches nothing before the verdict.
  if (late_fate_now_) return {};
  if (!early_possible()) return {};  // early_.runs and gmfss_.early have kMaxInstantsPerPair places
  const gpu::Lane back = lane_;
  use_lane(gpu::Lane::Interpolate);
  std::expected<void, Refusal> ok;
  const kernels::RifeGeometry g = gmfss_geometry(setup_.rife_width, setup_.rife_height);
  for (std::uint32_t k = 0; k < outputs_ && ok; ++k) {
    const float t = instants_[k].t;
    if (t <= 0.0F || t >= 1.0F) continue;
    if (!gmfss_.early[k]) {
      if (auto made = alloc_f16(*setup_.backend, gmfss_.early[k], 3, g.padded_width, g.padded_height);
          !made) {
        log_channel("gpu")->warn("GMFSS : tampons des fusions à l'arrivée refusés ({}), fusions au slot",
                                 made.error().detail);
        early_.refused = true;
        break;
      }
    }
    ok = fuse_gmfss(t, gmfss_.early[k]->tensor());
    if (ok) {
      gmfss_.early_t[k] = t;
      ++gmfss_.early_fusions;
    }
  }
  use_lane(back);
  return ok;
}

}  // namespace kirari::app::play
