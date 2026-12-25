#include "gpu/vulkan/backend/nets/artcnn/plan.h"

#include <algorithm>

namespace kirari::gpu::vk::artcnn {
namespace {

constexpr std::uint32_t div_up(std::uint32_t a, std::uint32_t b) {
  return (a + b - 1) / b;
}

// Columns that a strip loses, five on each side (shaders/artcnn_group.glsl, kLost). The first one has the
// edge of the frame on its left and only loses one there.
constexpr std::uint32_t kLost = 10;
std::uint32_t strips_of(std::uint32_t width, std::uint32_t strip) {
  const std::uint32_t first = strip - 6;
  return width <= first ? 1 : 1 + div_up(width - first, strip - kLost);
}

// The largest size that a pipeline can ask for and that divides half a strip: the weights are read once by
// subgroup, and a lane costs less in a large one (RDNA in wave64). 0: none.
std::uint32_t subgroup_of(std::uint32_t strip, const net::Target& target) {
  for (std::uint32_t size = target.subgroup_max; size != 0 && size >= target.subgroup_min; size /= 2)
    if (strip / 2 % size == 0) return size;
  return 0;
}

// The stages, of two rows, that a piece makes before its first rows go out, weighed by what they compute:
// most layers have nothing to do in the first ones (shaders/artcnn.comp).
constexpr double kWarmUp = 2.84;
// Groups that a compute unit runs together: its registers hold about 256 lanes of this kernel, on Radeon as
// on GeForce cards.
constexpr std::uint32_t kUnitLanes = 256;
// Rows of a piece on a card that does not say how many units it has: on average 13 % slower than the best
// choice at 1080p, from 4 to 96 units (computed, not measured).
constexpr std::uint32_t kUnknownRows = 60;

// The rows of a piece, an even number: the groups run together end together, so that the last ones must not
// leave most of the card idle; and each piece costs its first stages.
std::uint32_t rows_of(std::uint32_t height, std::uint32_t strips, std::uint32_t at_once) {
  std::uint32_t best = height + height % 2;
  double least = 0.0;
  for (std::uint32_t pieces = 1; pieces <= div_up(height, 16); ++pieces) {
    const std::uint32_t stages = div_up(height, 2 * pieces);
    const double time = div_up(strips * div_up(height, 2 * stages), at_once) * (stages + kWarmUp);
    if (pieces != 1 && time >= least) continue;
    best = 2 * stages;
    least = time;
  }
  return best;
}

Sums sums_for(const net::Target& target, bool strict) {
  if (target.f16_dot2) return target.f16_dot2_glsl ? Sums::Float : Sums::Paired;
  return strict ? Sums::Float : Sums::Half;
}

// On a Radeon, a weight waits in the scalar registers, which the kernel has left; reading it three products
// early takes about 15 % off the time (simulated, not measured). Elsewhere it would take registers of every
// lane.
std::uint32_t ahead_for(GpuFamily family) {
  switch (family) {
    case GpuFamily::AmdBeforeRdna3:
    case GpuFamily::AmdRdna3:
    case GpuFamily::AmdRdna4:
      return 3;
    default:
      return 0;
  }
}

}  // namespace

std::string_view Plan::shader() const {
  const bool wide = channels == 32;
  switch (sums) {
    case Sums::Paired:
      return wide ? "artcnn_c32_dot2" : "artcnn_c16_dot2";
    case Sums::Float:
      return wide ? "artcnn_c32_f32" : "artcnn_c16_f32";
    case Sums::Half:
      return wide ? "artcnn_c32_f16" : "artcnn_c16_f16";
  }
  return {};
}

std::uint32_t shared_bytes(std::uint32_t channels, std::uint32_t strip) {
  const std::uint32_t pairs = strip / 2;
  const std::uint32_t acts = 6 * (channels / 8) * 2 * (pairs + 2) * 16;
  const std::uint32_t lumas = 8 * (pairs + 5) * 4;
  const std::uint32_t passed = (channels == 32 ? 6 : 2) * pairs * 16;
  return acts + lumas + passed;
}

bool suits(GpuFamily family) {
  switch (family) {
    case GpuFamily::NvidiaPascal:
    case GpuFamily::IntelXeLp:
    case GpuFamily::IntelXeLpg:
    case GpuFamily::IntelAlchemist:
    case GpuFamily::IntelXe2:
    case GpuFamily::Apple:
      return false;
    default:
      return true;
  }
}

Plan cut(Plan plan, const Frame& frame, std::uint32_t rows) {
  plan.rows = rows;
  plan.strips = strips_of(frame.width, plan.strip);
  plan.pieces = div_up(frame.height, rows);
  return plan;
}

std::optional<Plan> plan(std::uint32_t channels, const Frame& frame, const DeviceProfile& profile,
                         std::uint32_t compute_units, bool strict) {
  const net::Target& target = profile.target;
  if (channels != 16 && channels != 32) return std::nullopt;
  if (frame.height == 0 || frame.width == 0 || !target.f16_storage || !target.f16_math) return std::nullopt;
  Plan best;
  // The fewest columns computed, lost ones included; at equal numbers, the first of this list.
  for (const std::uint32_t strip : {128U, 256U, 64U}) {
    Plan p{.sums = sums_for(target, strict),
           .ahead = ahead_for(profile.family),
           .channels = channels,
           .strip = strip};
    p.subgroup = subgroup_of(strip, target);
    p.strips = strips_of(frame.width, strip);
    if (p.subgroup == 0 || p.lanes() > target.max_workgroup_invocations ||
        shared_bytes(channels, strip) > target.max_shared_memory)
      continue;
    if (best.strip == 0 || p.strips * strip < best.strips * best.strip) best = p;
  }
  if (best.strip == 0) return std::nullopt;
  const std::uint32_t at_once = compute_units * std::max(1U, kUnitLanes / best.lanes());
  const std::uint32_t rows = at_once != 0 ? rows_of(frame.height, best.strips, at_once)
                                          : 2 * div_up(frame.height, 2 * div_up(frame.height, kUnknownRows));
  return cut(best, frame, rows);
}

}  // namespace kirari::gpu::vk::artcnn
