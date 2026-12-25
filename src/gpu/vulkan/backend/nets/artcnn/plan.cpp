// Sections: Strips and pieces; Forms.
#include "gpu/vulkan/backend/nets/artcnn/plan.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>

namespace kirari::gpu::vk::artcnn {
namespace {

constexpr std::uint32_t div_up(std::uint32_t a, std::uint32_t b) {
  return (a + b - 1) / b;
}

// --- Strips and pieces ---

// Columns that a strip loses, five on each side (shaders/artcnn_group.glsl, kLost). The first one has the
// edge of the frame on its left and only loses one there.
constexpr std::uint32_t kLost = 10;
std::uint32_t strips_of(std::uint32_t width, std::uint32_t strip) {
  const std::uint32_t first = strip - 6;
  return width <= first ? 1 : 1 + div_up(width - first, strip - kLost);
}

// The stages, of two rows, that a piece makes before its first rows go out, weighed by what they compute:
// most layers have nothing to do in the first ones (shaders/artcnn.comp).
constexpr double kWarmUp = 2.84;

// The rows of a piece, an even number, when the card runs `at_once` groups together: they end together, so
// that the last ones must not leave most of the card idle; and each piece costs its first stages.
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

// --- Forms ---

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

// 0: none fits. The lanes take the largest size that a pipeline can ask for: the weights are read once by
// subgroup, and a lane costs less in a large one (RDNA in wave64).
std::uint32_t subgroup_of(const Form& form, const net::Target& target) {
  const std::uint32_t pairs = form.strip / 2;
  if (form.tiles) {
    const std::uint32_t size = form.tiles->subgroup();
    const bool fits = size >= target.subgroup_min && size <= target.subgroup_max && pairs % size == 0;
    return fits ? size : 0;
  }
  for (std::uint32_t size = target.subgroup_max; size != 0 && size >= target.subgroup_min; size /= 2)
    if (pairs % size == 0) return size;
  return 0;
}

// The strip of a form that leaves the fewest columns to compute, lost ones included; at equal numbers, the
// first of this list. Nothing if the device allows none.
std::optional<Form> in_strips(Form form, const Frame& frame, const net::Target& target) {
  std::optional<Form> best;
  std::uint32_t fewest = 0;
  for (const std::uint32_t strip : {128U, 256U, 64U}) {
    form.strip = strip;
    form.subgroup = subgroup_of(form, target);
    if (form.subgroup == 0 || form.lanes() > target.max_workgroup_invocations ||
        shared_bytes(form.channels, strip) > target.max_shared_memory)
      continue;
    const std::uint32_t columns = strips_of(frame.width, strip) * strip;
    if (best && columns >= fewest) continue;
    best = form;
    fewest = columns;
  }
  return best;
}

}  // namespace

std::string_view Form::shader() const {
  static constexpr std::array<std::array<std::string_view, 3>, 4> kModules{{
      {"artcnn_c16_dot2", "artcnn_c16_f32", "artcnn_c16_f16"},
      {"artcnn_c32_dot2", "artcnn_c32_f32", "artcnn_c32_f16"},
      {"artcnn_c16_tiles_dot2", "artcnn_c16_tiles_f32", "artcnn_c16_tiles_f16"},
      {"artcnn_c32_tiles_dot2", "artcnn_c32_tiles_f32", "artcnn_c32_tiles_f16"},
  }};
  return kModules[(tiles ? 2U : 0U) + (channels == 32 ? 1U : 0U)][static_cast<std::size_t>(sums)];
}

std::vector<std::uint32_t> Form::constants() const {
  std::vector<std::uint32_t> out{strip, lanes(), ahead};
  // gl_CooperativeMatrixLayoutColumnMajor is 1, RowMajor 0 (GLSL_KHR_cooperative_matrix).
  if (tiles) out.insert(out.end(), {tiles->rows, tiles->inner, tiles->cols, tiles->by_columns ? 1U : 0U});
  return out;
}

std::string Form::key() const {
  std::string text = std::format("{}:{}:{}:{}", shader(), ahead, strip, subgroup);
  if (tiles)
    text += std::format(":{}x{}x{}{}", tiles->rows, tiles->inner, tiles->cols, tiles->by_columns ? "c" : "");
  return text;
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

std::vector<Form> forms(std::uint32_t channels, const Frame& frame, const DeviceProfile& profile,
                        bool strict) {
  const net::Target& target = profile.target;
  if (channels != 16 && channels != 32) return {};
  if (frame.height == 0 || frame.width == 0 || !target.f16_storage || !target.f16_math) return {};
  std::vector<Form> out;
  const auto offer = [&](const Form& form) {
    if (const auto cut = in_strips(form, frame, target)) out.push_back(*cut);
  };
  const Form lanes{
      .sums = sums_for(target, strict), .ahead = ahead_for(profile.family), .channels = channels};
  if (target.matrix_units && (target.matrix_first || !strict)) {
    Form form = lanes;
    form.tiles = Tiles{.by_columns = matrix_b_columns_suited(profile.family)};
    if (form.sums == Sums::Half && !target.matrix_f16_acc) form.sums = Sums::Float;
    offer(form);
  }
  offer(lanes);
  return out;
}

Groups groups_of(const Form& form, const Frame& frame, std::uint32_t rows) {
  return {.strips = strips_of(frame.width, form.strip), .pieces = div_up(frame.height, rows)};
}

std::vector<std::uint32_t> heights(const Form& form, const Frame& frame, std::uint32_t compute_units) {
  std::vector<std::uint32_t> out;
  const auto add = [&out](std::uint32_t rows) {
    if (!std::ranges::contains(out, rows)) out.push_back(rows);
  };
  // Without the number of units, one of these is on average 10 % slower than the best height, from 4 to 300
  // groups at once (computed).
  if (compute_units == 0) {
    for (const std::uint32_t rows : {20U, 30U, 44U, 66U, 100U, 150U})
      add(2 * div_up(frame.height, 2 * div_up(frame.height, rows)));
    return out;
  }
  // A unit takes as many groups as its registers and its shared memory hold, a number that no driver tells:
  // three on Ada (measured).
  constexpr std::uint32_t kMostGroups = 4;
  const std::uint32_t strips = strips_of(frame.width, form.strip);
  for (std::uint32_t groups = 1; groups <= kMostGroups; ++groups)
    add(rows_of(frame.height, strips, groups * compute_units));
  return out;
}

}  // namespace kirari::gpu::vk::artcnn
