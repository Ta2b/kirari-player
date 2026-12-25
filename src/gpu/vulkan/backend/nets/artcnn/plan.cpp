// Sections: Strips and pieces; Forms.
#include "gpu/vulkan/backend/nets/artcnn/plan.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <optional>

namespace kirari::gpu::vk::artcnn {
namespace {

constexpr std::uint32_t div_up(std::uint32_t a, std::uint32_t b) {
  return (a + b - 1) / b;
}

// --- Strips and pieces ---

// Columns that a strip of the lanes loses, five on each side (shaders/artcnn_group.glsl, kLost). The first
// one has the edge of the frame on its left and only loses one there.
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
  for (std::uint32_t size = target.subgroup_max; size != 0 && size >= target.subgroup_min; size /= 2)
    if (pairs % size == 0) return size;
  return 0;
}

bool fits(const Form& form, const net::Target& target) {
  return form.lanes() <= target.max_workgroup_invocations && form.shared_bytes() <= target.max_shared_memory;
}

// The strip of a form that leaves the fewest columns to compute, lost ones included; at equal numbers, the
// first of this list. Nothing if the device allows none.
std::optional<Form> in_strips(Form form, const Frame& frame, const net::Target& target) {
  std::optional<Form> best;
  std::uint32_t fewest = 0;
  for (const std::uint32_t strip : {128U, 256U, 64U}) {
    form.strip = strip;
    form.subgroup = subgroup_of(form, target);
    if (form.subgroup == 0 || !fits(form, target)) continue;
    const std::uint32_t columns = strips_of(frame.width, strip) * strip;
    if (best && columns >= fewest) continue;
    best = form;
    fewest = columns;
  }
  return best;
}

// A form whose strips are laid end to end, if the device and the frame allow it: a group for each compute
// unit, on pairs of columns of the frame.
std::optional<Form> end_to_end(const Form& form, const Frame& frame, const net::Target& target) {
  if (target.compute_units == 0) return std::nullopt;
  if (frame.width < form.strip || frame.width % 2 != 0 || frame.height < 2) return std::nullopt;
  if (form.subgroup < target.subgroup_min || form.subgroup > target.subgroup_max) return std::nullopt;
  return fits(form, target) ? std::optional(form) : std::nullopt;
}

// Of the matrix units. Products of sixteen inputs are faster on Ada (with 16 channels, 0.71 ms against 0.74
// for a frame of 1080p on an L4); on Turing they give wrong values in most frames (24 of 30 on a T4), those
// of eight inputs in none (of 250).
std::optional<Form> on_matrices(std::uint32_t channels, const Frame& frame, const DeviceProfile& profile) {
  if (!profile.matrix_thin) return std::nullopt;
  return end_to_end({.inputs = profile.family == GpuFamily::NvidiaAda ? 16U : 8U,
                     .channels = channels,
                     .strip = 64,
                     .subgroup = 32},
                    frame, profile.target);
}

// Steps of a stage of the held kernel, as many as its shared memory allows, and columns of a step
// (shaders/artcnn_held_group.glsl).
constexpr std::uint32_t held_steps(std::uint32_t channels) {
  return channels == 32 ? 15 : 12;
}
constexpr std::uint32_t held_columns(std::uint32_t channels) {
  return channels == 32 ? 4 : 8;
}

// Of the lanes that keep their weights in their registers: the GeForce without matrix units (GTX 16, or an
// older driver), whose lanes have the 255 registers that it takes, and where float16 goes twice as fast as
// float.
std::optional<Form> in_registers(std::uint32_t channels, const Frame& frame, const DeviceProfile& profile) {
  switch (profile.family) {
    case GpuFamily::NvidiaTuring:
    case GpuFamily::NvidiaAmpere:
    case GpuFamily::NvidiaAda:
    case GpuFamily::NvidiaBlackwell:
      return end_to_end({.held = true,
                         .channels = channels,
                         .strip = held_steps(channels) * held_columns(channels),
                         .subgroup = 32},
                        frame, profile.target);
    default:
      return std::nullopt;
  }
}

}  // namespace

std::uint32_t Form::lanes() const {
  if (held) return 256;
  if (inputs != 0) return channels == 32 ? 256 : 384;
  return strip * (channels / 16);
}

std::uint32_t Form::shared_bytes() const {
  if (held) {
    // Eleven slots of activations of a step; by step, the last two rows of four layers; by pair of columns,
    // the luma and the colours, with a place of its own for a lane that has nothing to put, then the skip and
    // the enlarged luma, whose last steps wait to leave; with 16 channels, the sums of four turns of the last
    // layer.
    const std::uint32_t steps = held_steps(channels), step = held_columns(channels) / 2, pairs = step * steps;
    const std::uint32_t acts = 11 * 64 * 16, rows = 128 * steps * 16;
    const std::uint32_t lumas = (10 * (pairs + 4) + 32) * 4, tints = (4 * (pairs + 2) + 32) * 8;
    const std::uint32_t leaving = (channels == 32 ? 2 : 3) * 4 * step;
    const std::uint32_t phases = (20 * (pairs / 2 + 2) + 4 * pairs + leaving) * 8;
    const std::uint32_t points = channels == 32 ? 0 : 4 * 6 * 32 * 4;
    return acts + rows + lumas + tints + phases + points;
  }
  if (inputs != 0) {
    // The activations, by pairs of columns; the luma, then the colours, by turns of two rows, of which the
    // luma has two again, in multiples of 16 bytes.
    constexpr std::uint32_t kPlaces = 17;
    const std::uint32_t pairs = channels == 32 ? 138 : 4 * 33 + 1;
    const std::uint32_t across = channels == 32 ? 37 : 34, turns = channels == 32 ? 9 : 13;
    return pairs * kPlaces * 16 + div_up(across * (turns + 2 + 2 * turns), 2) * 16;
  }
  const std::uint32_t pairs = strip / 2;
  const std::uint32_t acts = 6 * (channels / 8) * 2 * (pairs + 2) * 16;
  const std::uint32_t lumas = 8 * (pairs + 5) * 4;
  const std::uint32_t passed = (channels == 32 ? 6 : 2) * pairs * 16;
  return acts + lumas + passed;
}

std::string_view Form::shader() const {
  static constexpr std::array<std::array<std::string_view, 3>, 2> kModules{{
      {"artcnn_c16_dot2", "artcnn_c16_f32", "artcnn_c16_f16"},
      {"artcnn_c32_dot2", "artcnn_c32_f32", "artcnn_c32_f16"},
  }};
  if (held) return channels == 32 ? "artcnn_c32_held" : "artcnn_c16_held";
  if (inputs == 16) return channels == 32 ? "artcnn_c32_matrix16" : "artcnn_c16_matrix16";
  if (inputs != 0) return channels == 32 ? "artcnn_c32_matrix8" : "artcnn_c16_matrix8";
  return kModules[channels == 32 ? 1U : 0U][static_cast<std::size_t>(sums)];
}

std::vector<std::uint32_t> Form::constants() const {
  if (end_to_end()) return {};
  return {strip, lanes(), ahead};
}

std::string Form::key() const {
  return std::format("{}:{}:{}:{}", shader(), ahead, strip, subgroup);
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
  if (!strict) {
    if (const auto form = on_matrices(channels, frame, profile)) return {*form};
    if (const auto form = in_registers(channels, frame, profile)) return {*form};
  }
  const auto form =
      in_strips({.sums = sums_for(target, strict), .ahead = ahead_for(profile.family), .channels = channels},
                frame, target);
  return form ? std::vector{*form} : std::vector<Form>{};
}

Groups groups_of(const Form& form, const Frame& frame, std::uint32_t cut) {
  if (form.end_to_end()) return {.strips = cut, .pieces = 1};
  return {.strips = strips_of(frame.width, form.strip), .pieces = div_up(frame.height, cut)};
}

std::vector<std::uint32_t> cuts(const Form& form, const Frame& frame, std::uint32_t compute_units) {
  if (form.end_to_end()) return {compute_units};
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

Sample sample_of(const Form& form, const Frame& frame) {
  const std::uint32_t height = 24 - frame.height % 2;
  // Two or three strips laid end to end, between five groups; or two strips in two pieces.
  if (form.end_to_end()) return {.frame = {.height = height, .width = 130}, .cut = 5};
  return {.frame = {.height = height, .width = form.strip + 2 - frame.width % 2}, .cut = 12};
}

}  // namespace kirari::gpu::vk::artcnn
