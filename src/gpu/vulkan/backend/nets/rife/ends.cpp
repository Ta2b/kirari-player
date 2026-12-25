#include "gpu/vulkan/backend/nets/rife/ends.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <span>
#include <string_view>

#include "gpu/vulkan/backend/net/tile_place.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kTile = 16;
constexpr std::uint32_t kSubgroup = 32;
constexpr std::size_t kPhases = 4;  // of the DepthToSpace
constexpr std::size_t kFlow = 4;    // the first values of a pixel; then its mask, then its attributes

constexpr std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

// The values of a pixel that the kernel makes.
constexpr std::size_t values_of(bool motion) {
  return motion ? kFlow + 1 : kernels::kFusedOutChannels / kPhases;
}
// Matrices of outputs: four of flows; of the mask alone or, for the tables, four of it with three attributes,
// four of the next four, and the last one's.
constexpr std::size_t tiles_of(bool motion) {
  return motion ? 5 : 13;
}

// The value that column j of a tile of outputs holds: a pixel of the 4 × 4 around the corner, and which of
// its values.
struct Place {
  std::size_t row = 0;
  std::size_t column = 0;
  std::size_t value = 0;
};
constexpr Place place(std::size_t tile, std::size_t j, bool motion) {
  if (tile + 1 == tiles_of(motion)) return {.row = j / 4, .column = j % 4, .value = values_of(motion) - 1};
  return {.row = tile % 4, .column = j / 4, .value = (tile / 4 * 4) + (j % 4)};
}

Done record_end(PipelineCache& pipelines, Recorder& recorder, std::string_view name, bool motion,
                std::uint32_t option, std::span<const BufferView> buffers,
                std::span<const VkImageView> stored, std::span<const VkImageView> sampled, std::uintptr_t key,
                std::array<std::uint32_t, 2> size, const TakenWeights& weights, const RifeEndCut& cut) {
  if (cut.outs == 0 || cut.shares == 0 || cut.split < 1 || cut.split > 2 || cut.groups == 0)
    return refuse(RefusalCode::InputMismatch, "fused RIFE: cut of the end of a block");
  const std::string shader = net::matrix_shader(name, cut.form);
  // Constant 2 is the number of tables (rife_fused_flow.glsl), 6 whether the flow adds to its table.
  const std::array constants{
      cut.shares * cut.split * kSubgroup, u32(weights.channels), motion ? option : 0U, cut.outs, cut.split,
      cut.weights_columns ? 1U : 0U,      motion ? 0U : option};
  const PipelineDesc desc{.shader = shader,
                          .constants = std::span(constants).first(motion ? 6 : 7),
                          .buffers = static_cast<std::uint32_t>(buffers.size()),
                          .images = static_cast<std::uint32_t>(stored.size()),
                          .sampled = static_cast<std::uint32_t>(sampled.size()),
                          .linear = motion,
                          .push_bytes = sizeof(size),
                          .spirv = net::spirv::words(shader),
                          .subgroup_size = net::matrix_form_subgroup(cut.form)};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  const std::uint32_t slices =
      (static_cast<std::uint32_t>(tiles_of(motion)) + (cut.shares * cut.outs) - 1) / (cut.shares * cut.outs);
  return recorder.dispatch(**pipeline, buffers, motion ? sampled : stored, detail::bytes_of(size),
                           {cut.groups, slices, 1}, DispatchOrder::AfterPrevious, key);
}

}  // namespace

RifeEndCut rife_end_cut(const net::Target& target, int channels, bool motion) {
  // The registers of a subgroup keep some thirty tiles of weights on an NVIDIA card, eighteen on an RDNA 3:
  // those of a tile of outputs up to 128 channels or 64, half of them beyond.
  const int whole = target.nvidia_tiles ? 128 : 64;
  RifeEndCut cut{.split = channels > whole ? 2U : 1U,
                 .weights_columns = target.weights_columns,
                 .form = net::matrix_form(target)};
  cut.shares = motion ? 5 : 4;
  // A subgroup mostly waits for the memory, so a unit runs all the groups that its registers hold: four when
  // a subgroup keeps at most sixteen tiles of weights, two beyond. On an L4, the end of 32 channels takes 134
  // us with four groups per unit and 259 with 1.6.
  constexpr std::size_t kLight = 16;
  const std::size_t held = 4 * (static_cast<std::size_t>(channels) / kTile) / cut.split;
  const std::uint32_t at_once = (held <= kLight ? 4U : 2U) / cut.split;
  const std::uint32_t slices = (static_cast<std::uint32_t>(tiles_of(motion)) + cut.shares - 1) / cut.shares;
  if (target.compute_units != 0) cut.groups = std::max(1U, target.compute_units * at_once / slices);
  return cut;
}

std::expected<KernelWeights, Refusal> rife_end_weights(const net::ConvTail& tail, bool motion, bool columns) {
  const auto ci = static_cast<std::size_t>(tail.in_channels);
  const auto co = static_cast<std::size_t>(tail.out_channels);
  if (tail.in_channels <= 0 || ci % kTile != 0 || co != values_of(motion) * kPhases ||
      tail.weights.size() != ci * co * 16 || tail.bias.size() != co)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: tail {} → {} outside the ends by matrices", ci, co));
  const std::size_t inputs = ci / kTile;
  const std::size_t tiles = tiles_of(motion);
  // The output of the layer behind a value: two bits of its pixel say which of the four around the corner,
  // the two others which of its phases.
  const auto channel = [](const Place& p) { return (4 * p.value) + (2 * (p.row % 2)) + (p.column % 2); };
  KernelWeights out;
  out.weights.assign(tiles * 4 * inputs * kTile * kTile, 0);
  for (std::size_t t = 0; t < tiles; ++t) {
    for (std::size_t j = 0; j < kTile; ++j) {
      const Place p = place(t, j, motion);
      for (std::size_t feature = 0; feature < 4; ++feature) {
        // Above or below the corner, on its left or on its right.
        const std::size_t ky = (2 * (1 - (feature / 2))) + (p.row / 2);
        const std::size_t kx = (2 * (1 - (feature % 2))) + (p.column / 2);
        for (std::size_t c = 0; c < ci; ++c) {
          const std::size_t in_tile = net::tile_place(c % kTile, j, columns);
          out.weights[((((t * 4) + feature) * inputs + (c / kTile)) * kTile * kTile) + in_tile] =
              kernels::ref::float_to_half(tail.weights[(((((c * co) + channel(p)) * 4) + ky) * 4) + kx]);
        }
      }
    }
  }
  for (std::size_t row = 0; row < kTile; ++row)
    for (std::size_t t = 0; t < tiles; ++t)
      for (std::size_t j = 0; j < kTile; ++j) out.bias.push_back(tail.bias[channel(place(t, j, motion))]);
  return out;
}

Done record_rife_fused_tables_matrix(PipelineCache& pipelines, Recorder& recorder, const BlockTable& table,
                                     const BufferView& feature, const TakenWeights& weights,
                                     const RifeEndCut& cut) {
  const std::array buffers{feature, weights.weights(), weights.bias()};
  return record_end(pipelines, recorder, "rife_fused_tables_matrix", false, table.add ? 1U : 0U, buffers,
                    table.stored, {}, table.key, {u32(table.height / 4), u32(table.width / 4)}, weights, cut);
}

Done record_rife_fused_motion_matrix(PipelineCache& pipelines, Recorder& recorder,
                                     const RifeTextures& textures, const BufferView& feature,
                                     const TakenWeights& weights, const BufferView& flow,
                                     const BufferView& mask, const RifeEndCut& cut) {
  const std::array buffers{feature, weights.weights(), weights.bias(), flow, mask};
  return record_end(pipelines, recorder, "rife_fused_motion_matrix", true, u32(kRifeTables), buffers, {},
                    textures.flows(), textures.key(), {u32(textures.height() / 4), u32(textures.width() / 4)},
                    weights, cut);
}

}  // namespace kirari::gpu::vk
