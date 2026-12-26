#include "gpu/vulkan/backend/nets/gmfss/ifnet_kernels.h"

#include <algorithm>
#include <format>
#include <numeric>
#include <vector>

#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/nets/launch.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"

namespace kirari::gpu::vk {
namespace {

using detail::groups_for;
using kernels::gmfss_ifnet_reduce;

constexpr std::uint32_t kPixels = 32;  // of a row, in a group whose invocations take two

constexpr std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

// The size of the input of a block, height then width.
std::array<std::uint32_t, 2> size_of(const IfnetTextures& textures, int block) {
  const int reduce = gmfss_ifnet_reduce(block);
  return {u32(textures.height() / reduce), u32(textures.width() / reduce)};
}

}  // namespace

// --- What the kernels sample ---

std::expected<IfnetTextures, Refusal> IfnetTextures::create(VkContext& context, MemoryAllocator& memory,
                                                            int height, int width) {
  if (height <= 0 || width <= 0 || height % 32 != 0 || width % 32 != 0)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("GMFSS's IFNet: images of {}×{}, multiples of 32 expected", width, height));
  constexpr VkFormat kHalves = VK_FORMAT_R16G16B16A16_SFLOAT;
  const ImageSpec whole{.width = u32(width), .height = u32(height), .sampled = kHalves, .stored = kHalves};
  std::vector<ImageSpec> specs(kImages, whole);
  const auto add = [&](VkFormat sampled, VkFormat stored) {
    for (int block = 0; block < kernels::kGmfssIfnetBlocks; ++block)
      specs.push_back({.width = u32(width / gmfss_ifnet_reduce(block)),
                       .height = u32(height / gmfss_ifnet_reduce(block)),
                       .sampled = sampled,
                       .stored = stored});
  };
  add(kHalves, kHalves);
  add(VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32_UINT);
  auto set = ImageSet::create(context, memory, specs);
  if (!set) return std::unexpected(set.error());
  return IfnetTextures(std::move(*set), height, width);
}

std::array<VkImageView, IfnetTextures::kImages> IfnetTextures::stored_images() const {
  return {set_.views(0).stored, set_.views(1).stored};
}

std::array<VkImageView, 2> IfnetTextures::stored_found(int block) const {
  const std::size_t flows = kImages + static_cast<std::size_t>(block);
  return {set_.views(flows).stored, set_.views(flows + kBlocks).stored};
}

std::array<VkImageView, IfnetTextures::kImages + (2 * (IfnetTextures::kBlocks - 1))>
IfnetTextures::before_last() const {
  std::array<VkImageView, kImages + (2 * (kBlocks - 1))> views{};
  std::size_t at = 0;
  for (std::size_t i = 0; i < kImages; ++i) views[at++] = set_.views(i).sampled;
  for (std::size_t kind = 0; kind < 2; ++kind)
    for (std::size_t block = 0; block + 1 < kBlocks; ++block)
      views[at++] = set_.views(kImages + (kind * kBlocks) + block).sampled;
  return views;
}

std::array<VkImageView, IfnetTextures::kImages + (2 * IfnetTextures::kBlocks)> IfnetTextures::all() const {
  std::array<VkImageView, kImages + (2 * kBlocks)> views{};
  auto at = std::ranges::copy(before_last(), views.begin()).out;
  *at++ = set_.views(kImages + kBlocks - 1).sampled;
  *at = set_.views(kImages + (2 * kBlocks) - 1).sampled;
  return views;
}

Done record_ifnet_texels(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                         const BufferView& a, const BufferView& b) {
  const std::array push{u32(textures.height()), u32(textures.width())};
  const auto stored = textures.stored_images();
  return detail::run_textured(
      pipelines, recorder, "gmfss_ifnet_texels", Precision::F32, {}, std::array{a, b},
      {.key = textures.key(), .stored = stored, .sampled = {}}, detail::bytes_of(push),
      {groups_for(push[1], kPixels), groups_for(push[0]), u32(IfnetTextures::kImages)});
}

// --- The input of a block ---

Done record_ifnet_entry(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                        int block, const BufferView& time, const BufferView& x, bool by_pixel) {
  const std::array constants{by_pixel ? 1U : 0U, u32(gmfss_ifnet_reduce(block)), u32(block)};
  const auto push = size_of(textures, block);
  const auto sampled = textures.before_last();
  return detail::run_textured(pipelines, recorder, "gmfss_ifnet_entry", Precision::F32, constants,
                              std::array{time, x}, {.key = textures.key(), .stored = {}, .sampled = sampled},
                              detail::bytes_of(push), {groups_for(push[1]), groups_for(push[0]), 1});
}

EntryCut ifnet_entry_cut(const net::Target& target, int block, int channels) {
  return entry_cut(target, kernels::gmfss_ifnet_inputs(block), channels);
}

std::expected<KernelWeights, Refusal> ifnet_entry_weights(const net::ConvHead& head, bool columns) {
  // The kernel has the inputs in their order.
  std::vector<std::size_t> places(static_cast<std::size_t>(std::max(head.in_channels, 0)));
  std::iota(places.begin(), places.end(), std::size_t{0});
  return entry_weights(head, places, columns);
}

Done record_ifnet_entry_matrix(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                               int block, const BufferView& time, const TakenWeights& weights,
                               const BufferView& head, const EntryCut& cut) {
  if (cut.shares == 0 || u32(weights.channels) % (cut.shares * 16) != 0)
    return refuse(RefusalCode::InputMismatch, std::format("GMFSS's IFNet: entry of block {} refused", block));
  const std::string shader = net::matrix_shader("gmfss_ifnet_entry_matrix", cut.form);
  const std::array constants{cut.lanes(), u32(gmfss_ifnet_reduce(block)), u32(block), u32(weights.channels),
                             cut.shares,  cut.weights_columns ? 1U : 0U};
  const auto push = size_of(textures, block);
  const std::array buffers{time, head, weights.weights(), weights.bias()};
  const auto sampled = textures.before_last();
  return record_launch(pipelines, recorder,
                       {.shader = shader,
                        .constants = constants,
                        .buffers = buffers,
                        .images = {.key = textures.key(), .stored = {}, .sampled = sampled},
                        .push = detail::bytes_of(push),
                        .groups = {cut.groups, 1, 1},
                        .subgroup_size = net::matrix_form_subgroup(cut.form)});
}

// --- What a block found ---

Done record_ifnet_found(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                        int block, const BufferView& y) {
  const auto push = size_of(textures, block);
  const auto stored = textures.stored_found(block);
  return detail::run_textured(pipelines, recorder, "gmfss_ifnet_tables", Precision::F32, {}, std::array{y},
                              {.key = textures.key(), .stored = stored, .sampled = {}},
                              detail::bytes_of(push), {groups_for(push[1]), groups_for(push[0]), 1});
}

Done record_ifnet_found_matrix(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                               int block, const BufferView& feature, const TakenWeights& weights,
                               const RifeEndCut& cut) {
  const auto stored = textures.stored_found(block);
  const int reduce = gmfss_ifnet_reduce(block);
  return record_rife_end(pipelines, recorder,
                         {.shader = "gmfss_ifnet_tables_matrix",
                          .motion = true,
                          .written = {},
                          .images = {.key = textures.key(), .stored = stored, .sampled = {}},
                          .height = textures.height() / reduce,
                          .width = textures.width() / reduce},
                         feature, weights, cut);
}

Done record_ifnet_found_held(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                             int block, const BufferView& feature, const TakenWeights& weights,
                             const RifeHeldEndCut& cut) {
  const std::uint32_t lanes = u32(weights.channels);
  const std::array constants{lanes / 32, lanes};
  const auto [height, width] = size_of(textures, block);
  const std::array push{height / 4, width / 4};
  const std::array buffers{feature, weights.weights(), weights.bias()};
  const auto stored = textures.stored_found(block);
  return record_launch(pipelines, recorder,
                       {.shader = "gmfss_ifnet_tables_held",
                        .constants = constants,
                        .buffers = buffers,
                        .images = {.key = textures.key(), .stored = stored, .sampled = {}},
                        .push = detail::bytes_of(push),
                        .groups = {cut.fives, 1, 1}});
}

// --- The image ---

Done record_ifnet_image(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                        const BufferView& image) {
  // The tables of the blocks before the last one (constant 2, rife_fused_flow.glsl).
  constexpr std::array<std::uint32_t, 3> kConstants{0, 0, kernels::kGmfssIfnetBlocks - 1};
  const std::array push{u32(textures.height()), u32(textures.width())};
  const auto sampled = textures.all();
  return detail::run_textured(pipelines, recorder, "gmfss_ifnet_image", Precision::F32, kConstants,
                              std::array{image}, {.key = textures.key(), .stored = {}, .sampled = sampled},
                              detail::bytes_of(push), {groups_for(push[1], kPixels), groups_for(push[0]), 1});
}

}  // namespace kirari::gpu::vk
