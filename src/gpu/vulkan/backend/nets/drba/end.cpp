#include "gpu/vulkan/backend/nets/drba/end.h"

#include <array>
#include <cstdint>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::vk {
namespace {

constexpr int kReduce = kernels::drba_fused_reduce(kernels::kDrbaFusedBlocks - 1);

struct SizePush {
  std::uint32_t height, width;
};
SizePush size_push(int height, int width) {
  return {static_cast<std::uint32_t>(height), static_cast<std::uint32_t>(width)};
}

std::array<std::uint32_t, 1> constants_of(const DrbaFound& found) {
  return {found.phases ? 1U : 0U};
}

}  // namespace

Done record_drba_fused_found_matrix(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                    const BufferView& feature, const TakenWeights& tail,
                                    const DrbaFound& found, const RifeEndCut& cut) {
  const std::array written{found.flows, found.masks};
  return record_rife_end(pipelines, recorder,
                         {.shader = "drba_fused_found_matrix",
                          .motion = true,
                          .written = written,
                          .images = {},
                          .height = height / kReduce,
                          .width = width / kReduce},
                         feature, tail, cut);
}

Done record_drba_fused_motion(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                              const DrbaFound& found, const BufferView& flow, const BufferView& mask) {
  const SizePush push = size_push(height, width);
  // Squares of 4 × 4 pixels between two rows of points: half a square above the first row of the image.
  constexpr std::uint32_t kAcross = 4 * 16, kDown = 4 * 4;
  return detail::run(
      pipelines, recorder, "drba_fused_motion", Precision::F32, constants_of(found),
      std::array{found.flows, found.masks, flow, mask}, {}, detail::bytes_of(push),
      {detail::groups_for(push.width, kAcross), detail::groups_for(push.height + kReduce, kDown), 1});
}

Done record_drba_fused_image(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                             const DrbaFound& found, const BufferView& pair01, const BufferView& pair12,
                             const BufferView& image) {
  const SizePush push = size_push(height, width);
  return detail::run(pipelines, recorder, "drba_fused_finish", Precision::F16, constants_of(found),
                     std::array{found.flows, found.masks, pair01, pair12, image}, {}, detail::bytes_of(push),
                     {detail::groups_for(push.width), detail::groups_for(push.height), 1});
}

}  // namespace kirari::gpu::vk
