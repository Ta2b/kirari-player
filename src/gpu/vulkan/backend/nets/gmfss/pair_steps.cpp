#include "gpu/vulkan/backend/nets/gmfss/pair_steps.h"

#include <cstdint>

#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"

namespace kirari::gpu::vk {
namespace {

struct SizePush {
  std::uint32_t width;
  std::uint32_t height;
};
struct LevelPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t side;
  std::uint32_t reduced;
};

// Records a kernel for each side and each level: from a zone to a motion.
void run_levels(gmflow::Chain& chain, std::string_view shader, const GmfssPairSteps& steps,
                const BufferView& from, const GmfssPairTensors& tensors) {
  for (std::uint32_t side = 0; side < 2; ++side) {
    for (std::uint32_t level = 0; level < kernels::kGmfssLevels; ++level) {
      const LevelPush push{.width = static_cast<std::uint32_t>(steps.width) >> level,
                           .height = static_cast<std::uint32_t>(steps.height) >> level,
                           .side = side,
                           .reduced = 1U << level};
      chain.run(shader, std::array{from, tensors.motions[side][level]}, push,
                {detail::groups_for(push.width), detail::groups_for(push.height), 1});
    }
  }
}

}  // namespace

Done GmfssPairSteps::record_motions(Recorder& recorder, PipelineCache& pipelines,
                                    const GmfssPairTensors& tensors) const {
  gmflow::Chain chain(recorder, pipelines);
  run_levels(chain, "gmfss_pair_flow", *this, fine, tensors);
  const SizePush size{.width = static_cast<std::uint32_t>(width),
                      .height = static_cast<std::uint32_t>(height)};
  chain.run("gmfss_pair_metric_input", gmflow::flag(metric_by_pixel),
            std::array{tensors.halves[0], tensors.halves[1], fine, metric_input}, size,
            {detail::groups_for(size.width), detail::groups_for(size.height), 1});
  return chain.done();
}

Done GmfssPairSteps::record_metric(Recorder& recorder, PipelineCache& pipelines,
                                   const GmfssPairTensors& tensors) const {
  gmflow::Chain chain(recorder, pipelines);
  run_levels(chain, "gmfss_pair_metric", *this, metric, tensors);
  return chain.done();
}

}  // namespace kirari::gpu::vk
