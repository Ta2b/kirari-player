// The kernels that GmfssFlow plays on a card. Those on matrix units count on what Vulkan does not promise:
// how the driver spreads a matrix over the lanes (device/matrix_lanes.h, MatrixColumns), and that the
// subgroups of a group advance side by side. They are kept if the card has just made with them, on small
// images, what the kernels of every card make.
#pragma once

#include <array>
#include <expected>
#include <memory>
#include <string>
#include <tuple>

#include "core/types.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_steps.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"

namespace kirari::gpu::vk {

struct ChosenFlow {
  std::unique_ptr<GmfssFlow> flow;
  std::string kernels;  // for the log: which ones, and why
};
// Refused: those of GmfssFlow::create with the kernels of every card.
std::expected<ChosenFlow, Refusal> choose_flow(VkContext& context, MemoryAllocator& memory,
                                               PipelineCache& pipelines, const DeviceProfile& profile,
                                               const GmflowNet& net, int height, int width,
                                               GmfssFlow::ByPixel by_pixel);

// What both make, on images much smaller than a film's: the energy of what the kernels of every card leave
// over that of the gap, in dB; −∞ for a value that is not finite. Refused: those of either and of their run.
struct Agreement {
  std::array<double, std::tuple_size_v<GmflowScales>> tokens{};  // that the blocks of each scale leave
  double flow = 0.0;                                             // of the matching at an eighth
  double near = 0.0;                                             // of the one near each token
};
std::expected<Agreement, Refusal> matrix_units_agree(VkContext& context, MemoryAllocator& memory,
                                                     PipelineCache& pipelines, const DeviceProfile& profile,
                                                     const GmflowNet& net);

}  // namespace kirari::gpu::vk
