#include "gpu/vulkan/backend/nets/gmfss/gmflow_motion.h"

#include <algorithm>
#include <array>
#include <string_view>
#include <tuple>

#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {
namespace {

// The parts of GmfssFlow::record_flow in the GPU profile.
constexpr std::array<std::string_view, GmfssFlow::kFlowParts> kPartStages{
    "GMFSS pair, GMFlow at an eighth", "GMFSS pair, GMFlow at a quarter 1",
    "GMFSS pair, GMFlow at a quarter 2", "GMFSS pair, GMFlow at a quarter 3"};

}  // namespace

std::expected<std::unique_ptr<GmflowMotion>, Refusal> GmflowMotion::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DeviceProfile& profile,
    Networks networks, const GmflowNet& net, int height, int width, bool metric_by_pixel) {
  if (!gmfss_all_by_pixel(networks.backbone->net().graph()))
    return refuse(RefusalCode::InputMismatch, "GMFSS pair in pieces: features written in planes");
  const lower::Graph& mask = networks.mask->net().graph();
  auto chosen = choose_flow(context, memory, pipelines, profile, net, height, width,
                            {.mask = gmfss_by_pixel(mask, mask.inputs[0]), .metric = metric_by_pixel});
  if (!chosen) return std::unexpected(std::move(chosen.error()));
  std::unique_ptr<GmflowMotion> motion(new GmflowMotion(std::move(networks), std::move(*chosen)));
  const auto part_of = [&](std::size_t part) {
    return gmfss_recording(
        context, memory, [&](Recorder& r) { return motion->chosen_.flow->record_flow(r, pipelines, part); });
  };
  // The first pair would ask the driver for the pipelines one after the other.
  pipelines.rehearse([&] {
    for (std::size_t part = 0; part < motion->parts_.size(); ++part) std::ignore = part_of(part);
  });
  for (std::size_t part = 0; part < motion->parts_.size(); ++part) {
    auto recording = part_of(part);
    if (!recording) return std::unexpected(std::move(recording.error()));
    motion->parts_[part] = std::move(*recording);
  }
  return motion;
}

Done GmflowMotion::encode(BackendQueue& queue, const BufferView& /*half*/, std::size_t side) {
  const GmfssFlow& flow = *chosen_.flow;
  return gmfss_submit(queue, *networks_.backbone, std::array{flow.normalized()},
                      std::array{gmfss_image_of(flow.features_quarter(), side),
                                 gmfss_image_of(flow.features_eighth(), side)});
}

Done GmflowMotion::estimate(BackendQueue& queue, StageClock* clock) {
  for (std::size_t part = 0; part < parts_.size(); ++part) {
    const StageClock::Scope timed(clock, kPartStages[part]);
    if (auto ok = queue.submit(*parts_[part]); !ok) return ok;
  }
  const StageClock::Scope timed(clock, "GMFSS pair, mask");
  return gmfss_submit(queue, *networks_.mask, std::array{chosen_.flow->mask_input()},
                      std::array{chosen_.flow->mask()});
}

}  // namespace kirari::gpu::vk
