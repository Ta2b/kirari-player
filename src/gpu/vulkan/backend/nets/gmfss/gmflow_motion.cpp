#include "gpu/vulkan/backend/nets/gmfss/gmflow_motion.h"

#include <algorithm>
#include <tuple>

#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {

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

Done GmflowMotion::estimate(BackendQueue& queue) {
  for (const std::unique_ptr<Recording>& part : parts_)
    if (auto ok = queue.submit(*part); !ok) return ok;
  return gmfss_submit(queue, *networks_.mask, std::array{chosen_.flow->mask_input()},
                      std::array{chosen_.flow->mask()});
}

}  // namespace kirari::gpu::vk
