#include "gpu/vulkan/backend/nets/gmfss/neuflow_motion.h"

#include <cstdint>
#include <tuple>

#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/backend/nets/gmfss/zones.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "onnx/neuflow.h"
#include "onnx/neuflow_pieces.h"

namespace kirari::gpu::vk {
namespace {

constexpr int kCell = onnx::kNeuflowFactor;
constexpr VkDeviceSize kHalf = sizeof(std::uint16_t);
constexpr std::array<std::uint32_t, 1> kConvexFactor{kCell};

struct SizePush {
  std::uint32_t width;
  std::uint32_t height;
};
SizePush cells_of(const GmfssPairSteps& steps) {
  return {.width = static_cast<std::uint32_t>(steps.width / kCell),
          .height = static_cast<std::uint32_t>(steps.height / kCell)};
}

// The channels of a tensor by pixel, filled up to sixteen.
constexpr VkDeviceSize packed(int channels) {
  return static_cast<VkDeviceSize>((channels + 15) / 16) * 16;
}

}  // namespace

// --- Creation ---

std::expected<std::unique_ptr<NeuflowMotion>, Refusal> NeuflowMotion::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, Networks networks, int height,
    int width, bool metric_by_pixel) {
  if (!context.caps().enabled.shader_float16 || !context.caps().enabled.storage_buffer_16bit)
    return refuse(RefusalCode::FeatureUnavailable, "NeuFlow's kernels: float16 compute missing");
  const lower::Graph &coarse = networks.coarse->net().graph(), &refine = networks.refine->net().graph(),
                     &mask = networks.mask->net().graph();
  if (!gmfss_by_pixel(coarse, coarse.outputs[1]) || !gmfss_by_pixel(coarse, coarse.outputs[2]) ||
      !gmfss_by_pixel(refine, refine.inputs[0]) || !gmfss_by_pixel(refine, refine.outputs[0]) ||
      !gmfss_by_pixel(mask, mask.inputs[0]))
    return refuse(RefusalCode::InputMismatch, "GMFSS pair in pieces: NeuFlow's tensors in planes");
  std::unique_ptr<NeuflowMotion> motion(new NeuflowMotion(std::move(networks), height, width));
  motion->steps_.metric_by_pixel = metric_by_pixel;
  auto work = Buffer::create(context, memory, motion->lay_out(VK_NULL_HANDLE), MemoryUse::Device);
  if (!work) return std::unexpected(std::move(work.error()));
  motion->lay_out(work->handle());
  motion->work_.emplace(std::move(*work));

  const auto look_up = [&](bool first) {
    return gmfss_recording(context, memory,
                           [&](Recorder& r) { return motion->record_look_up(r, pipelines, first); });
  };
  const auto mask_input = [&] {
    return gmfss_recording(context, memory,
                           [&](Recorder& r) { return motion->record_mask_input(r, pipelines); });
  };
  // The first pair would ask the driver for the pipelines one after the other.
  pipelines.rehearse([&] {
    std::ignore = look_up(true);
    std::ignore = look_up(false);
    std::ignore = mask_input();
  });
  const auto keep = [](std::unique_ptr<Recording>& to, auto recording) -> Done {
    if (!recording) return std::unexpected(std::move(recording.error()));
    to = std::move(*recording);
    return {};
  };
  if (auto ok = keep(motion->first_look_up_, look_up(true)); !ok) return std::unexpected(ok.error());
  if (auto ok = keep(motion->look_up_, look_up(false)); !ok) return std::unexpected(ok.error());
  if (auto ok = keep(motion->mask_input_, mask_input()); !ok) return std::unexpected(ok.error());
  return motion;
}

VkDeviceSize NeuflowMotion::lay_out(VkBuffer buffer) {
  const auto cells =
      static_cast<VkDeviceSize>(steps_.height / kCell) * static_cast<VkDeviceSize>(steps_.width / kCell);
  const VkDeviceSize fusion = cells * kCell * kCell;
  const VkDeviceSize values = 2 * cells * kHalf;  // of a channel, for both images or both directions
  ZoneLayout zones(buffer);
  zones.region([&](ZoneLayout::Next& zone) {
    zones_.images = {zone(values / 4 * onnx::kNeuflowTokens), zone(values * onnx::kNeuflowTokens),
                     zone(values * onnx::kNeuflowFeatures)};
    zones_.flow = zone(values * 4);
  });
  zones.region(
      [&](ZoneLayout::Next& zone) {
        zones_.start = zone(values * 4);
        zones_.features = zone(values * onnx::kNeuflowFeatures);
        zones_.context = zone(values * onnx::kNeuflowContext);
        zones_.moving = zone(values * packed(onnx::kNeuflowRefineInputs));
        zones_.last = zone(values * packed(onnx::kNeuflowContext + 2));
      },
      [&](ZoneLayout::Next& zone) { zones_.mask = zone(values * 9 * kCell * kCell); });
  zones.region(
      [&](ZoneLayout::Next& zone) { zones_.mask_input = zone(values * packed(onnx::kNeuflowFeatures + 2)); },
      [&](ZoneLayout::Next& zone) {
        steps_.fine = zone(2 * fusion * 2 * sizeof(float));
        steps_.metric_input = zone(fusion * (steps_.metric_by_pixel ? 16U : 14U) * kHalf);
        steps_.metric = zone(2 * fusion * kHalf);
      });
  return zones.bytes();
}

// --- Recordings ---

Done NeuflowMotion::record_look_up(Recorder& recorder, PipelineCache& pipelines, bool first) const {
  const SizePush size = cells_of(steps_);
  gmflow::Chain chain(recorder, pipelines);
  chain.run(
      "neuflow_look_up", gmflow::flag(first),
      std::array{zones_.features, zones_.context, zones_.start, zones_.last, zones_.flow, zones_.moving},
      size, {detail::groups_for(size.width, 8), detail::groups_for(size.height, 4), 2});
  return chain.done();
}

Done NeuflowMotion::record_mask_input(Recorder& recorder, PipelineCache& pipelines) const {
  const SizePush size = cells_of(steps_);
  const std::uint32_t plane = size.width * size.height;
  gmflow::Chain chain(recorder, pipelines);
  chain.run("neuflow_mask_input", std::array{zones_.last, zones_.images[2], zones_.flow, zones_.mask_input},
            plane, {detail::groups_for(plane, 64), 2, 1});
  return chain.done();
}

Done NeuflowMotion::record_handover(Recorder& recorder) const {
  for (const BufferView& both : zones_.images)
    if (auto ok = recorder.copy(gmfss_image_of(both, 1), gmfss_image_of(both, 0)); !ok) return ok;
  return {};
}

Done NeuflowMotion::record_motion(Recorder& recorder, PipelineCache& pipelines,
                                  const GmfssPairTensors& tensors) const {
  const SizePush size = cells_of(steps_);
  gmflow::Chain chain(recorder, pipelines);
  chain.run("gmflow_convex", kConvexFactor, std::array{zones_.mask, zones_.flow, steps_.fine}, size,
            {detail::groups_for(size.width, 8), detail::groups_for(size.height, 8), 2});
  if (!chain.done()) return chain.done();
  return steps_.record_motions(recorder, pipelines, tensors);
}

// --- Passes ---

Done NeuflowMotion::encode(BackendQueue& queue, const BufferView& half, std::size_t side) {
  const auto& [sixteenth, eighth, upsampling] = zones_.images;
  return gmfss_submit(queue, *networks_.backbone, std::array{half},
                      std::array{gmfss_image_of(sixteenth, side), gmfss_image_of(eighth, side),
                                 gmfss_image_of(upsampling, side)});
}

Done NeuflowMotion::estimate(BackendQueue& queue, StageClock* clock) {
  const StageClock::Scope timed(clock, "GMFSS pair, NeuFlow");
  if (auto ok = gmfss_submit(queue, *networks_.coarse, std::array{zones_.images[0], zones_.images[1]},
                             std::array{zones_.start, zones_.features, zones_.context});
      !ok)
    return ok;
  for (int i = 0; i < onnx::kNeuflowIterations; ++i) {
    if (auto ok = queue.submit(i == 0 ? *first_look_up_ : *look_up_); !ok) return ok;
    if (auto ok = gmfss_submit(queue, *networks_.refine, std::array{zones_.moving}, std::array{zones_.last});
        !ok)
      return ok;
  }
  if (auto ok = queue.submit(*mask_input_); !ok) return ok;
  return gmfss_submit(queue, *networks_.mask, std::array{zones_.mask_input}, std::array{zones_.mask});
}

}  // namespace kirari::gpu::vk
