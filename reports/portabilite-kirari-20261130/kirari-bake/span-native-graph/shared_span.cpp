#include "shared_span.h"

#include <algorithm>
#include <array>
#include <chrono>

#include "graph_recording.h"
#include "shared_contract.h"

namespace kirari::bake::span_native {
namespace {
namespace vk = gpu::vk;
using detail::checked;
using detail::require;

std::unique_ptr<vk::VkContext> adopt(const GpuDevice& render) {
  require(render.vulkan.has_value(), "le lecteur ne fournit pas de VkDevice");
  const auto& gpu = *render.vulkan;
  require(gpu.instance && gpu.physical_device && gpu.device && gpu.get_instance_proc_addr &&
              gpu.enabled_features &&
              static_cast<bool>(gpu.lock_queue) == static_cast<bool>(gpu.unlock_queue),
          "appareil Vulkan incomplet ou verrou de file asymétrique");
  vk::AdoptedDevice adopted;
  adopted.get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(gpu.get_instance_proc_addr);
  adopted.instance = static_cast<VkInstance>(gpu.instance);
  adopted.physical_device = static_cast<VkPhysicalDevice>(gpu.physical_device);
  adopted.device = static_cast<VkDevice>(gpu.device);
  adopted.api_version = gpu.api_version;
  adopted.queue_family = gpu.compute.family;
  adopted.queue_index = gpu.compute.index;
  adopted.features = static_cast<const VkPhysicalDeviceFeatures2*>(gpu.enabled_features);
  adopted.extensions = gpu.device_extensions;
  if (gpu.lock_queue) {
    const auto family = gpu.compute.family, index = gpu.compute.index;
    const auto ctx = gpu.queue_context;
    adopted.lock_queue = [lock = gpu.lock_queue, ctx, family, index] { lock(ctx, family, index); };
    adopted.unlock_queue = [unlock = gpu.unlock_queue, ctx, family, index] { unlock(ctx, family, index); };
  }
  auto context = checked(vk::VkContext::adopt(std::move(adopted)));
  require(context->caps().uuid == render.uuid && context->caps().enabled.storage_buffer_16bit,
          "identité du lecteur ou stockage FP16 non confirmé");
  return context;
}

detail::Plan captured_plan(const std::filesystem::path& package) {
  auto plan = detail::load_plan(package / "captured/graph.txt");
  require(plan.width == 960 && plan.height == 540 && plan.band == 128 && plan.calls.size() == 126,
          "recette SPAN Balanced 1080p capturée attendue");
  detail::preflight_assets(package);
  return plan;
}

vk::TimelinePoint native(Point point) {
  return {reinterpret_cast<VkSemaphore>(point.semaphore), point.value};
}
}  // namespace

struct SharedSpan::State {
  State(const std::filesystem::path& package, const GpuDevice& render)
      : plan(captured_plan(package)), context(adopt(render)), graph(package, plan, *context) {}
  detail::Plan plan;
  std::unique_ptr<vk::VkContext> context;
  detail::Graph graph;
};

struct SpanPass::State {
  std::shared_ptr<SharedSpan::State> shared;
  std::unique_ptr<vk::Recording> recording;
};

SharedSpan::SharedSpan(const std::filesystem::path& package, const GpuDevice& render)
    : state_(std::make_shared<State>(package, render)) {}

SharedSpan::~SharedSpan() = default;

std::unique_ptr<SpanPass> SharedSpan::bind(BufferRange rgb_in, BufferRange rgb_out) {
  const auto& caps = state_->context->caps();
  const auto alignment = std::max<VkDeviceSize>(4, caps.min_storage_buffer_alignment);
  require(detail::valid_io(rgb_in, rgb_out, alignment),
          "vues RGB denses, alignées et non superposées requises");
  const vk::BufferView input{reinterpret_cast<VkBuffer>(rgb_in.buffer), rgb_in.offset, kRgbInputBytes};
  const vk::BufferView output{reinterpret_cast<VkBuffer>(rgb_out.buffer), rgb_out.offset, kRgbOutputBytes};
  auto recording = state_->graph.record(input, output);
  return std::unique_ptr<SpanPass>(
      new SpanPass(std::make_unique<SpanPass::State>(state_, std::move(recording))));
}

SpanPass::SpanPass(std::unique_ptr<State> state) : state_(std::move(state)) {}

SpanPass::~SpanPass() = default;

void SpanPass::submit(Point ready, Point done) {
  require(detail::valid_points(ready, done), "points timeline Vulkan invalides");
  const std::array wait{native(ready)}, signal{native(done)};
  checked(state_->shared->context->submit(*state_->recording, wait, signal));
}

bool SpanPass::drain() {
  return state_->shared->context->settle(state_->recording->last_run());
}

}  // namespace kirari::bake::span_native
