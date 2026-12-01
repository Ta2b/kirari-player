#include "native_context.h"

#include <array>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

#include <spdlog/sinks/stdout_sinks.h>

#include "core/log.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::bake::join {
namespace {
namespace vk = gpu::vk;
template <class T>
T checked(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  return std::move(*value);
}
void checked(vk::Done value) {
  if (!value) throw std::runtime_error(value.error().detail);
}
vk::TimelinePoint native(Point value) {
  return {reinterpret_cast<VkSemaphore>(value.semaphore), value.value};
}
std::vector<vk::TimelinePoint> native(std::span<const Point> values) {
  std::vector<vk::TimelinePoint> result;
  result.reserve(values.size());
  for (const auto& value : values) result.push_back(native(value));
  return result;
}
}  // namespace

struct NativeContext::State {
  std::unique_ptr<vk::VkContext> owner;
  std::mutex mutex;
  std::uint32_t locks = 0;
  std::uint32_t unlocks = 0;
  std::unique_ptr<vk::VkContext> shared;
  std::unique_ptr<vk::MemoryAllocator> memory;
  std::optional<vk::Buffer> readback;
  std::vector<vk::TimelineSemaphore> timelines;
  std::vector<std::unique_ptr<vk::Recording>> recordings;
  GpuDevice render;

  static void lock(void* user, std::uint32_t family, std::uint32_t index) {
    auto& p = *static_cast<State*>(user);
    if (family != p.owner->queue_family() || index != p.owner->queue_index()) std::terminate();
    p.mutex.lock();
    ++p.locks;
  }
  static void unlock(void* user, std::uint32_t family, std::uint32_t index) {
    auto& p = *static_cast<State*>(user);
    if (family != p.owner->queue_family() || index != p.owner->queue_index()) std::terminate();
    ++p.unlocks;
    p.mutex.unlock();
  }
};

NativeContext::NativeContext() : state_(std::make_unique<State>()) {
  install_module_log_sinks({std::make_shared<spdlog::sinks::stderr_sink_mt>()}, spdlog::level::info);
  vk::CreateOptions options;
  options.device = DeviceUuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                              0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  auto& s = *state_;
  s.owner = checked(vk::VkContext::create(options));
  auto& o = *s.owner;
  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  v12.timelineSemaphore = o.caps().enabled.timeline_semaphore;
  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12};
  vk::AdoptedDevice adopted;
  adopted.get_instance_proc_addr = o.get_instance_proc_addr();
  adopted.instance = o.instance();
  adopted.physical_device = o.physical_device();
  adopted.device = o.device();
  adopted.api_version = o.caps().api_version;
  adopted.queue_family = o.queue_family();
  adopted.queue_index = o.queue_index();
  adopted.features = &features;
  adopted.lock_queue = [&s, &o] { State::lock(&s, o.queue_family(), o.queue_index()); };
  adopted.unlock_queue = [&s, &o] { State::unlock(&s, o.queue_family(), o.queue_index()); };
  s.shared = checked(vk::VkContext::adopt(std::move(adopted)));
  s.memory = checked(vk::MemoryAllocator::create(*s.shared));

  auto& render = s.render;
  render.pci_vendor = o.caps().vendor_id;
  render.pci_device = o.caps().device_id;
  render.name = o.caps().device_name;
  render.uuid = o.caps().uuid;
  auto& native = render.vulkan.emplace();
  native.instance = o.instance();
  native.physical_device = o.physical_device();
  native.device = o.device();
  native.get_instance_proc_addr = reinterpret_cast<VoidFunction>(o.get_instance_proc_addr());
  native.api_version = o.caps().api_version;
  native.compute = {o.queue_family(), o.queue_index()};
  native.families.push_back({native.compute.family, native.compute.index + 1, queue_flags::kCompute, 0});
  native.queue_context = &s;
  native.lock_queue = State::lock;
  native.unlock_queue = State::unlock;
}

NativeContext::~NativeContext() = default;
const GpuDevice& NativeContext::render() const {
  return state_->render;
}

std::uintptr_t NativeContext::timeline() {
  auto& s = *state_;
  s.timelines.emplace_back(checked(vk::TimelineSemaphore::create(*s.shared)));
  return reinterpret_cast<std::uintptr_t>(s.timelines.back().handle());
}

std::uint64_t NativeContext::counter(Point point) const {
  auto& context = *state_->shared;
  std::uint64_t value = 0;
  if (context.fn().vkGetSemaphoreCounterValue(context.device(), native(point).semaphore, &value) !=
      VK_SUCCESS)
    throw std::runtime_error("compteur timeline inaccessible");
  return value;
}

void NativeContext::signal(Point point) {
  auto& context = *state_->shared;
  const VkSemaphoreSignalInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, native(point).semaphore,
                                   point.value};
  if (context.fn().vkSignalSemaphore(context.device(), &info) != VK_SUCCESS)
    throw std::runtime_error("signal hôte impossible");
}

bool NativeContext::wait_for(Point point, std::uint64_t timeout_ns) const {
  auto& context = *state_->shared;
  const auto semaphore = native(point).semaphore;
  const VkSemaphoreWaitInfo info{
      VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &semaphore, &point.value};
  const auto result = context.fn().vkWaitSemaphores(context.device(), &info, timeout_ns);
  if (result != VK_SUCCESS && result != VK_TIMEOUT) throw std::runtime_error("attente timeline en erreur");
  return result == VK_SUCCESS;
}

void NativeContext::join(std::span<const Point> waits, std::span<const Point> signals) {
  auto& context = *state_->shared;
  checked(context.enqueue_join(native(waits), native(signals), 0));
  checked(context.flush());
}

BufferRange NativeContext::test_output(std::size_t bytes) {
  auto& s = *state_;
  if (s.readback) throw std::runtime_error("lecture de contrôle déjà allouée");
  s.readback.emplace(checked(vk::Buffer::create(*s.shared, *s.memory, bytes, vk::MemoryUse::Readback)));
  return {reinterpret_cast<std::uintptr_t>(s.readback->handle()), 0, bytes};
}

void NativeContext::copy(BufferRange source, BufferRange destination, std::span<const Point> waits,
                         std::span<const Point> signals) {
  if (!source.buffer || !destination.buffer || source.bytes == 0 || source.bytes != destination.bytes ||
      (source.offset | destination.offset | source.bytes) % 4 != 0 ||
      (source.buffer == destination.buffer &&
       (source.offset <= destination.offset ? destination.offset - source.offset < source.bytes
                                            : source.offset - destination.offset < destination.bytes)))
    throw std::runtime_error("vues incompatibles pour la copie de slot");
  auto& s = *state_;
  auto recorder = checked(vk::Recorder::begin(*s.shared, *s.memory));
  checked(recorder.commands([&](VkCommandBuffer cmd) {
    const VkBufferCopy region{source.offset, destination.offset, source.bytes};
    s.shared->fn().vkCmdCopyBuffer(cmd, reinterpret_cast<VkBuffer>(source.buffer),
                                   reinterpret_cast<VkBuffer>(destination.buffer), 1, &region);
  }));
  auto& recording = s.recordings.emplace_back(checked(recorder.finish()));
  checked(s.shared->submit(*recording, native(waits), native(signals)));
}

std::span<const std::byte> NativeContext::mapped() const {
  return {state_->readback->mapped(), static_cast<std::size_t>(state_->readback->size())};
}

bool NativeContext::drain() {
  return state_->shared->settle();
}

std::uint32_t NativeContext::submission_locks() const {
  const auto& s = *state_;
  if (s.locks != s.unlocks) throw std::runtime_error("verrou de file déséquilibré");
  return s.locks;
}

void NativeContext::check_queue_after_ncnn(std::uint32_t submissions) {
  auto& s = *state_;
  if (submission_locks() < submissions) throw std::runtime_error("verrou de file non partagé");
  checked(s.shared->run_once([](VkCommandBuffer) {}));
}

}  // namespace kirari::bake::join
