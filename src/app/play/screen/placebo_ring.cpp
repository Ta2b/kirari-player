// PlaceboScreen's ring: RGBA16 (or RGB10A2) textures exported to CUDA (descriptors, HANDLE under Windows),
// slots moved to the GENERAL layout through VK_QUEUE_FAMILY_EXTERNAL (core/ring.h: kRingLayout).
#include <algorithm>
#include <format>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/screen/placebo_impl.h"
#include "app/play/screen/semaphore_wait.h"
#include "core/log.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace kirari::app::play {
namespace {

// --- Handles, handover and format ---

constexpr VkImageLayout kLayout = VK_IMAGE_LAYOUT_GENERAL;

// The handles the CUDA backend imports: descriptors under Linux, NT HANDLE under Windows.
#ifdef _WIN32
constexpr HandleKind kExportKind = HandleKind::OpaqueWin32;
std::uintptr_t raw_handle(const pl_handle& handle) {
  return reinterpret_cast<std::uintptr_t>(handle.handle);
}
void close_handle(std::uintptr_t handle) {
  CloseHandle(reinterpret_cast<HANDLE>(handle));
}
#else
constexpr HandleKind kExportKind = HandleKind::OpaqueFd;
std::uintptr_t raw_handle(const pl_handle& handle) {
  return static_cast<std::uintptr_t>(handle.fd);
}
void close_handle(std::uintptr_t handle) {
  close(static_cast<int>(handle));
}
#endif
static_assert(static_cast<std::uint32_t>(kLayout) == kRingLayout);

// libplacebo dedicates an image's allocation (VkMemoryDedicatedAllocateInfo) when the driver prefers it
// (vulkan/gpu_tex.c, prefersDedicatedAllocation); otherwise the image is a page of a shared block, even at a
// zero offset. CUDA must know it to map the image with the right layout (ring_slot.cpp).
bool dedicated_image(PFN_vkGetImageMemoryRequirements2 requirements, VkDevice device, VkImage image) {
  if (requirements == nullptr || device == VK_NULL_HANDLE || image == VK_NULL_HANDLE) return false;
  VkMemoryDedicatedRequirements dedicated{.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
  VkMemoryRequirements2 reqs{.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dedicated};
  const VkImageMemoryRequirementsInfo2 info{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
                                            .image = image};
  requirements(device, &info, &reqs);
  return dedicated.prefersDedicatedAllocation == VK_TRUE;
}

// Hands tex over to CUDA: the transition and the queue transfer are done when sem reaches value. qf:
// VK_QUEUE_FAMILY_EXTERNAL for CUDA, VK_QUEUE_FAMILY_IGNORED on the same VkDevice (the Vulkan backend writes
// the slot without acquisition: no ownership transfer, core/ring.h).
bool hand_to_cuda(pl_gpu gpu, pl_tex tex, VkSemaphore sem, std::uint64_t value, std::uint32_t qf) {
  pl_vulkan_hold_params hold{};
  hold.tex = tex;
  hold.layout = kLayout;
  hold.qf = qf;
  hold.semaphore = {.sem = sem, .value = value};
  return pl_vulkan_hold_ex(gpu, &hold);
}

// Takes tex back from CUDA: libplacebo waits for sem to reach value before reading it.
void take_from_cuda(pl_gpu gpu, pl_tex tex, VkSemaphore sem, std::uint64_t value, std::uint32_t qf) {
  pl_vulkan_release_params release{};
  release.tex = tex;
  release.layout = kLayout;
  release.qf = qf;
  release.semaphore = {.sem = sem, .value = value};
  pl_vulkan_release_ex(gpu, &release);
}

// Waits on the host for each semaphore to reach the last value a submission signals on it, before it is
// destroyed. pl_gpu_finish only waits for libplacebo's own timeline, and a submission may complete its
// signals one after the other (lavapipe sets them in turn): a semaphore destroyed with a signal still pending
// keeps its timeline alive in the Mesa runtime (vk_sync_timeline_finish only collects completed points), a
// leak that LeakSanitizer reports at exit.
void wait_last_signals(PFN_vkWaitSemaphores wait, VkDevice device, std::span<const VkSemaphore> semaphores,
                       std::span<const std::uint64_t> values) {
  if (wait == nullptr || device == VK_NULL_HANDLE || semaphores.empty()) return;
  constexpr std::uint64_t kTimeoutNs = 1'000'000'000;
  const VkSemaphoreWaitInfo info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                 .semaphoreCount = static_cast<std::uint32_t>(semaphores.size()),
                                 .pSemaphores = semaphores.data(),
                                 .pValues = values.data()};
  if (const VkResult waited = wait(device, &info, kTimeoutNs); waited != VK_SUCCESS) {
    log_channel("app")->warn("ring: semaphores destroyed without their last signal (VkResult {})",
                             static_cast<int>(waited));
  }
}

// The slots' format: RGB10A2 if it is storable and sampleable, otherwise RGBA16; the Vulkan format is checked
// on the first slot (the bit order must be that of store_ring). A render target (renderable) also requires
// PL_FMT_CAP_RENDERABLE.
std::expected<pl_fmt, Refusal> ring_format(pl_gpu gpu, RingFormat wanted, bool renderable) {
  const auto ring_caps = static_cast<pl_fmt_caps>(PL_FMT_CAP_STORABLE | PL_FMT_CAP_SAMPLEABLE |
                                                  (renderable ? PL_FMT_CAP_RENDERABLE : 0));
  if (wanted == RingFormat::Rgb10a2Unorm) {
    const pl_fmt ten = pl_find_named_fmt(gpu, "rgb10a2");
    if (ten == nullptr || (ten->caps & ring_caps) != ring_caps) wanted = RingFormat::Rgba16Unorm;
  }
  const pl_fmt format = pl_find_named_fmt(gpu, wanted == RingFormat::Rgb10a2Unorm ? "rgb10a2" : "rgba16");
  if (format == nullptr || (format->caps & PL_FMT_CAP_STORABLE) == 0) {
    return refuse(RefusalCode::FormatUnsupported, "rgba16 is not storable on this device");
  }
  if (renderable && (format->caps & PL_FMT_CAP_RENDERABLE) == 0) {
    return refuse(RefusalCode::FormatUnsupported, "rgba16 cannot be rendered on this device");
  }
  return format;
}

// A slot refused at creation. libplacebo does not say why it refuses a texture; ring_format checked the
// format and its uses, which leaves the memory: a refusal that passes, unlike the others
// (StageMemory::passing).
Refusal slot_refusal(std::uint32_t slot, bool has_texture, int width, int height) {
  if (!has_texture)
    return {RefusalCode::GpuMemoryExhausted,
            std::format("slot {}: no memory for a {}x{} image", slot, width, height)};
  return {RefusalCode::VendorCallFailed, std::format("slot {}: creation or handover refused", slot)};
}

}  // namespace

// --- Creation ---

std::uint32_t PlaceboRing::family() const {
  return external_ ? VK_QUEUE_FAMILY_EXTERNAL : VK_QUEUE_FAMILY_IGNORED;
}

std::expected<std::vector<RingSlotDesc>, Refusal> PlaceboRing::create(pl_gpu gpu, int width, int height,
                                                                      std::uint32_t count, bool external,
                                                                      RingFormat wanted, bool renderable) {
  clear(gpu);
  // A ring lost on refused handovers does not condemn the next one; a real device loss is seen again by
  // pl_gpu_is_failed and by the semaphores.
  lost_ = false;
  external_ = external;
  ++generation_;
  auto chosen = ring_format(gpu, wanted, renderable);
  if (!chosen) return std::unexpected(std::move(chosen.error()));
  const pl_fmt format = *chosen;
  const bool ten_bits = std::string_view(format->name) == "rgb10a2";
  const RingFormat taken = ten_bits ? RingFormat::Rgb10a2Unorm : RingFormat::Rgba16Unorm;
  // Reading the semaphores without waiting (ready): Vulkan 1.2, or VK_KHR_timeline_semaphore.
  const pl_vulkan vk = pl_vulkan_get(gpu);
  device_ = VK_NULL_HANDLE;
  counter_ = nullptr;
  wait_ = nullptr;
  PFN_vkGetImageMemoryRequirements2 requirements = nullptr;
  if (vk != nullptr) {
    const auto device_proc =
        reinterpret_cast<PFN_vkGetDeviceProcAddr>(vk->get_proc_addr(vk->instance, "vkGetDeviceProcAddr"));
    if (device_proc != nullptr) {
      requirements = reinterpret_cast<PFN_vkGetImageMemoryRequirements2>(
          device_proc(vk->device, "vkGetImageMemoryRequirements2"));
      if (requirements == nullptr) {
        requirements = reinterpret_cast<PFN_vkGetImageMemoryRequirements2>(
            device_proc(vk->device, "vkGetImageMemoryRequirements2KHR"));
      }
      counter_ = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(
          device_proc(vk->device, "vkGetSemaphoreCounterValue"));
      if (counter_ == nullptr) {
        counter_ = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(
            device_proc(vk->device, "vkGetSemaphoreCounterValueKHR"));
      }
      wait_ = reinterpret_cast<PFN_vkWaitSemaphores>(device_proc(vk->device, "vkWaitSemaphores"));
      if (wait_ == nullptr)
        wait_ = reinterpret_cast<PFN_vkWaitSemaphores>(device_proc(vk->device, "vkWaitSemaphoresKHR"));
    }
    device_ = vk->device;
  }
  // Semaphore of the first handover, waited for on the host once for the whole ring: the slot must be in
  // GENERAL on the CUDA side before its first write, which only waits for 0.
  pl_vulkan_sem_params temp_params{};
  temp_params.type = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphore handover = pl_vulkan_sem_create(gpu, &temp_params);
  if (handover == VK_NULL_HANDLE) return refuse(RefusalCode::VendorCallFailed, "pl_vulkan_sem_create");
  // handed: the last value libplacebo signals on handover, one per slot handed over.
  const auto drop_handover = [&](std::uint64_t handed) {
    wait_last_signals(wait_, device_, std::span(&handover, 1), std::span(&handed, 1));
    pl_vulkan_sem_destroy(gpu, &handover);
  };

  // Exporting the memory and the semaphores only serves the CUDA backend, which imports them; the Vulkan
  // backend writes on the rendering device itself. A device that does not export (lavapipe) keeps a ring
  // without handles.
  const bool exported =
      external && (gpu->export_caps.tex & kRingHandle) != 0 && (gpu->export_caps.sync & kRingHandle) != 0;
  const pl_handle_type handles = exported ? kRingHandle : pl_handle_type{};
  const HandleKind kind = exported ? kExportKind : HandleKind::None;
  std::vector<RingSlotDesc> descs;
  for (std::uint32_t i = 0; i < count; ++i) {
    Slot slot;
    pl_tex_params params{};
    params.w = width;
    params.h = height;
    params.format = format;
    params.sampleable = true;
    params.storable = true;
    params.renderable = renderable;
    params.export_handle = handles;
    slot.tex = pl_tex_create(gpu, &params);
    union pl_handle handle{};
    pl_vulkan_sem_params sem_params{};
    sem_params.type = VK_SEMAPHORE_TYPE_TIMELINE;
    sem_params.export_handle = handles;
    sem_params.out_handle = exported ? &handle : nullptr;
    slot.semaphore = pl_vulkan_sem_create(gpu, &sem_params);
    if (exported && slot.semaphore != VK_NULL_HANDLE) slot.semaphore_export = raw_handle(handle);
    const bool ok = slot.tex != nullptr && slot.semaphore != VK_NULL_HANDLE &&
                    hand_to_cuda(gpu, slot.tex, handover, std::uint64_t{i} + 1, family());
    slots_.push_back(slot);
    if (!ok) {
      pl_gpu_finish(gpu);
      drop_handover(i);
      clear(gpu);
      return std::unexpected(slot_refusal(i, slot.tex != nullptr, width, height));
    }
    VkFormat vk_format{};
    VkImageUsageFlags usage{};
    const VkImage image = pl_vulkan_unwrap(gpu, slot.tex, &vk_format, &usage);
    if (ten_bits && vk_format != VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
      // A bit order other than store_ring's: everything is redone in RGBA16.
      pl_gpu_finish(gpu);
      drop_handover(std::uint64_t{i} + 1);
      clear(gpu);
      return create(gpu, width, height, count, external, RingFormat::Rgba16Unorm, renderable);
    }
    descs.push_back(RingSlotDesc{
        .index = i,
        .generation = generation_,
        .width = width,
        .height = height,
        .format = taken,
        .image = reinterpret_cast<std::uint64_t>(image),
        .memory = {.kind = kind, .value = exported ? raw_handle(slot.tex->shared_mem.handle) : 0},
        .memory_size = slot.tex->shared_mem.size,
        .memory_offset = slot.tex->shared_mem.offset,
        .dedicated = exported && vk != nullptr && dedicated_image(requirements, vk->device, image),
        .semaphore = reinterpret_cast<std::uint64_t>(slot.semaphore),
        .semaphore_handle = {.kind = kind, .value = slot.semaphore_export.value_or(0)},
    });
  }
  pl_gpu_finish(gpu);
  drop_handover(count);
  return descs;
}

// --- Taking and returning slots ---

std::expected<pl_tex, Refusal> PlaceboRing::slot_of(const RingFrame& frame) {
  if (frame.generation != generation_ || frame.slot >= slots_.size()) {
    return refuse(RefusalCode::SequenceOrder,
                  std::format("RingFrame of slot {} generation {}: current ring {}", frame.slot,
                              frame.generation, generation_));
  }
  return slots_[frame.slot].tex;
}

std::expected<pl_tex, Refusal> PlaceboRing::acquire(pl_gpu gpu, const RingFrame& frame) {
  auto tex = slot_of(frame);
  if (!tex) return tex;
  Slot& slot = slots_[frame.slot];
  // ready_value 0: an image libplacebo writes first (the grade before the warp, source_grade.h), taken back
  // without waiting.
  if (slot.placebo_value != frame.ready_value || frame.ready_value == 0) {
    take_from_cuda(gpu, slot.tex, slot.semaphore, frame.ready_value, family());
    slot.placebo_value = frame.ready_value;
  }
  return slot.tex;
}

bool PlaceboRing::ready(const RingFrame& frame) const {
  // Outside the current ring, or without a way to read: true, acquire or retire decide.
  if (counter_ == nullptr || frame.generation != generation_ || frame.slot >= slots_.size()) return true;
  const Slot& slot = slots_[frame.slot];
  if (slot.seen_value >= frame.ready_value) return true;
  std::uint64_t value = 0;
  const VkResult read = counter_(device_, slot.semaphore, &value);
  // Device lost: the image will never be written, libplacebo would wait for it forever; the screen tells the
  // session (Screen::device_lost). Another error lets acquire decide.
  if (read == VK_ERROR_DEVICE_LOST) {
    lost_ = true;
    return false;
  }
  if (read != VK_SUCCESS) return true;
  slot.seen_value = std::max(slot.seen_value, value);
  return value >= frame.ready_value;
}

bool PlaceboRing::wait_ready(const RingFrame& frame, std::uint64_t timeout_ns) const {
  if (ready(frame) || lost_) return !lost_;
  if (wait_ == nullptr) return false;
  const Slot& slot = slots_[frame.slot];
  const auto waited = [&] {
#ifdef __linux__
    if (external_) return wait_by_counter(counter_, device_, slot.semaphore, frame.ready_value, timeout_ns);
#endif
    const VkSemaphoreWaitInfo info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                   .semaphoreCount = 1,
                                   .pSemaphores = &slot.semaphore,
                                   .pValues = &frame.ready_value};
    return wait_(device_, &info, timeout_ns);
  }();
  if (waited == VK_ERROR_DEVICE_LOST) {
    lost_ = true;
    return false;
  }
  if (waited != VK_SUCCESS) return false;
  slot.seen_value = std::max(slot.seen_value, frame.ready_value);
  return true;
}

SlotFree PlaceboRing::retire(pl_gpu gpu, const RingFrame& frame) {
  if (slot_of(frame)) {
    Slot& slot = slots_[frame.slot];
    // Never shown: libplacebo still waits for ready_value before returning it, so that the semaphore's values
    // stay increasing (core/ring.h).
    if (slot.placebo_value != frame.ready_value)
      take_from_cuda(gpu, slot.tex, slot.semaphore, frame.ready_value, family());
    // Handover refused (command memory, failing device): the semaphore will never reach the value the next
    // write waits for. The slot is not returned to the producer, and the log says so. A ring that has lost
    // kMaxRefusedSlots slots will soon have no free one left and the video would freeze without a message
    // under the sound: it declares itself lost, and playback restarts with a notice.
    if (!hand_to_cuda(gpu, slot.tex, slot.semaphore, frame.ready_value + 1, family())) {
      constexpr std::uint32_t kMaxRefusedSlots = 2;
      ++refused_;
      if (refused_ >= kMaxRefusedSlots) lost_ = true;
      log_channel("app")->error("ring: slot {} could not be returned to the engine (pl_vulkan_hold_ex){}",
                                frame.slot, lost_ ? ", ring lost" : "");
      slot.placebo_value = 0;
      return SlotFree{.slot = frame.slot, .semaphore_value = 0, .generation = UINT32_MAX};
    }
    slot.placebo_value = 0;
    slot.signaled = frame.ready_value + 1;
  }
  return release_of(frame);
}

VkSemaphore PlaceboRing::semaphore_of(const RingFrame& frame) const {
  if (frame.generation != generation_ || frame.slot >= slots_.size()) return VK_NULL_HANDLE;
  return slots_[frame.slot].semaphore;
}

void PlaceboRing::clear(pl_gpu gpu) {
  if (watcher_ != nullptr) watcher_->forget_all();  // its semaphores are about to be destroyed
  if (gpu != nullptr && !slots_.empty()) {
    pl_gpu_finish(gpu);
    std::vector<VkSemaphore> semaphores;
    std::vector<std::uint64_t> values;
    for (const Slot& slot : slots_) {
      if (slot.semaphore == VK_NULL_HANDLE || slot.signaled == 0) continue;
      semaphores.push_back(slot.semaphore);
      values.push_back(slot.signaled);
    }
    wait_last_signals(wait_, device_, semaphores, values);
  }
  for (Slot& slot : slots_) {
    if (gpu != nullptr) {
      pl_tex_destroy(gpu, &slot.tex);
      pl_vulkan_sem_destroy(gpu, &slot.semaphore);
    }
    if (slot.semaphore_export) close_handle(*slot.semaphore_export);
  }
  slots_.clear();
  refused_ = 0;
}

}  // namespace kirari::app::play
