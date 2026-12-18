// Internal tools of the chain kernels (io/kernel_ops.cpp, io/frames.cpp, io/ring.cpp).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "core/frame.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/compute/destroyed_log.h"
#include "gpu/vulkan/compute/kernel_types.h"

namespace kirari::gpu::vk {

namespace detail {

// Non-dispatchable Vulkan handle to an integer and back: a pointer on 64 bits, a 64-bit integer elsewhere.
template <class Handle>
Handle from_bits(std::uint64_t bits) {
  if constexpr (std::is_pointer_v<Handle>) {
    return reinterpret_cast<Handle>(static_cast<std::uintptr_t>(bits));
  } else {
    return static_cast<Handle>(bits);
  }
}

template <class Handle>
std::uint64_t to_bits(Handle handle) {
  return handle_word(handle);
}

VkBuffer to_buffer(std::uintptr_t handle);
std::uint64_t handle_bits(VkBuffer buffer);
// A refusal of the base in the vocabulary of KernelOps (InputMismatch becomes ShapeInvalid).
std::unexpected<Refusal> contract_refusal(Refusal refusal);
// 1 × planes × h × w tensor (planes 0: any) as the base's kernels see it.
std::expected<TensorView, Refusal> tensor_view(const Tensor& t, std::uint32_t planes, std::string_view what);
void add_view(OpKey& key, const TensorView& v);

// Format and colour of a decoded frame in the kernels' vocabulary. Refusal FormatUnsupported: RGB format, RGB
// matrix.
std::expected<kernels::Format, Refusal> kernel_format(PixelFormat format);
std::expected<ColorSpec, Refusal> color_spec(const ColorInfo& color);
VkImage to_image(std::uintptr_t handle);
VkSemaphore to_semaphore(std::uintptr_t handle);
std::uint64_t image_bits(VkImage image);

// One plane of a YUV image: texels, lines, bytes per texel, and its place in the buffer's tight layout.
struct PlaneCopy {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t texel = 0;
  PlaneLayout dst;
};
// Two planes (interleaved chroma) or three.
std::uint32_t plane_copies(const YuvView& v, std::array<PlaneCopy, 3>& out);

// FFmpeg's multiplane VkImage of an interleaved format, and the format of each of its two planes seen
// separately (planes.glsl); null for a planar format.
struct PlaneFormats {
  VkFormat image = VK_FORMAT_UNDEFINED;
  VkFormat luma = VK_FORMAT_UNDEFINED;
  VkFormat chroma = VK_FORMAT_UNDEFINED;
};
const PlaneFormats* plane_formats(kernels::Format format);

// Closes the Vulkan accesses opened by begin_vulkan_access: release_all after the submission, or, at
// destruction, without submission (an error between the opening and vkQueueSubmit).
class AccessGuard {
 public:
  AccessGuard() = default;
  AccessGuard(const AccessGuard&) = delete;
  AccessGuard& operator=(const AccessGuard&) = delete;
  AccessGuard(AccessGuard&&) = delete;
  AccessGuard& operator=(AccessGuard&&) = delete;
  ~AccessGuard() { release_all({}, false); }

  void hold(const FrameData* frame, const VulkanImageState& state) {
    frames_[count_] = frame;
    states_[count_] = state;
    ++count_;
  }
  // Responsibility passes to another guard (submit_frames).
  void dismiss() { count_ = 0; }
  void release_all(const VulkanImageState& after, bool submitted) {
    for (std::size_t k = 0; k < count_; ++k)
      frames_[k]->end_vulkan_access(submitted ? after : states_[k], submitted);
    count_ = 0;
  }

 private:
  std::array<const FrameData*, 2> frames_{};
  std::array<VulkanImageState, 2> states_{};
  std::size_t count_ = 0;
};

}  // namespace detail

template <class Body>
std::expected<Recording*, Refusal> VulkanKernelOps::recording(const OpKey& key, Body&& body) {
  if (!key.valid())
    return std::unexpected(Refusal{RefusalCode::InputMismatch, "clé d'enregistrement trop longue"});
  ++uses_;
  forget_destroyed();
  if (Cached* found = cached(key); found != nullptr) {
    found->used = uses_;
    return found->recording.get();
  }
  // The first pool: enough for the ten splats of an instant warped after SPAN (two dispatches each); a larger
  // recording opens others.
  auto recorder = Recorder::begin(context_, memory_, {.sets = 32, .buffers = 128, .images = 4});
  if (!recorder) return std::unexpected(recorder.error());
  if (auto ok = body(*recorder); !ok) return detail::contract_refusal(ok.error());
  auto made = recorder->finish();
  if (!made) return std::unexpected(made.error());
  if (recordings_.size() >= kMaxRecordings) {
    // The oldest goes, freed at the end of its last run, without a host wait.
    const auto oldest = std::ranges::min_element(recordings_, {}, &Cached::used);
    retired_.retire(std::move(oldest->recording));
    recordings_.erase(oldest);
  }
  recordings_.push_back({.key = key, .recording = std::move(*made), .used = uses_});
  return recordings_.back().recording.get();
}

template <class Body>
std::expected<Recording*, Refusal> VulkanKernelOps::recording_with(OpKey key,
                                                                   std::span<const std::uint32_t> parameters,
                                                                   Body&& body) {
  key.add(0);  // the number of the recording among kParameterSlots, as the last word
  if (!key.valid())
    return std::unexpected(Refusal{RefusalCode::InputMismatch, "clé d'enregistrement trop longue"});
  forget_destroyed();
  Cached* same = nullptr;
  Cached* idle = nullptr;
  Cached* oldest = nullptr;
  std::optional<std::uint32_t> missing;
  for (std::uint32_t slot = 0; slot < kParameterSlots; ++slot) {
    key.words[key.size - 1] = slot;
    Cached* found = cached(key);
    if (found == nullptr) {
      if (!missing) missing = slot;
      continue;
    }
    if (std::ranges::equal(found->recording->parameters(), parameters)) {
      same = found;
      break;
    }
    if (idle == nullptr && found->recording->idle()) idle = found;
    if (oldest == nullptr || found->used < oldest->used) oldest = found;
  }
  Cached* chosen = same != nullptr ? same : idle;
  if (chosen == nullptr && missing) {
    key.words[key.size - 1] = *missing;
    auto made = recording(key, std::forward<Body>(body));
    if (!made) return made;
    if (!std::ranges::equal((*made)->parameters(), parameters)) {
      return std::unexpected(
          Refusal{RefusalCode::InputMismatch, std::format("{} mots de paramètre enregistrés, {} donnés",
                                                          (*made)->parameters().size(), parameters.size())});
    }
    return made;
  }
  if (chosen == nullptr) {
    // The kParameterSlots previous runs are still queued: the oldest first.
    chosen = oldest;
    if (auto ok = context_.wait_on_host(chosen->recording->last_run()); !ok)
      return std::unexpected(ok.error());
  }
  if (auto ok = chosen->recording->set_parameters(parameters); !ok) return std::unexpected(ok.error());
  chosen->used = ++uses_;
  return chosen->recording.get();
}

}  // namespace kirari::gpu::vk
