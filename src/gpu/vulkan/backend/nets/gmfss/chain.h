// The kernels of GMFSS, recorded one after the other (flow_steps.h, transformer.h, splats.h); and the arrays
// they read, gathered in one buffer.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk::gmflow {

// The first refusal stops the rest.
class Chain {
 public:
  using Groups = std::array<std::uint32_t, 3>;

  Chain(Recorder& recorder, PipelineCache& pipelines) : recorder_(recorder), pipelines_(pipelines) {}

  template <class Push, std::size_t N>
  Chain& run(std::string_view shader, std::span<const std::uint32_t> constants,
             const std::array<BufferView, N>& buffers, const Push& push, const Groups& groups,
             DispatchOrder order = DispatchOrder::AfterPrevious) {
    if (done_)
      done_ = detail::run(pipelines_, recorder_, shader, Precision::F32, constants, buffers, {},
                          detail::bytes_of(push), groups, order);
    return *this;
  }
  // The same without a specialization constant.
  template <class Push, std::size_t N>
  Chain& run(std::string_view shader, const std::array<BufferView, N>& buffers, const Push& push,
             const Groups& groups) {
    return run(shader, {}, buffers, push, groups);
  }
  // A kernel that reaches its buffers by the addresses of its push block, in subgroups of 32.
  template <class Push>
  Chain& reach(std::string_view shader, std::span<const std::uint32_t> constants, const Reached& reached,
               const Push& push, const Groups& groups) {
    if (done_)
      done_ = detail::run_reaching(pipelines_, recorder_, shader, constants, reached, detail::bytes_of(push),
                                   groups, 32);
    return *this;
  }
  const Done& done() const { return done_; }

 private:
  Recorder& recorder_;
  PipelineCache& pipelines_;
  Done done_;
};

// The specialization constant of a kernel that has a single one, a boolean.
inline std::span<const std::uint32_t> flag(bool on) {
  static constexpr std::array<std::uint32_t, 2> kValues{0, 1};
  return std::span(kValues).subspan(on ? 1 : 0, 1);
}

// Arrays gathered in one device buffer, each at an aligned place.
class Gathered {
 public:
  template <class T>
  void add(BufferView& view, const std::vector<T>& values) {
    const std::span<const std::byte> bytes = std::as_bytes(std::span(values));
    const std::size_t at = kernels::fused_align(bytes_.size());
    bytes_.resize(at + bytes.size());
    std::ranges::copy(bytes, bytes_.begin() + static_cast<std::ptrdiff_t>(at));
    placed_.push_back({&view, at, bytes.size()});
  }

  // Uploads the arrays; the views given to add then point to them.
  std::expected<Buffer, Refusal> place(VkContext& context, MemoryAllocator& memory) const {
    auto buffer = Buffer::create(context, memory, kernels::fused_align(bytes_.size()), MemoryUse::Device);
    if (!buffer) return buffer;
    if (auto ok = upload(context, memory, *buffer, 0, bytes_); !ok) return std::unexpected(ok.error());
    for (const Placed& p : placed_) *p.view = {.buffer = buffer->handle(), .offset = p.at, .size = p.size};
    return buffer;
  }

 private:
  struct Placed {
    BufferView* view;
    VkDeviceSize at;
    VkDeviceSize size;
  };
  std::vector<std::byte> bytes_;
  std::vector<Placed> placed_;
};

}  // namespace kirari::gpu::vk::gmflow
