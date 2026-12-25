#include "gpu/vulkan/backend/nets/kernel_weights.h"

#include <cstddef>
#include <span>
#include <utility>

#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {

std::expected<TakenWeights, Refusal> take_weights(VkContext& context, MemoryAllocator& memory,
                                                  const std::expected<KernelWeights, Refusal>& host,
                                                  int channels) {
  if (!host) return std::unexpected(host.error());
  const std::span<const std::byte> weights = std::as_bytes(std::span(host->weights));
  const std::span<const std::byte> bias = std::as_bytes(std::span(host->bias));
  TakenWeights taken{.bias_offset = kernels::fused_align(weights.size()), .channels = channels};
  auto buffer = Buffer::create(context, memory, taken.bias_offset + bias.size(), MemoryUse::Device);
  if (!buffer) return std::unexpected(std::move(buffer.error()));
  if (auto ok = upload(context, memory, *buffer, 0, weights); !ok) return std::unexpected(ok.error());
  if (auto ok = upload(context, memory, *buffer, taken.bias_offset, bias); !ok)
    return std::unexpected(ok.error());
  taken.buffer.emplace(std::move(*buffer));
  return taken;
}

BufferView TakenWeights::weights() const {
  if (!buffer) return {};
  BufferView view = buffer->view();
  view.size = bias_offset;
  return view;
}

BufferView TakenWeights::bias() const {
  if (!buffer) return {};
  BufferView view = buffer->view();
  view.offset += bias_offset;
  view.size -= bias_offset;
  return view;
}

}  // namespace kirari::gpu::vk
