// A inclure A LA FIN de la TU exacte rife_fused_chain_test.cpp (sonde isolée, jamais production).
#include <cstring>
#include <fstream>
#include <utility>

#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/compute/buffer.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {
namespace {

std::vector<std::byte> stage_file(const fs::path& path, std::size_t n) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  REQUIRE(in);
  REQUIRE(in.tellg() == static_cast<std::streamoff>(n));
  in.seekg(0);
  std::vector<std::byte> out(n);
  REQUIRE(in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n)));
  return out;
}

void stage_save(const fs::path& path, std::span<const std::byte> bytes) {
  REQUIRE_FALSE(fs::exists(path));
  std::ofstream out(path, std::ios::binary);
  REQUIRE(out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())));
}

// Deux allocations vivantes distinctes, préremplies par deux sentinelles différentes. Les mémoires
// Upload/Readback de MemoryAllocator exigent HOST_VISIBLE|HOST_COHERENT : pas de flush/invalidate
// noncohérent nécessaire. Barrières explicites, même famille/queue via run_once(), puis attente hôte.
std::vector<std::byte> stage_readback(VulkanBackend& backend, const Tensor& tensor) {
  const auto n = dense_tensor_bytes(tensor.type, tensor.shape);
  REQUIRE(n > 0);
  auto& ctx = backend.context();
  REQUIRE(ctx.wait_on_host(backend.queue().last()));
  auto a = require_value(Buffer::create(ctx, backend.memory(), n, MemoryUse::Readback));
  auto b = require_value(Buffer::create(ctx, backend.memory(), n, MemoryUse::Readback));
  REQUIRE(a.handle() != b.handle());
  REQUIRE(a.mapped());
  REQUIRE(b.mapped());
  std::memset(a.mapped(), 0xA5, static_cast<std::size_t>(n));
  std::memset(b.mapped(), 0x5A, static_cast<std::size_t>(n));
  REQUIRE(ctx.run_once([&](VkCommandBuffer cb) {
    const auto& fn = ctx.fn();
    const VkMemoryBarrier before{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                 .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                                 .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    fn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
    const VkBufferCopy region{.srcOffset = tensor.offset, .dstOffset = 0, .size = n};
    fn.vkCmdCopyBuffer(cb, detail::to_buffer(tensor.handle), a.handle(), 1, &region);
    fn.vkCmdCopyBuffer(cb, detail::to_buffer(tensor.handle), b.handle(), 1, &region);
    const VkMemoryBarrier after{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    fn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                            0, 1, &after, 0, nullptr, 0, nullptr);
  }));
  REQUIRE(std::memcmp(a.mapped(), b.mapped(), static_cast<std::size_t>(n)) == 0);
  return std::vector<std::byte>(a.mapped(), a.mapped() + static_cast<std::size_t>(n));
}

// Upload de contrôle distinct du helper historique, même contrat mémoire cohérent que ci-dessus.
void stage_upload(VulkanBackend& backend, const Tensor& tensor, std::span<const std::byte> bytes) {
  REQUIRE(bytes.size() == dense_tensor_bytes(tensor.type, tensor.shape));
  auto& ctx = backend.context();
  auto stage = require_value(Buffer::create(ctx, backend.memory(), bytes.size(), MemoryUse::Upload));
  std::memcpy(stage.mapped(), bytes.data(), bytes.size());
  REQUIRE(ctx.run_once([&](VkCommandBuffer cb) {
    const auto& fn = ctx.fn();
    const VkMemoryBarrier before{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                 .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
                                 .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
    fn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &before, 0, nullptr, 0, nullptr);
    const VkBufferCopy region{.srcOffset = 0, .dstOffset = tensor.offset, .size = bytes.size()};
    fn.vkCmdCopyBuffer(cb, stage.handle(), detail::to_buffer(tensor.handle), 1, &region);
    const VkMemoryBarrier after{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    fn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            0, 1, &after, 0, nullptr, 0, nullptr);
  }));
}

}  // namespace

}  // namespace kirari::gpu::vk::test
