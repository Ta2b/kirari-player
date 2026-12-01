// A inclure A LA FIN de la TU exacte rife_fused_chain_test.cpp (sonde isolée, jamais production).
#include <cstring>
#include <fstream>
#include <utility>

#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/compute/buffer.h"
#include "net_rig.h"

namespace kirari::gpu::vk {
std::vector<std::pair<std::string, Tensor>> RifeFusedEngine::diagnostic_stages() const {
  std::vector<std::pair<std::string, Tensor>> out;
  auto add = [&](std::string name, std::size_t offset, int channels, int h, int w) {
    const auto v = scratch(offset, std::int64_t{channels} * h * w);
    out.emplace_back(std::move(name), Tensor{.type = TensorType::F16,
                                              .shape = {.dims = {1, channels, h, w}},
                                              .handle = detail::handle_bits(v.buffer), .offset = v.offset});
  };
  add("encode", layout_.encode, 8, height_, width_);
  for (int k = 0; k < plan_.blocks; ++k) {
    const auto x = kernels::rife_fused_x(plan_, k, height_, width_);
    const auto y = kernels::rife_fused_y(plan_, k, height_, width_);
    const auto i = static_cast<std::size_t>(k);
    add("X" + std::to_string(k), layout_.x[i], x.channels, x.height, x.width);
    add("Y" + std::to_string(k), layout_.y[i], y.channels, y.height, y.width);
  }
  return out;
}
}  // namespace kirari::gpu::vk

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

TEST_CASE("Diagnostic étage : RIFE4.25 Vulkan lecture double et scratch", "[.rife_stage_diag]") {
  constexpr int h = 384, w = 640, source_h = 360;
  const fs::path dumps = "/tmp/kirari-vk-real-diagnosis";
  const fs::path dest = "/dev/shm/kirari-rife-stage";  // créé et réservé explicitement avant le test
  REQUIRE(fs::is_directory(dest));
  auto backend = make_backend(dest / "cache", {.rife_fused_for_tests = true});
  REQUIRE(backend->capabilities().rife_fused);
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "rife_v4.25.onnx";
  REQUIRE(fs::is_regular_file(onnx));
  const Shape input_shape{.dims = {1, 11, h, w}};
  Progress progress;
  const auto manifest = prepare::derive_rife_fused(onnx, dest, h, w, prepare::RifeFusedOutput::Image);
  REQUIRE(manifest);
  auto artifact = backend->build(spec_of(*manifest), fixed(input_shape), progress);
  REQUIRE(artifact);
  auto loaded = backend->load(*artifact);
  REQUIRE(loaded);
  auto* fused = dynamic_cast<RifeFusedEngine*>(loaded->get());
  REQUIRE(fused);
  auto a = rgb_tensor(*backend, w, source_h, TensorType::F16);
  auto b = rgb_tensor(*backend, w, source_h, TensorType::F16);
  auto input = require_value(backend->alloc_tensor(TensorType::F16, input_shape));
  auto out = rgb_tensor(*backend, w, h, TensorType::F16);
  constexpr auto image_bytes = 3U * w * source_h * sizeof(float);
  const auto ia = rgb_from(stage_file(dumps / "calibration-a.f32", image_bytes), w, source_h, TensorType::F32);
  const auto ib = rgb_from(stage_file(dumps / "calibration-b.f32", image_bytes), w, source_h, TensorType::F32);
  stage_upload(*backend, a->tensor(), rgb_bytes(ia, TensorType::F16));
  stage_upload(*backend, b->tensor(), rgb_bytes(ib, TensorType::F16));
  REQUIRE(backend->kernels()->rife_input(a->tensor(), b->tensor(), 0.5F, input->tensor()));
  constexpr auto input_bytes = 11U * h * w * 2U;
  const auto legacy_input = read_tensor(*backend, input->tensor(), input_bytes);
  const auto expected = planes_bytes(planes_from(stage_file(dumps / "rife_v4.25-calibration-input.f32",
                                                           input_bytes * 2U), w, h, 11, TensorType::F32),
                                     TensorType::F16);
  const auto exact_input = stage_readback(*backend, input->tensor());
  stage_save(dest / "input-legacy.f16", legacy_input);
  stage_save(dest / "input.f16", exact_input);
  CHECK(exact_input == expected);
  CHECK(legacy_input == exact_input);
  // Sentinelle sur la sortie véritable, avant unique enqueue froid ; aucun warm/cache temporel.
  std::vector<std::byte> output_sentinel(3U * h * w * 2U, std::byte{0xC3});
  stage_upload(*backend, out->tensor(), output_sentinel);
  const std::array ins{input->tensor()};
  std::array outs{out->tensor()};
  REQUIRE(backend->enqueue(*fused, ins, outs));
  // D'abord la lecture historique, puis la double lecture indépendante sur la même sortie.
  auto legacy = read_tensor(*backend, out->tensor(), output_sentinel.size());
  auto exact = stage_readback(*backend, out->tensor());
  stage_save(dest / "output-legacy.f16", legacy);
  stage_save(dest / "output.f16", exact);
  CHECK(legacy == exact);
  REQUIRE(exact != output_sentinel);
  const auto input_after = stage_readback(*backend, input->tensor());
  stage_save(dest / "input-after.f16", input_after);
  CHECK(input_after == exact_input);
  for (const auto& [name, tensor] : fused->diagnostic_stages()) {
    stage_save(dest / (name + ".f16"), stage_readback(*backend, tensor));
  }
}
}  // namespace kirari::gpu::vk::test
