#include "transfer_kernel.h"

#include <array>
#include <cstddef>
#include <format>

#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/transfer.h"
#include "kirari_vk_compute_tests_spirv.h"

namespace kirari::gpu::vk::test {
namespace {

struct TransferPush {
  std::uint32_t width;
  std::uint32_t height;
  float hlg_peak;
  float hlg_gamma;
  float bt1886_a;
  float bt1886_b;
  float bt1886_black;
  float bt1886_white;
};
static_assert(sizeof(TransferPush) == kTransferPushBytes);

constexpr std::uint32_t kGroup = 16;

}  // namespace

std::span<const std::uint32_t> transfer_spirv(std::string_view name) {
  return test_shaders::words(name);
}

Done transfer(Rig& rig, Recorder& recorder, TransferOp op, const TensorView& src, const TensorView& dst,
              const DisplayParams& display) {
  if (static_cast<int>(op) > static_cast<int>(TransferOp::Bt2020ToBt709)) {
    return refuse(RefusalCode::InputMismatch, std::format("unknown transfer {}", static_cast<int>(op)));
  }
  const Features& enabled = rig.context->caps().enabled;
  if (auto ok = check_tensor(src, 3, enabled, "transfer: source"); !ok) return ok;
  if (auto ok = check_tensor(dst, 3, enabled, "transfer: target"); !ok) return ok;
  if (auto ok = check_same_size(src.width, src.height, dst.width, dst.height, "transfer"); !ok) return ok;
  if (src.precision != dst.precision)
    return refuse(RefusalCode::InputMismatch, "transfer: different precisions");
  kernels::ref::HlgDisplay hlg;
  if (op == TransferOp::HlgOotf) {
    auto checked = kernels::ref::hlg_display(display.hlg_peak);
    if (!checked) return refuse(RefusalCode::FieldOutOfRange, checked.error().detail);
    hlg = *checked;
  }
  kernels::ref::Bt1886Display bt1886;
  if (op == TransferOp::Bt1886Eotf || op == TransferOp::Bt1886InverseEotf) {
    auto checked = kernels::ref::bt1886_display(display.bt1886_white, display.bt1886_black);
    if (!checked) return refuse(RefusalCode::FieldOutOfRange, checked.error().detail);
    bt1886 = *checked;
  }
  const TransferPush push{src.width, src.height, hlg.peak,     hlg.gamma,
                          bt1886.a,  bt1886.b,   bt1886.black, bt1886.white};
  const std::array constants{static_cast<std::uint32_t>(op)};
  const std::string_view name = src.precision == Precision::F16 ? "transfer_f16" : "transfer";
  auto pipeline = rig.pipelines->get({.shader = name,
                                      .constants = constants,
                                      .buffers = 2,
                                      .images = 0,
                                      .push_bytes = kTransferPushBytes,
                                      .spirv = transfer_spirv(name)});
  if (!pipeline) return std::unexpected(pipeline.error());
  const std::array buffers{src.buffer, dst.buffer};
  return recorder.dispatch(**pipeline, buffers, {}, std::as_bytes(std::span(&push, 1)),
                           {(src.width + kGroup - 1) / kGroup, (src.height + kGroup - 1) / kGroup, 1});
}

}  // namespace kirari::gpu::vk::test
