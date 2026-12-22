// The test kernel of the execution engine (transfer.comp, compiled into the test executable): transfer
// functions and primaries conversion, pixel by pixel, against kernels/ref/transfer.h. The player does not run
// it; the recordings, barriers and pipeline cache tests launch it as an ordinary kernel.
#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "core/types.h"
#include "gpu/vulkan/compute/kernel_types.h"
#include "gpu/vulkan/compute/recording.h"
#include "rig.h"

namespace kirari::gpu::vk::test {

// Numbers of KIRARI_TRANSFER_OP in transfer.comp.
enum class TransferOp : std::uint8_t {
  PqEotf,
  PqInverseEotf,
  HlgOetf,
  HlgInverseOetf,
  HlgOotf,
  SrgbEotf,
  SrgbInverseEotf,
  Bt1886Eotf,
  Bt1886InverseEotf,
  Bt709ToBt2020,
  Bt2020ToBt709,
};

// Display of the HLG OOTF and BT.1886 operations, validated by the reference (ref::hlg_display,
// ref::bt1886_display).
struct DisplayParams {
  float hlg_peak = 1000.0F;
  float bt1886_white = 1.0F;
  float bt1886_black = 0.0F;
};

// Bytes of its push block.
inline constexpr std::uint32_t kTransferPushBytes = 32;

// The SPIR-V of "transfer" or "transfer_f16" (PipelineDesc::spirv).
std::span<const std::uint32_t> transfer_spirv(std::string_view name = "transfer");

// The kernel recorded on rig's pipelines. Refusals: InputMismatch (unknown operation, sizes or precisions
// that differ), FieldOutOfRange (display outside its range), those of the tensors and of the Recorder.
Done transfer(Rig& rig, Recorder& recorder, TransferOp op, const TensorView& src, const TensorView& dst,
              const DisplayParams& display = {});

}  // namespace kirari::gpu::vk::test
