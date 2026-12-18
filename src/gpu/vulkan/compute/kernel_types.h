// Vocabulary of the kernels: planar RGB tensors, YUV images stored in a buffer, colour, transfer operations.
// Each view is checked before any dispatch; a size, format or layout outside the contract is refused
// (InputMismatch), never corrected.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <string_view>

#include "core/types.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/caps.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/color.h"
#include "kernels/spec/resample.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::vk {

// Element of the networks' tensors: float, or float16 ("_f16" variants, 16-bit storage).
enum class Precision : std::uint8_t { F32, F16 };

constexpr std::uint32_t element_bytes(Precision p) {
  return p == Precision::F16 ? 2U : 4U;
}

// NCHW tensor without a batch: planes planes of width × height, contiguous, row by row.
struct TensorView {
  BufferView buffer;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t planes = 3;
  Precision precision = Precision::F32;
};

constexpr VkDeviceSize tensor_bytes(std::uint32_t width, std::uint32_t height, std::uint32_t planes,
                                    Precision precision) {
  return VkDeviceSize{width} * height * planes * element_bytes(precision);
}

// A YUV plane in the view: start and row pitch in bytes, multiples of 4 (the kernels read and write 32-bit
// words). The padding of a written row is 0.
struct PlaneLayout {
  std::uint32_t offset = 0;
  std::uint32_t pitch = 0;
};

// cb carries interleaved CbCr for NV12, P010 and P016; cr is then unused.
struct YuvLayout {
  PlaneLayout luma;
  PlaneLayout cb;
  PlaneLayout cr;
  std::uint32_t bytes = 0;  // total size of the packed layout
};

struct YuvView {
  BufferView buffer;
  kernels::Format format = kernels::Format::Nv12;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  YuvLayout layout;
};

// The planes of a decoded frame read in place: FFmpeg's multi-plane VkImage (NV12, P010 or P016) seen plane
// by plane, luma in views[0], interleaved CbCr in views[1], each bound as a sampled image (planes.glsl). The
// views stay with the caller.
struct YuvPlanes {
  std::array<VkImageView, 2> views{};
  kernels::Format format = kernels::Format::Nv12;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

// Resolved colour of a YUV image (effective_matrix, effective_range, effective_siting).
struct ColorSpec {
  kernels::Matrix matrix = kernels::Matrix::Bt709;
  kernels::Range range = kernels::Range::Limited;
  kernels::Siting siting = kernels::Siting::Left;
};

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

// Display of the HLG OOTF and BT.1886 operations, validated by hlg_display and bt1886_display.
struct DisplayParams {
  float hlg_peak = 1000.0F;
  float bt1886_white = 1.0F;
  float bt1886_black = 0.0F;
};

// Motion estimated by RIFE: 4 planes (f0x, f0y, f1x, f1y), a one-plane mask of the same size, and the frame's
// window in these planes.
struct MotionView {
  TensorView flow;
  TensorView mask;
  kernels::Window area;
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;  // the filter that reads the frames (spec/warp.h)
  bool pan_lock = false;    // global motion (spec/warp_pan.h), except when keeping poses
  bool at_instant = false;  // flow and mask of the warp's instant (DistilDRBA, direct RIFE), read as they are
};

// Keep poses (kernels/spec/poses.h): previous is the flow in the middle of the previous pair, same dimensions
// and precision as that of the motion; null, the previous pair was held.
struct PoseView {
  bool keep = false;
  const TensorView* previous = nullptr;
};

// Packed layout: luma, then Cb (or CbCr), then Cr, each pitch rounded to 4 bytes. Refusal InputMismatch:
// dimensions outside the contract (even, in [2, 16384] in 4:2:0).
std::expected<YuvLayout, Refusal> tight_layout(kernels::Format format, std::uint32_t width,
                                               std::uint32_t height);

// Dimensions of the chroma plane (cw, ch) of the format.
std::uint32_t chroma_width(kernels::Format format, std::uint32_t width);
std::uint32_t chroma_height(kernels::Format format, std::uint32_t height);

// A conforming YUV image: known format, dimensions of the format, each plane aligned on 4 bytes, sufficient
// pitch, everything within the view (less than 4 GiB, the kernels index on 32 bits).
Done check_yuv(const YuvView& view, std::string_view what);

// A conforming tensor: planes planes, dimensions in [1, 16384], view large enough and below 4 GiB, float16
// only if 16-bit storage is enabled (FeatureUnavailable otherwise).
Done check_tensor(const TensorView& tensor, std::uint32_t planes, const Features& enabled,
                  std::string_view what);

// Conforming planes: interleaved format (NV12, P010, P016), dimensions of the format, two views.
Done check_planes(const YuvPlanes& planes, std::string_view what);

// Two views of the same dimensions.
Done check_same_size(std::uint32_t w0, std::uint32_t h0, std::uint32_t w1, std::uint32_t h1,
                     std::string_view what);

}  // namespace kirari::gpu::vk
