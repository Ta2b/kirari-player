// Internal to the KernelRunner kernels: push_constant blocks of each shader (same order, same types as their
// GLSL block), specialization constants of the YUV formats, weight tables frozen into the recording, and the
// launch of a named shader. Included by the .cpp files only.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/kernel_types.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/weights.h"
#include "kernels/spec/color.h"

namespace kirari::gpu::vk::detail {

// 16 × 16 groups for all shaders, except rgb_pair_diff (one group per block).
inline constexpr std::uint32_t kGroup = 16;
// Pixels of a group of ingest, each way.
inline constexpr std::uint32_t kIngestSide = 32;

constexpr std::uint32_t groups_for(std::uint32_t n, std::uint32_t group = kGroup) {
  return (n + group - 1U) / group;
}

template <class T>
std::span<const std::byte> bytes_of(const T& value) {
  return std::as_bytes(std::span<const T, 1>(&value, 1));
}

// ingest.
struct PlanesPush {
  std::uint32_t y_offset;
  std::uint32_t y_pitch;
  std::uint32_t cb_offset;
  std::uint32_t cb_pitch;
  std::uint32_t cr_offset;
  std::uint32_t cr_pitch;
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t chroma_width;
  std::uint32_t chroma_height;
};

// resample.
struct ResamplePush {
  std::uint32_t src_width;
  std::uint32_t src_height;
  std::uint32_t width;
  std::uint32_t height;
};

struct RgbWindowPush {
  std::uint32_t src_width;
  std::uint32_t src_height;
  std::uint32_t dst_width;
  std::uint32_t dst_height;
  std::int32_t shift_x;
  std::int32_t shift_y;
  float fill;
};

// The instant of rife_constants and warp_blend is not in their push: it is a parameter word
// (Recorder::parameter), bound after their buffers.
struct RifeConstantsPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t planes;  // 11, or 7: the instant alone (v2, or rife_time)
};

struct WarpPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t flow_width;
  std::uint32_t flow_height;
  std::uint32_t area_x;
  std::uint32_t area_y;
  std::uint32_t area_width;
  std::uint32_t area_height;
  std::uint32_t keep_poses;
  std::uint32_t has_previous;
  std::uint32_t pan_lock;
  std::uint32_t at_instant;
};

struct PanPush {
  std::uint32_t width;
  std::uint32_t height;
};

struct RifeFramesPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t padded_width;
  std::uint32_t padded_height;
  std::uint32_t left;
  std::uint32_t top;
  float black;
  std::uint32_t replicate;
};

// gmfss_splat (planes: those of the source) and gmfss_normalize (those of the output). The instant of
// gmfss_splat and gmfss_time is a parameter word.
struct GmfssSplatPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t planes;
};

struct GmfssTimePush {
  std::uint32_t count;
};

struct GmfssRatiosPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t moved;  // 0: the previous pair was held, its motion is not read
};

struct GmfssPosePush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t square;  // points of the ratios under a point of the motion, along an axis
  std::uint32_t side;
};

struct RgbPairPush {
  std::uint32_t width;
  std::uint32_t height;
  float levels;
  float kr;
  float kb;
};

struct FlowMaxPush {
  std::uint32_t plane_width;
  std::uint32_t plane_height;
  std::uint32_t area_x;
  std::uint32_t area_y;
  std::uint32_t area_width;
  std::uint32_t area_height;
};

struct FrameStatsPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t transfer;  // kernels::FrameTransfer
};

static_assert(sizeof(RgbWindowPush) == 28 && sizeof(RifeConstantsPush) == 12);
static_assert(sizeof(RifeFramesPush) == 32 && sizeof(RgbPairPush) == 20 && sizeof(FlowMaxPush) == 24);
static_assert(sizeof(WarpPush) == 48);
static_assert(sizeof(PanPush) == 8 && sizeof(GmfssSplatPush) == 12 && sizeof(GmfssTimePush) == 4);
static_assert(sizeof(GmfssRatiosPush) == 12 && sizeof(GmfssPosePush) == 16);

// Constants 0 to 5 of yuv.glsl: format, matrix, range, bytes per sample, interleaved chroma, 4:2:0 chroma,
// taken from kernels::info.
std::array<std::uint32_t, 6> yuv_constants(kernels::Format format, kernels::Matrix matrix,
                                           kernels::Range range);

// Known enumerations: InputMismatch otherwise.
Done check_color(const ColorSpec& color);
Done check_filter(kernels::Filter filter);

// A weight table frozen into the recording.
struct WeightViews {
  BufferView start;
  BufferView weights;
  std::uint32_t taps = 0;
};
std::expected<WeightViews, Refusal> record_weights(Recorder& recorder, const WeightTable& table);

// What ingest needs beyond the frame, for both ingestions: the tables of the chroma's two passes, the
// constants and the chroma's size. 4:4:4 has no table: the views are left empty.
struct IngestPlan {
  WeightViews x;
  WeightViews y;
  std::array<std::uint32_t, 9> constants;
  std::uint32_t chroma_width;
  std::uint32_t chroma_height;
};
std::expected<IngestPlan, Refusal> plan_ingest(Recorder& recorder, kernels::Format format,
                                               const ColorSpec& color, kernels::Filter filter,
                                               const TensorView& dst);
// Whether the rows of a tensor go by four elements: its width, and where it starts in its buffer.
bool by_fours(const TensorView& tensor);
// Launches the named shader, in its "_f16" variant if variant is F16. subgroup_size: the required subgroup
// size (PipelineDesc), 0 for the driver's.
Done run(PipelineCache& pipelines, Recorder& recorder, std::string_view shader, Precision variant,
         std::span<const std::uint32_t> constants, std::span<const BufferView> buffers,
         std::span<const VkImageView> images, std::span<const std::byte> push,
         std::array<std::uint32_t, 3> groups, DispatchOrder order = DispatchOrder::AfterPrevious,
         std::uint32_t subgroup_size = 0);
// Like run, for a shader without a binding, which reaches its buffers by the addresses of its push block
// (Recorder::dispatch_reaching).
Done run_reaching(PipelineCache& pipelines, Recorder& recorder, std::string_view shader,
                  std::span<const std::uint32_t> constants, const Reached& reached,
                  std::span<const std::byte> push, std::array<std::uint32_t, 3> groups,
                  std::uint32_t subgroup_size = 0);
// Like run, for a shader that samples images between their texels (PipelineDesc::linear): its buffers, the
// images that it writes, then those that it samples, all of the same set (ImageSet::key).
struct Textures {
  std::uintptr_t key = Recording::kImageAccess;
  std::span<const VkImageView> stored;
  std::span<const VkImageView> sampled;
  bool zeros_outside = false;  // PipelineDesc::zeros_outside
};
Done run_textured(PipelineCache& pipelines, Recorder& recorder, std::string_view shader, Precision variant,
                  std::span<const std::uint32_t> constants, std::span<const BufferView> buffers,
                  const Textures& images, std::span<const std::byte> push,
                  std::array<std::uint32_t, 3> groups, DispatchOrder order = DispatchOrder::AfterPrevious,
                  std::uint32_t subgroup_size = 0);
// Like run, for a shader that reads sampled images (the planes of a decoded frame): no storage image, sampled
// at the bindings that follow the buffers.
Done run_planes(PipelineCache& pipelines, Recorder& recorder, std::string_view shader, Precision variant,
                std::span<const std::uint32_t> constants, std::span<const BufferView> buffers,
                std::span<const VkImageView> sampled, std::span<const std::byte> push,
                std::array<std::uint32_t, 3> groups);

}  // namespace kirari::gpu::vk::detail
