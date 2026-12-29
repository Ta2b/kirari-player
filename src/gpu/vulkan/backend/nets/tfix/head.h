// The confidence head of fused TemporalFix computed by a kernel of the engine, in one launch for several
// supports, instead of a piece of the split, whose three layers exchange their feature maps through buffers,
// one support at a time.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/tfix/steps.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

enum class TfixHeadKernel : std::uint8_t {
  Halves,    // shaders/tfix_fused_head.comp
  Matrices,  // shaders/tfix_fused_head_matrix.comp
  Teams,     // shaders/tfix_fused_head_teams.comp, on the matrices of device/matrix_lanes.h
};
// The kernel of a device.
struct TfixHeadCut {
  TfixHeadKernel kernel = TfixHeadKernel::Halves;
  bool weights_columns = false;                   // the tiles of Matrices stored in columns
  bool cells_in_columns = false;                  // Matrices, under KIRARI_HEAD_COLUMNS: weights_columns too
  std::uint32_t groups = 64;                      // that share the rows of a launch
  net::MatrixForm form = net::MatrixForm::Whole;  // on matrices
  std::uint32_t cells = 4;                        // of Halves, across a strip: 4, or 7 in 48 KB
  BufferView scratch;  // what the emulated form shares, too much for a CPU driver: kTfixHeadScratch per group
};
inline constexpr VkDeviceSize kTfixHeadScratch = 49'920;

// Nothing when no kernel runs on this device or takes this head: its piece stays.
std::optional<TfixHeadCut> tfix_head_cut(const net::Target& target, const net::ConvConfidence& head);

// The weights in the order in which the kernel reads them; after them, what bends its first two layers (the
// slope, or bend_of() for Teams) and the last bias. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> tfix_head_weights(const net::ConvConfidence& head,
                                                        const TfixHeadCut& cut);

// The confidence of the supports first, first + 1… (kernels::tfix_head_supports) from their input, that
// record_tfix_fused_conf has left in the zone.
Done record_tfix_fused_head(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window, int first,
                            const TakenWeights& weights, const TfixHeadCut& cut);

}  // namespace kirari::gpu::vk
