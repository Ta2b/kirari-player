// The input of each block of fused DistilDRBA and its first Conv in one launch, on the cooperative matrices
// that a driver spreads over the lanes, as the glues of the CUDA engine do: NVIDIA's
// (shaders/drba_fused_glue_teams.comp, device/matrix_lanes.h), or Mesa's on RDNA 4
// (shaders/drba_fused_glue_columns.comp, net::Target::matrix_columns_held). On the other devices, the glues
// of nets/drba/fused_engine.h.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/drba/textures.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::vk {

// The device has these matrices, and room for the largest of these launches: those of NVIDIA's driver, or by
// half columns.
bool drba_glue_teams(const net::Target& target);
bool drba_glue_columns(const net::Target& target);

// How the kernel is cut on a device.
struct DrbaGlueCut {
  bool columns = false;       // drba_fused_glue_columns.comp
  std::uint32_t feeders = 1;  // subgroups that sample the input, beside one for sixteen outputs
  std::uint32_t groups = 32;  // that share the rows of the output
  net::MatrixForm form = net::MatrixForm::Whole;
};
// For a first Conv of `channels` outputs.
DrbaGlueCut drba_glue_cut(const net::Target& target, int channels);

// The channels of an input whose sums a launch makes.
enum class DrbaGluePart : std::uint8_t {
  Images,   // the three images and their encodings: sums kept from one instant to the next
  Instant,  // those that depend on the instant, added to the kept sums: the output
};
// The weights of a part in the order of the kernel, by columns or by teams, then the biases and the slope.
// Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> drba_glue_weights(const net::ConvHead& head, DrbaGluePart part,
                                                        bool columns);
// The bytes of the sums kept for block k and `channels` outputs; height and width: of the images.
std::int64_t drba_glue_kept_bytes(int k, int height, int width, int channels);

// A part of the glue of block k, image 0 of the trio in slot first. Images: writes kept, the other two
// unused. Instant: writes head, the output in Nhwc16, from kept, from the instant in pair01 and from what
// block k-1 found.
struct DrbaGlueBuffers {
  BufferView kept;
  BufferView pair01;
  BufferView head;
};
Done record_drba_fused_glue_teams(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                                  int k, DrbaGluePart part, unsigned first, const DrbaGlueBuffers& buffers,
                                  const TakenWeights& weights, const DrbaGlueCut& cut,
                                  DispatchOrder order = DispatchOrder::AfterPrevious);

// The glues of the three blocks, with their weights and the sums that they keep.
class DrbaGlues {
 public:
  // heads: the first Conv of each block; height and width: of the images. Refusal: ShapeInvalid, those of the
  // allocations.
  static std::expected<DrbaGlues, Refusal> create(VkContext& context, MemoryAllocator& memory,
                                                  const net::Target& target,
                                                  std::span<const net::ConvHead> heads, int height,
                                                  int width);

  int channels(int k) const { return at(k).instant.channels; }
  // For new images: the sums that their instants share, of the three blocks.
  Done record_images(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                     unsigned first) const;
  // Then, for each instant, into head.
  Done record_instant(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures, int k,
                      unsigned first, const BufferView& pair01, const BufferView& head) const;

 private:
  struct Block {
    DrbaGlueCut cut;
    DrbaGlueCut images_cut;
    TakenWeights images;
    TakenWeights instant;
    Buffer kept;
  };
  const Block& at(int k) const { return blocks_[static_cast<std::size_t>(k)]; }

  std::vector<Block> blocks_;
};

}  // namespace kirari::gpu::vk
