// The fusion of GMFSS Fortuna Union on the Vulkan backend with its networks cut out
// (onnx/gmfss_fusion_pieces.h): what the pair wrote, then an instant, to the image at that instant. The IFNet
// makes a first image from the two half images (nets/gmfss/ifnet.h); the splats that the whole graph takes as
// inputs are part of it (nets/gmfss/splats.h); the GridNet, a NetEngine, makes the image of them. The same
// tensors as CUDA's (gpu/nvidia/nets/gmfss/engine.h).
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/gmfss/ifnet.h"
#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/backend/nets/gmfss/splats.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "onnx/gmfss_fusion_pieces.h"

namespace kirari::gpu::vk {

class GmfssFusionEngine final : public Engine {
 public:
  // The sets of tensors whose recordings are kept: those of the stage's two pairs, with the features that a
  // pair takes from the one before it, six in turn; as many with the motions that keep the poses.
  static constexpr std::size_t kMaxSteps = 16;
  // The instants that may wait on the queue, each in a recording of its own.
  static constexpr std::size_t kMaxInstants = 8;

  // The networks of a key: the blocks of its IFNet, with the layers that our kernels make, and its GridNet,
  // with the names of its tensors.
  struct Networks {
    std::array<GmfssIfnet::Block, GmfssIfnet::kBlocks> ifnet;
    std::unique_ptr<VulkanEngine> grid;
    onnx::GmfssFusionTensors names;
  };
  // Refused: InputMismatch (a GridNet of other shapes, or that does not read the features by pixel), those of
  // GmfssIfnet::create and of GmfssSplats::create.
  static std::expected<std::unique_ptr<GmfssFusionEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const net::Target& target,
      const GmfssPiecesKey& key, Networks networks);
  ~GmfssFusionEngine() override;
  GmfssFusionEngine(const GmfssFusionEngine&) = delete;
  GmfssFusionEngine& operator=(const GmfssFusionEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  bool next_instant(float t) override {
    instant_ = t;
    return true;
  }

  // What a side pushes, by name: its image, its features and its motions at the three levels. The first side,
  // then the second one.
  enum Input : std::size_t {
    kHalf,
    kFeatures,
    kMotions = kFeatures + GmfssSplats::kLevels,
    kSide = kMotions + GmfssSplats::kLevels,
    kInputs = 2 * kSide,
  };

  // The inputs in the order of input_names(), then the image, 1 × 3 × 2h × 2w. Refused: InputMismatch (a
  // tensor of another type or shape), those of the recordings and of the queue. Its steps go to the
  // clock, which may be null.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, StageClock* clock, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);

 private:
  // What a set of tensors has of its own: the texels of its half images, and the splats.
  struct Steps {
    std::array<BufferView, kInputs> io{};
    std::unique_ptr<Recording> texels;
    std::unique_ptr<Recording> splats;
    void retire(RetiredRecordings& retired) {
      retired.retire(std::move(texels));
      retired.retire(std::move(splats));
    }
  };

  GmfssFusionEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines)
      : context_(context), memory_(memory), pipelines_(pipelines), steps_(context.destroyed(), kMaxSteps) {}
  void name_tensors(int height, int width);
  std::expected<std::unique_ptr<Steps>, Refusal> make_steps(std::span<const BufferView> io);
  // A recording that nothing plays any more, for the instant of this call.
  std::expected<Recording*, Refusal> instant();

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  std::unique_ptr<GmfssSplats> splats_;
  std::unique_ptr<GmfssIfnet> ifnet_;
  std::unique_ptr<VulkanEngine> grid_;
  float instant_ = 0.5F;
  std::vector<std::unique_ptr<Recording>> instants_;  // the one played last at the end
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
  std::vector<Shape> shapes_;  // of the inputs, then of the output
  RecordingSets<Steps> steps_;
  RetiredRecordings retired_;
};

}  // namespace kirari::gpu::vk
