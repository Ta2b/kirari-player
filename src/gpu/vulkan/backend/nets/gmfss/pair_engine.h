// The pair of GMFSS on the Vulkan backend with its networks cut out (onnx/gmfss_pair_pieces.h,
// onnx/neuflow_pieces.h): the input and the outputs of the whole graph, which the stage (upscale_gmfss.cpp)
// does not tell apart. Its FeatureNet and its MetricNet, each a NetEngine, and between them the network of
// the motion (motion.h), whose attentions and correlations, tens to hundreds of megabytes in the graph, need
// no more than their tokens. What reads an image takes one at a time: a pair that follows the last one only
// encodes its second image, and takes from the last pair what that one made of the first.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/nets/gmfss/motion.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk {

class GmfssPairEngine final : public Engine {
 public:
  // The sets of tensors whose recordings are kept: the stage alternates two, and three banks of features.
  static constexpr std::size_t kMaxSteps = 8;

  // The networks around the motion's.
  struct Networks {
    std::unique_ptr<VulkanEngine> encode;
    std::unique_ptr<VulkanEngine> metric;
  };
  // For a height × width fusion. Refused: InputMismatch (features in planes), those of the recordings.
  static std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> create(VkContext& context,
                                                                         MemoryAllocator& memory,
                                                                         PipelineCache& pipelines, int height,
                                                                         int width, Networks networks,
                                                                         std::unique_ptr<GmfssMotion> motion);
  ~GmfssPairEngine() override;
  GmfssPairEngine(const GmfssPairEngine&) = delete;
  GmfssPairEngine& operator=(const GmfssPairEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  bool next_gmfss_pair(bool follows) override { return follows_ = follows && last_.has_value(); }
  const GmfssMotion& motion() const { return *motion_; }

  // The outputs, in the order of output_names(): half0, half1, then for each side feature{k}_1, source{k}_2
  // and source{k}_3, by pixel (GmfssFusionEngine reads them), then motion{k}_1 to motion{k}_3.
  enum Output : std::size_t {
    kHalf0,
    kHalf1,
    kFeatures,
    kMotions = kFeatures + 6,
    kOutputs = kMotions + 6,
  };

  // frames (1 × 6 × 2h × 2w) and the fourteen outputs. Refused: InputMismatch (a tensor of another type or
  // shape), those of the recordings and of the queue. Its steps go to the
  // clock, which may be null.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, StageClock* clock, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);

 private:
  // What the pair gives of one image: the halved one, then the three levels of its features.
  using Image = std::array<BufferView, 1 + kernels::kGmfssLevels>;

  // What our kernels do on a set of tensors: the halved images, then the motions.
  struct Steps {
    std::array<BufferView, 2 + 2 * kernels::kGmfssLevels> io{};
    std::unique_ptr<Recording> motion;
    std::unique_ptr<Recording> metric;
    void retire(RetiredRecordings& retired) {
      retired.retire(std::move(motion));
      retired.retire(std::move(metric));
    }
  };
  // The second image of the last pair becomes the first one: its tensors, then those that this pair gives,
  // which are often the same ones (bind_feature_views, upscale_gmfss.cpp).
  struct Handover {
    std::array<BufferView, 2 * std::tuple_size_v<Image>> io{};
    std::unique_ptr<Recording> copies;
    void retire(RetiredRecordings& retired) { retired.retire(std::move(copies)); }
  };

  GmfssPairEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, int height,
                  int width, Networks networks, std::unique_ptr<GmfssMotion> motion)
      : context_(context),
        memory_(memory),
        pipelines_(pipelines),
        networks_(std::move(networks)),
        motion_(std::move(motion)),
        height_(height),
        width_(width),
        steps_(context.destroyed(), kMaxSteps),
        handovers_(context.destroyed(), kMaxSteps) {}
  void name_tensors();
  std::expected<std::unique_ptr<Steps>, Refusal> make_steps(const decltype(Steps::io)& io);
  // The networks of image `side` of the frames.
  Done encode(BackendQueue& queue, const BufferView& frames, std::size_t side, const Image& image);
  Done hand_over(BackendQueue& queue, const Image& from, const Image& to);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  Networks networks_;
  std::unique_ptr<GmfssMotion> motion_;
  int height_;  // of the fusion
  int width_;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
  std::vector<Shape> shapes_;  // of the outputs
  RecordingSets<Steps> steps_;
  RecordingSets<Handover> handovers_;
  RetiredRecordings retired_;
  std::optional<Image> last_;  // the second image of the last pair, whose features the motion still holds
  bool follows_ = false;
};

}  // namespace kirari::gpu::vk
