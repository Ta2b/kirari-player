// The pair of GMFSS Fortuna Union on the Vulkan backend with its networks cut out (onnx/gmfss_pair_pieces.h):
// the input and the outputs of the whole graph, which the stage (upscale_gmfss.cpp) does not tell apart.
// Four networks of convolutions, each a NetEngine, and between them the kernels of GmfssFlow: GMFlow's
// attentions, which the graph does by products of matrices of tens of megabytes, need no more than their
// tokens. The first two take one image: a pair that follows the last one only encodes its second image, and
// takes from the last pair what that one made of the first.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_steps.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/gmfss.h"
#include "onnx/gmfss_pair_pieces.h"

namespace kirari::gpu::vk {

class GmfssPairEngine final : public Engine {
 public:
  // The sets of tensors whose recordings are kept: the stage alternates two, and three banks of features.
  static constexpr std::size_t kMaxSteps = 8;

  // pieces: the networks of key, loaded; net: the rest of the pair. Refused: InputMismatch (a piece of
  // another shape, or that does not write the features by pixel), those of choose_flow and of the recordings.
  static std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DeviceProfile& profile,
      const GmfssPiecesKey& key, std::vector<std::unique_ptr<VulkanEngine>> pieces, const GmflowNet& net);
  ~GmfssPairEngine() override;
  GmfssPairEngine(const GmfssPairEngine&) = delete;
  GmfssPairEngine& operator=(const GmfssPairEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  bool next_gmfss_pair(bool follows) override { return follows_ = follows && last_.has_value(); }
  // Which kernels GMFlow has, for the log (ChosenFlow).
  const std::string& flow_kernels() const { return flow_kernels_; }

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
  // shape), those of the recordings and of the queue.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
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

  GmfssPairEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines)
      : context_(context),
        memory_(memory),
        pipelines_(pipelines),
        steps_(context.destroyed(), kMaxSteps),
        handovers_(context.destroyed(), kMaxSteps) {}
  void name_tensors();
  std::expected<std::unique_ptr<Steps>, Refusal> make_steps(const decltype(Steps::io)& io);
  Done submit(BackendQueue& queue, onnx::GmfssPiece piece, std::span<const BufferView> inputs,
              std::span<const BufferView> outputs);
  // The networks of image `side` of the frames.
  Done encode(BackendQueue& queue, const BufferView& frames, std::size_t side, const Image& image);
  Done hand_over(BackendQueue& queue, const Image& from, const Image& to);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  std::unique_ptr<GmfssFlow> flow_;
  std::string flow_kernels_;
  // GmfssFlow::record_flow, whatever the tensors.
  std::array<std::unique_ptr<Recording>, GmfssFlow::kFlowParts> flow_parts_;
  int height_ = 0;  // of the fusion
  int width_ = 0;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
  std::vector<Shape> shapes_;  // of the outputs
  RecordingSets<Steps> steps_;
  RecordingSets<Handover> handovers_;
  RetiredRecordings retired_;
  std::optional<Image> last_;  // the second image of the last pair, whose features the flow still holds
  bool follows_ = false;
};

}  // namespace kirari::gpu::vk
