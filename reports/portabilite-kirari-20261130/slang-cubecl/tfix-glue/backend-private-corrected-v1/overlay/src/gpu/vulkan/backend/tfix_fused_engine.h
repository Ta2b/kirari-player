#pragma once

#include "gpu/vulkan/backend/tfix_fused_contract.h"
#include "gpu/vulkan/backend/vulkan_backend.h"

namespace kirari::gpu::vk {

inline constexpr std::array<std::string_view, 9> kTfixVkShaders = {
    "tfix_vk_pool", "tfix_vk_pyramid", "tfix_vk_first",    "tfix_vk_glue", "tfix_vk_conf_full",
    "tfix_vk_conf", "tfix_vk_blend",   "tfix_vk_half_out", "tfix_vk_flow"};

// Les mêmes ports que l'encodeur et la fenêtre CUDA : un encodeur par nouvelle image et sept
// vues RGB + sept vues de traits/pyramides pour la fenêtre, sans imposer leur contiguïté.
class TfixFusedVkEngine final : public Engine {
 public:
  static std::expected<std::unique_ptr<TfixFusedVkEngine>, Refusal> create(
      VulkanBackend& owner, PipelineCache& pipelines, prepare::TfixRole role,
      std::vector<std::unique_ptr<VulkanEngine>> pieces);
  ~TfixFusedVkEngine() override;
  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  bool owned_by(const VulkanBackend& backend) const { return &owner_ == &backend; }
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                       std::span<Tensor> outputs);

 private:
  TfixFusedVkEngine(VulkanBackend& owner, prepare::TfixRole role) : owner_(owner), role_(role) {}
  std::expected<std::unique_ptr<Recording>, Refusal> record(std::size_t shader, std::vector<BufferView> views,
                                                            std::span<const std::uint32_t> shape,
                                                            std::uint32_t words, bool linear2d);
  std::expected<std::unique_ptr<Recording>, Refusal> record_flow_glue(std::vector<BufferView> views,
                                                                      std::span<const std::uint32_t> shape,
                                                                      std::uint32_t flow_words,
                                                                      std::uint32_t glue_words);
  Done piece(BackendQueue& queue, std::size_t i, BufferView in, BufferView out);
  Done submit(BackendQueue& queue, std::unique_ptr<Recording> r);
  VulkanBackend& owner_;
  prepare::TfixRole role_;
  std::optional<Buffer> zone_, conf_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  std::array<const Pipeline*, kTfixVkShaders.size()> pipelines_{};
  std::vector<std::string> inputs_, outputs_;
  RetiredRecordings retired_;  // les enregistrements non rejoués vivent jusqu'à leur timeline
};

}  // namespace kirari::gpu::vk
