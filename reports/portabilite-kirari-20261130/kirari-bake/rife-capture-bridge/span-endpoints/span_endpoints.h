#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <ncnn/command.h>
#include <ncnn/net.h>
#include <string_view>
#include <vector>

namespace kirari::bake {

// Garder les vues et l'extracteur jusqu'au retrait de la soumission et de ses consommateurs.
struct SpanEndpoint {
  ncnn::VkMat input_f32;
  ncnn::VkMat output_f32;
  ncnn::VkMat output_f16;
  std::unique_ptr<ncnn::Extractor> extractor;
  std::map<std::string_view, ncnn::VkMat> intermediates;
  std::vector<std::unique_ptr<ncnn::Extractor>> part_extractors;
};

class SpanEndpoints {
 public:
  SpanEndpoints(const ncnn::VulkanDevice* device, ncnn::VkAllocator& blob, ncnn::VkAllocator& staging,
                const std::filesystem::path& package_path, const std::filesystem::path& shader_dir);
  ~SpanEndpoints();
  SpanEndpoints(const SpanEndpoints&) = delete;
  SpanEndpoints& operator=(const SpanEndpoints&) = delete;

  // first_channel est 0 (A) ou 3 (B). La vue de sortie commence à l'index 0 de output_f16.
  // Le slot doit être vide. Cet appel enregistre le travail du GPU sans soumettre ni lire sur l'hôte.
  void record(ncnn::VkCompute& command, const ncnn::VkMat& pair, unsigned first_channel, SpanEndpoint& slot);
  std::size_t part_count() const;
  void record_part(std::size_t part, ncnn::VkCompute& command, const ncnn::VkMat& pair,
                   unsigned first_channel, SpanEndpoint& slot);

 private:
  struct Impl;
  std::unique_ptr<Impl> d_;
};

}  // namespace kirari::bake
