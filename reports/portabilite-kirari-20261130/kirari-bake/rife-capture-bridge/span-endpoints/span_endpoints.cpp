#include "span_endpoints.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <fstream>
#include <map>
#include <ncnn/gpu.h>
#include <ncnn/layer.h>
#include <ncnn/pipeline.h>
#include <span>
#include <stdexcept>
#include <vector>

#include "span_partitions.h"

namespace kirari::bake {
namespace {

constexpr int kWidth = 1920;
constexpr int kHeight = 1080;
constexpr int kPadded = 1088;
constexpr std::uint32_t kTop = 4;
constexpr int kChannels = 3;
constexpr int kSpanLayers = 79;
namespace parts = kirari::ncnn_portable::span_partitions;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

std::uint32_t stride(const ncnn::VkMat& mat) {
  require(mat.cstep >= static_cast<std::size_t>(mat.w) * static_cast<std::size_t>(mat.h) &&
              mat.cstep <= UINT32_MAX / 11U,
          "pas de plan SPAN invalide");
  return static_cast<std::uint32_t>(mat.cstep);
}

bool matches(const ncnn::VkMat& mat, int w, int h, int c, std::size_t bytes) {
  return !mat.empty() && mat.n == 1 && mat.dims == 3 && mat.w == w && mat.h == h && mat.c == c &&
         mat.elempack == 1 && mat.elemsize == bytes;
}

class Stage {
 public:
  Stage(const ncnn::VulkanDevice* device, const std::filesystem::path& path, int specializations)
      : device_(device) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    require(size >= 20 && size <= 65536 && size % 4 == 0, "taille SPIR-V SPAN invalide");
    words_.resize(static_cast<std::size_t>(size) / sizeof(words_[0]));
    in.seekg(0);
    require(in.read(reinterpret_cast<char*>(words_.data()), size) && words_.front() == 0x07230203,
            "lecture SPIR-V SPAN impossible");
    ncnn::ShaderInfo info{};
    require(ncnn::resolve_shader_info(words_.data(), words_.size() * sizeof(words_[0]), info) == 0 &&
                info.specialization_count == specializations && info.push_constant_count == 0 &&
                info.binding_count == 2 && info.binding_types[0] == 1 && info.binding_types[1] == 1,
            "interface Slang SPAN différente");
  }

  void record(ncnn::VkCompute& cmd, std::span<const std::uint32_t> params, const ncnn::VkMat& in,
              const ncnn::VkMat& out) {
    const std::vector<std::uint32_t> key(params.begin(), params.end());
    auto it = pipelines_.find(key);
    if (it == pipelines_.end()) {
      auto pipeline = std::make_unique<ncnn::Pipeline>(device_);
      pipeline->set_local_size_xyz(32, 8, 1);
      std::vector<ncnn::vk_specialization_type> specs(params.size());
      for (std::size_t i = 0; i < specs.size(); ++i) specs[i].u32 = params[i];
      require(pipeline->create(words_.data(), words_.size() * sizeof(words_[0]), specs) == 0,
              "création du pipeline Slang SPAN impossible");
      it = pipelines_.emplace(key, std::move(pipeline)).first;
    }
    const auto groups = cmd.pending_dispatch_total();
    cmd.record_pipeline(it->second.get(), {in, out}, {}, out);
    require(cmd.pending_dispatch_total() > groups, "dispatch Slang SPAN absent");
  }

 private:
  const ncnn::VulkanDevice* device_;
  std::vector<std::uint32_t> words_;
  std::map<std::vector<std::uint32_t>, std::unique_ptr<ncnn::Pipeline>> pipelines_;
};

int audit(const ncnn::Net& net, const ncnn::VulkanDevice* device, std::size_t inputs, std::size_t outputs) {
  require(net.opt.use_vulkan_compute && net.vulkan_device() == device &&
              net.input_indexes().size() == inputs && net.output_indexes().size() == outputs,
          "interface NCNN SPAN invalide");
  int count = 0;
  for (const auto* layer : net.layers()) {
    require(layer != nullptr, "couche SPAN manquante");
    if (layer->type == "Input") continue;
    require(layer->support_vulkan && layer->vkdev == device && !(layer->featmask & (1 << 4)),
            "couche SPAN sans chemin Vulkan");
    ++count;
  }
  return count;
}

}  // namespace

struct SpanEndpoints::Impl {
  ncnn::VkAllocator& blob;
  ncnn::Net net;
  std::vector<std::unique_ptr<ncnn::Net>> split;
  Stage crop;
  Stage pack;

  Impl(const ncnn::VulkanDevice* device, ncnn::VkAllocator& blob_allocator, ncnn::VkAllocator& staging,
       const std::filesystem::path& package_path, const std::filesystem::path& shader_dir)
      : blob(blob_allocator),
        crop(device, shader_dir / "span_crop_f32.spv", 8),
        pack(device, shader_dir / "span_pack_f16.spv", 4) {
    require(device && device->is_valid() && device->info.support_fp16_storage(),
            "VkDevice SPAN non qualifié");
    const std::unique_ptr<ncnn::Layer> reshape(ncnn::create_layer_vulkan("Reshape"));
    require(reshape && reshape->support_vulkan, "couche interne Reshape absente du SDK");
    if (std::filesystem::is_regular_file(package_path / "partitions.json")) {
      int layers = 0;
      for (const auto& part : parts::kParts) {
        auto graph = std::make_unique<ncnn::Net>();
        layers += load(*graph, device, staging, package_path / part.folder, part.inputs.size(),
                       part.outputs.size());
        split.push_back(std::move(graph));
      }
      require(layers == kSpanLayers, "paquet partitionné différent du SPAN Balanced qualifié");
    } else {
      require(load(net, device, staging, package_path, 1, 1) == kSpanLayers,
              "paquet différent du SPAN Balanced qualifié");
    }
  }

  int load(ncnn::Net& graph, const ncnn::VulkanDevice* device, ncnn::VkAllocator& staging,
           const std::filesystem::path& package_path, std::size_t inputs, std::size_t outputs) {
    graph.set_vulkan_device(device);
    auto& opt = graph.opt;
    opt.use_vulkan_compute = true;
    opt.lightmode = true;
    opt.use_packing_layout = false;
    opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = opt.use_fp16_uniform = false;
    opt.use_bf16_storage = opt.use_bf16_packed = false;
    opt.use_int8_inference = opt.use_int8_storage = opt.use_int8_packed = opt.use_int8_arithmetic =
        opt.use_int8_uniform = false;
    opt.num_threads = 2;
    opt.blob_vkallocator = opt.workspace_vkallocator = &blob;
    opt.staging_vkallocator = &staging;
    require(graph.load_param((package_path / "model.param").c_str()) == 0, "paramètres SPAN refusés");
    (void)audit(graph, device, inputs, outputs);
    require(graph.load_model((package_path / "model.bin").c_str()) == 0, "poids SPAN refusés");
    return audit(graph, device, inputs, outputs);
  }

  void prepare(ncnn::VkCompute& command, const ncnn::VkMat& pair, unsigned first_channel,
               SpanEndpoint& slot) {
    require((first_channel == 0 || first_channel == 3) &&
                matches(pair, kWidth, kPadded, 11, sizeof(std::uint16_t)),
            "paire source SPAN invalide");
    require(!slot.extractor && slot.input_f32.empty() && slot.output_f32.empty() && slot.output_f16.empty() &&
                slot.part_extractors.empty() && slot.intermediates.empty(),
            "slot SPAN encore occupé");
    slot.input_f32.create(kWidth, kHeight, kChannels, sizeof(float), 1, &blob);
    slot.output_f16.create(2 * kWidth, 2 * kHeight, kChannels, sizeof(std::uint16_t), 1, &blob);
    require(!slot.input_f32.empty() && !slot.output_f16.empty(), "allocation des vues SPAN impossible");
    const std::array<std::uint32_t, 8> crop_params{kWidth, kHeight, kWidth,        stride(pair),
                                                   0,      kTop,    first_channel, stride(slot.input_f32)};
    crop.record(command, crop_params, pair, slot.input_f32);
  }

  void finish(ncnn::VkCompute& command, SpanEndpoint& slot) {
    const std::array<std::uint32_t, 4> pack_params{2 * kWidth, 2 * kHeight, stride(slot.output_f32),
                                                   stride(slot.output_f16)};
    pack.record(command, pack_params, slot.output_f32, slot.output_f16);
  }
};

SpanEndpoints::SpanEndpoints(const ncnn::VulkanDevice* device, ncnn::VkAllocator& blob,
                             ncnn::VkAllocator& staging, const std::filesystem::path& package_path,
                             const std::filesystem::path& shader_dir)
    : d_(std::make_unique<Impl>(device, blob, staging, package_path, shader_dir)) {}

SpanEndpoints::~SpanEndpoints() = default;

void SpanEndpoints::record(ncnn::VkCompute& command, const ncnn::VkMat& pair, unsigned first_channel,
                           SpanEndpoint& slot) {
  require(d_->split.empty(), "le SPAN partitionné exige un enregistrement par partition");
  d_->prepare(command, pair, first_channel, slot);
  slot.extractor = std::make_unique<ncnn::Extractor>(d_->net.create_extractor());
  require(slot.extractor->input("in0", slot.input_f32) == 0, "entrée SPAN NCNN refusée");
  const auto groups = command.pending_dispatch_total();
  const int status = slot.extractor->extract("out0", slot.output_f32, command);
  if (status != 0 || !matches(slot.output_f32, 2 * kWidth, 2 * kHeight, kChannels, sizeof(float)) ||
      command.pending_dispatch_total() <= groups) {
    const auto& output = slot.output_f32;
    throw std::runtime_error(
        std::format("sortie SPAN NCNN invalide : retour {}, rang {}, {}×{}×{}, "
                    "lot {}, pack {}, octets {}, groupes {}→{}",
                    status, output.dims, output.w, output.h, output.c, output.n, output.elempack,
                    output.elemsize, groups, command.pending_dispatch_total()));
  }
  d_->finish(command, slot);
}

std::size_t SpanEndpoints::part_count() const {
  return d_->split.empty() ? 1 : d_->split.size();
}

void SpanEndpoints::record_part(std::size_t index, ncnn::VkCompute& command, const ncnn::VkMat& pair,
                                unsigned first_channel, SpanEndpoint& slot) {
  if (d_->split.empty()) {
    require(index == 0, "indice de partition SPAN hors limites");
    return record(command, pair, first_channel, slot);
  }
  require(index < d_->split.size() && index == slot.part_extractors.size(),
          "ordre des partitions SPAN invalide");
  if (index == 0) {
    d_->prepare(command, pair, first_channel, slot);
    slot.intermediates.emplace("in0", slot.input_f32);
  }
  const auto& part = parts::kParts[index];
  auto extractor = std::make_unique<ncnn::Extractor>(d_->split[index]->create_extractor());
  for (const auto& input : part.inputs) {
    const auto found = slot.intermediates.find(input.name);
    require(found != slot.intermediates.end() && extractor->input(input.name.data(), found->second) == 0,
            "entrée de partition SPAN refusée");
  }
  const auto groups = command.pending_dispatch_total();
  for (const auto& port : part.outputs) {
    auto& output = slot.intermediates[port.name];
    if (extractor->extract(port.name.data(), output, command) != 0 || output.empty() || output.n != 1 ||
        output.dims != 3 || output.w != port.width || output.h != port.height ||
        output.c * output.elempack != port.channels || output.elemsize != sizeof(float) * output.elempack) {
      throw std::runtime_error(std::format("sortie de partition SPAN {} invalide ({})", index, port.name));
    }
  }
  require(command.pending_dispatch_total() > groups, "partition SPAN sans calcul Vulkan");
  slot.part_extractors.push_back(std::move(extractor));
  if (index + 1 == d_->split.size()) {
    slot.output_f32 = slot.intermediates.at("out0");
    require(matches(slot.output_f32, 2 * kWidth, 2 * kHeight, kChannels, sizeof(float)),
            "sortie finale SPAN sans disposition planaire");
    d_->finish(command, slot);
  }
}

}  // namespace kirari::bake
