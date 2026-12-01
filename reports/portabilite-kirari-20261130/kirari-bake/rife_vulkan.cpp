#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/layer.h>
#include <ncnn/net.h>
#include <ncnn/pipeline.h>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
#include "adopt-device/kirari_adopt.h"
#include "kirari_context_probe.h"
#endif

namespace {

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

int number(std::string_view text, int minimum, int maximum) {
  int value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  require(error == std::errc{} && end == text.data() + text.size() && value >= minimum && value <= maximum,
          "argument entier hors bornes");
  return value;
}

std::vector<std::uint32_t> read_shader(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto size = file.tellg();
  require(size >= 20 && size <= 65536 && size % 4 == 0, "taille SPIR-V incorrecte");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / sizeof(std::uint32_t));
  file.seekg(0);
  require(static_cast<bool>(file.read(reinterpret_cast<char*>(words.data()), size)) && words[0] == 0x07230203,
          "lecture SPIR-V impossible");
  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(words.data(), words.size() * sizeof(words[0]), info) == 0 &&
              info.specialization_count == 8 && info.push_constant_count == 0 && info.binding_count == 3 &&
              info.binding_types[0] == 1 && info.binding_types[1] == 1 && info.binding_types[2] == 1,
          "interface SPIR-V GridSample différente");
  return words;
}

bool valid_fp32(const ncnn::VkMat& view) {
  return !view.empty() && view.dims == 3 && view.n == 1 && view.elempack == 1 &&
         view.elemsize == sizeof(float) && view.w > 0 && view.h > 0 && view.c > 0 &&
         view.cstep >= static_cast<std::size_t>(view.w) * static_cast<std::size_t>(view.h) &&
         view.cstep <= UINT32_MAX / static_cast<std::uint32_t>(view.c);
}

using Layout = std::array<std::uint32_t, 8>;

// Le témoin enregistre les graphes sur un seul thread. Les couches réutilisent un pipeline par disposition.
struct GridRuntime {
  const ncnn::VulkanDevice* device;
  const std::vector<std::uint32_t>& shader;
  std::vector<std::pair<Layout, std::unique_ptr<ncnn::Pipeline>>> pipelines;
  unsigned recorded = 0;

  ncnn::Pipeline* pipeline(const Layout& layout) {
    for (const auto& [key, existing] : pipelines) {
      if (key == layout) return existing.get();
    }
    auto built = std::make_unique<ncnn::Pipeline>(device);
    std::vector<ncnn::vk_specialization_type> specs(layout.size());
    for (std::size_t i = 0; i < specs.size(); ++i) specs[i].u32 = layout[i];
    built->set_local_size_xyz(32, 8, 1);
    if (built->create(shader.data(), shader.size() * sizeof(shader[0]), specs) != 0) return nullptr;
    return pipelines.emplace_back(layout, std::move(built)).second.get();
  }
};

class GridSample final : public ncnn::Layer {
 public:
  explicit GridSample(GridRuntime& runtime) : runtime_(runtime) {
    one_blob_only = false;
    support_inplace = false;
    support_vulkan = true;
    support_vulkan_packing = false;
  }

  int load_param(const ncnn::ParamDict& params) override {
    return params.get(0, -1) == 1 && params.get(1, -1) == 2 && params.get(2, -1) == 1 &&
                   params.get(3, -1) == 1
               ? 0
               : -1;
  }

  int forward(const std::vector<ncnn::VkMat>& inputs, std::vector<ncnn::VkMat>& outputs,
              ncnn::VkCompute& command, const ncnn::Option& opt) const override {
    if (inputs.size() != 2 || outputs.size() != 1 || vkdev != runtime_.device || !valid_fp32(inputs[0]) ||
        !valid_fp32(inputs[1]) || inputs[1].c != 2 || !opt.blob_vkallocator)
      return -1;
    const auto& source = inputs[0];
    const auto& grid = inputs[1];
    auto& output = outputs[0];
    output.create(grid.w, grid.h, source.c, sizeof(float), 1, opt.blob_vkallocator);
    if (!valid_fp32(output)) return -100;
    const Layout layout{static_cast<std::uint32_t>(source.w),     static_cast<std::uint32_t>(source.h),
                        static_cast<std::uint32_t>(source.cstep), static_cast<std::uint32_t>(output.w),
                        static_cast<std::uint32_t>(output.h),     static_cast<std::uint32_t>(output.cstep),
                        static_cast<std::uint32_t>(grid.cstep),   static_cast<std::uint32_t>(output.c)};
    auto* pipeline = runtime_.pipeline(layout);
    if (!pipeline) return -1;
    const auto before = command.pending_dispatch_total();
    command.record_pipeline(pipeline, {source, grid, output}, {}, output);
    if (command.pending_dispatch_total() <= before) return -1;
    ++runtime_.recorded;
    return 0;
  }

 private:
  GridRuntime& runtime_;
};

std::size_t audit(const ncnn::Net& net, const ncnn::VulkanDevice* device, unsigned expected_grid_layers) {
  require(net.opt.use_vulkan_compute && net.vulkan_device() == device, "contexte NCNN différent");
  std::size_t count = 0;
  unsigned grids = 0;
  for (const auto* layer : net.layers()) {
    require(layer != nullptr, "couche NCNN absente");
    if (layer->type == "Input") continue;
    if (!layer->support_vulkan || layer->vkdev != device || (layer->featmask & (1 << 4))) {
      std::cerr << "Repli CPU refusé : " << layer->type << ' ' << layer->name << '\n';
      throw std::runtime_error("couche hors Vulkan");
    }
    if (layer->type == "GridSample") {
      require(dynamic_cast<const GridSample*>(layer) != nullptr, "GridSample Slang non chargé");
      ++grids;
    }
    ++count;
  }
  require(grids == expected_grid_layers, "nombre de couches GridSample différent");
  return count;
}

ncnn::Mat read_input(const char* path, int width, int height) {
  static_assert(std::endian::native == std::endian::little);
  ncnn::Mat result(width, height, 11, sizeof(float), 1);
  require(!result.empty(), "allocation CPU impossible");
  std::ifstream file(path, std::ios::binary);
  for (int c = 0; c < result.c; ++c) {
    float* channel = result.channel(c);
    const auto plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    require(static_cast<bool>(file.read(reinterpret_cast<char*>(channel), plane * sizeof(float))),
            "entrée f32 tronquée");
    std::fill(channel + plane, channel + result.cstep, 0.0F);
  }
  require(file.peek() == std::char_traits<char>::eof(), "données d'entrée excédentaires");
  return result;
}

void write_output(const char* path, const ncnn::Mat& output, int width, int height) {
  require(!output.empty() && output.dims == 3 && output.w == width && output.h == height && output.c == 3 &&
              output.n == 1 && output.elempack == 1 && output.elemsize == sizeof(float),
          "disposition de sortie RIFE différente");
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  for (int c = 0; c < output.c; ++c) {
    const float* channel = output.channel(c);
    file.write(reinterpret_cast<const char*>(channel),
               static_cast<std::streamsize>(width) * height * sizeof(float));
  }
  file.close();
  require(static_cast<bool>(file), "écriture du résultat impossible");
}

void run(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& shader, const ncnn::Mat& input,
         unsigned expected_grid_layers, const char* param, const char* weights, const char* result_path,
         bool direct_convolution) {
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  GridRuntime runtime{device, shader, {}, 0};
  ncnn::Net net;
  auto& opt = net.opt;
  opt.num_threads = 1;
  opt.use_vulkan_compute = true;
  opt.use_packing_layout = false;
  opt.use_fp16_storage = false;
  opt.use_fp16_packed = false;
  opt.use_fp16_arithmetic = false;
  opt.use_fp16_uniform = false;
  opt.use_bf16_storage = false;
  opt.use_bf16_packed = false;
  opt.use_int8_inference = false;
  opt.use_int8_storage = false;
  opt.use_int8_packed = false;
  opt.use_int8_arithmetic = false;
  opt.use_int8_uniform = false;
  if (direct_convolution) {
    opt.use_winograd_convolution = false;
    opt.use_sgemm_convolution = false;
    opt.use_cooperative_matrix = false;
  }
  opt.blob_vkallocator = &blob;
  opt.workspace_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  net.set_vulkan_device(device);
  require(net.register_custom_layer(
              "GridSample",
              [](void* data) -> ncnn::Layer* { return new GridSample(*static_cast<GridRuntime*>(data)); },
              nullptr, &runtime) == 0,
          "enregistrement de GridSample Slang refusé");
  require(net.load_param(param) == 0, "paramètres NCNN refusés");
  (void)audit(net, device, expected_grid_layers);
  require(net.load_model(weights) == 0, "poids NCNN refusés");
  const auto layers = audit(net, device, expected_grid_layers);
  require(net.input_indexes().size() == 1 && net.output_indexes().size() == 1,
          "contrat d'entrées et sorties RIFE différent");

  auto extractor = net.create_extractor();
  extractor.set_blob_vkallocator(&blob);
  extractor.set_workspace_vkallocator(&blob);
  extractor.set_staging_vkallocator(&staging);
  ncnn::VkMat input_gpu, output_gpu;
  ncnn::Mat result;
  ncnn::VkCompute command(device);
  command.record_clone(input, input_gpu, opt);
  require(valid_fp32(input_gpu) && extractor.input("in0", input_gpu) == 0, "entrée Vulkan refusée");
  require(extractor.extract("out0", output_gpu, command) == 0 && valid_fp32(output_gpu),
          "sortie Vulkan refusée");
  require(runtime.recorded == expected_grid_layers, "nombre de GridSample exécutés différent");
  const auto groups = command.pending_dispatch_total();
  require(groups > 0, "graphe RIFE Vulkan vide");
  command.record_clone(output_gpu, result, opt);
  require(command.pending_dispatch_total() == groups, "conversion inattendue à la lecture");
  require(command.submit_and_wait() == 0, "soumission RIFE refusée");
  write_output(result_path, result, input.w, input.h);
  std::cout << "{\"vulkan_layers\":" << layers << ",\"slang_grid_dispatches\":" << runtime.recorded
            << ",\"slang_pipelines\":" << runtime.pipelines.size() << ",\"recorded_groups\":" << groups
            << ",\"chain_submissions\":1,\"output_readbacks\":1,\"direct_convolution\":"
            << (direct_convolution ? "true" : "false") << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 10 || (argc == 11 && std::string_view(argv[10]) == "--direct-convolution"),
            "usage: rife_vulkan INDEX H W GRID_COUNT PARAM BIN SPV INPUT OUTPUT [--direct-convolution]");
    const auto gpu = number(argv[1], 0, 15);
    const auto height = number(argv[2], 1, 2160);
    const auto width = number(argv[3], 1, 3840);
    const auto grids = static_cast<unsigned>(number(argv[4], 8, 10));
    const auto shader = read_shader(argv[7]);
    const auto input = read_input(argv[8], width, height);
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
    kirari::ncnn_portable::KirariContextProbe host;
    host.prove_queue_alive();
    const auto adopted = kirari::ncnn_portable::adopt_context(host.render(), {false, false, false},
                                                              kirari::ncnn_portable::QueueUse::Exclusive);
    require(adopted.has_value(), "adoption du contexte de calcul Kirari refusée");
#else
    require(ncnn::create_gpu_instance() == 0, "initialisation GPU refusée");
#endif
    {
      struct Instance {
        ~Instance() { ncnn::destroy_gpu_instance(); }
      } instance;
      require(gpu < ncnn::get_gpu_count(), "indice GPU indisponible");
      const auto* device = ncnn::get_gpu_device(gpu);
      require(device && device->is_valid() && device->info.vendor_id() == 0x10de &&
                  std::string_view(device->info.device_name()) == "NVIDIA GeForce RTX 4070 Ti",
              "GPU de qualification différent");
      run(device, shader, input, grids, argv[5], argv[6], argv[9], argc == 11);
    }
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
    host.prove_queue_alive();
#endif
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
