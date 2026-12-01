#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
#include "kirari_context_probe.h"
#include "player_boundary.h"
#endif

#include <ncnn/command.h>
#include <ncnn/datareader.h>
#include <ncnn/gpu.h>
#include <ncnn/layer.h>
#include <ncnn/net.h>
#include <ncnn/pipeline.h>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

constexpr int kWidth = 7;
constexpr int kHeight = 5;
constexpr int kChannels = 3;
constexpr int kPlane = kWidth * kHeight;
constexpr int kThreads = 64;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

std::vector<std::uint32_t> read_shader(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto size = file.tellg();
  require(size >= 20 && size % 4 == 0, "taille SPIR-V invalide");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / 4);
  file.seekg(0);
  require(static_cast<bool>(file.read(reinterpret_cast<char*>(words.data()), size)),
          "lecture SPIR-V impossible");
  require(words.front() == 0x07230203, "signature SPIR-V invalide");
  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(words.data(), words.size() * sizeof(words[0]), info) == 0 &&
              info.specialization_count == 4 && info.binding_count == 1 && info.binding_types[0] == 1 &&
              info.push_constant_count == 0,
          "interface SPIR-V refusée par NCNN");
  return words;
}

void create_stage(ncnn::Pipeline& pipeline, const std::vector<std::uint32_t>& shader, std::uint32_t stride,
                  bool consume) {
  std::vector<ncnn::vk_specialization_type> specs(4);
  specs[0].u32 = stride;
  specs[1].u32 = kPlane;
  specs[2].u32 = kChannels;
  specs[3].u32 = consume;
  pipeline.set_local_size_xyz(kThreads, 1, 1);
  require(pipeline.create(shader.data(), shader.size() * sizeof(shader[0]), specs) == 0,
          "création du pipeline Slang impossible");
}

ncnn::Option fp32_options() {
  ncnn::Option opt;
  opt.use_vulkan_compute = true;
  opt.lightmode = true;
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
  return opt;
}

void verify_output(const ncnn::Mat& output) {
  require(!output.empty() && output.dims == 3 && output.w == kWidth && output.h == kHeight &&
              output.c == kChannels && output.elempack == 1 && output.elemsize == sizeof(float),
          "format du résultat CPU inattendu");
  for (int c = 0; c < kChannels; ++c) {
    const float* plane = output.channel(c);
    for (int i = 0; i < kPlane; ++i) {
      const auto expected = static_cast<float>(std::max((c * kPlane + i) % 17 - 8, 0) * 3 + c * 5 + 1);
      if (plane[i] != expected) {
        std::cerr << "canal=" << c << " index=" << i << " attendu=" << expected << " observé=" << plane[i]
                  << '\n';
        throw std::runtime_error("écart à l'oracle CPU");
      }
    }
  }
}

void run(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& shader, bool extractor_path) {
  // Les références commandées sont détruites avant les allocateurs et l'appareil.
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  auto opt = fp32_options();
  opt.blob_vkallocator = &blob;
  opt.workspace_vkallocator = &blob;
  opt.staging_vkallocator = &staging;

  // Forcer une sous-allocation à offset non nul et exercer le pas de plan NCNN.
  const ncnn::VkMat guard(4, sizeof(float), 1, &blob);
  ncnn::VkMat input(kWidth, kHeight, kChannels, sizeof(float), 1, &blob);
  require(!guard.empty() && !input.empty() && input.buffer() == guard.buffer() &&
              input.buffer_offset() > guard.buffer_offset() && input.cstep > kPlane && input.cstep % 4 == 0,
          "sous-allocation FP32 avec bourrage des plans indisponible");

  ncnn::Pipeline producer(device);
  ncnn::Pipeline consumer(device);
  const auto stride = static_cast<std::uint32_t>(input.cstep);
  create_stage(producer, shader, stride, false);
  create_stage(consumer, shader, stride, true);

  // Le graphe témoin garde la référence du producteur pendant Extractor::extract.
  ncnn::Net net;
  const auto relu_deleter = [&opt](ncnn::Layer* layer) {
    if (layer) {
      layer->destroy_pipeline(opt);
      delete layer;
    }
  };
  std::unique_ptr<ncnn::Layer, decltype(relu_deleter)> relu(nullptr, relu_deleter);
  if (extractor_path) {
    net.opt = opt;
    net.set_vulkan_device(device);
    require(net.load_param_mem("7767517\n2 2\nInput input 0 1 in\nReLU relu 1 1 in out\n") == 0,
            "chargement du graphe NCNN impossible");
    const unsigned char no_weights[] = {0, 0, 0, 0};
    const unsigned char* weights = no_weights;
    const ncnn::DataReaderFromMemory reader(weights);
    require(net.load_model(reader) == 0, "initialisation du graphe NCNN impossible");
  } else {
    relu.reset(ncnn::create_layer_vulkan("ReLU"));
    require(relu && relu->support_vulkan && relu->support_inplace, "ReLU Vulkan indisponible");
    relu->vkdev = device;
    require(relu->load_param(ncnn::ParamDict{}) == 0 && relu->create_pipeline(opt) == 0,
            "initialisation de ReLU Vulkan impossible");
  }

  ncnn::VkMat dispatch;
  dispatch.w = static_cast<int>(input.cstep) * kChannels;
  dispatch.h = 1;
  dispatch.c = 1;
  ncnn::Mat output;
  ncnn::VkMat result;
  ncnn::VkCompute commands(device);
  commands.record_pipeline(&producer, {input}, {}, dispatch);
  // Le compteur NCNN cumule les groupes de travail de chaque dispatch.
  const auto producer_groups = commands.pending_dispatch_total();
  const auto slang_groups = static_cast<std::uint64_t>((dispatch.w + kThreads - 1) / kThreads);
  require(producer_groups == slang_groups, "groupes du producteur Slang inattendus");
  if (extractor_path) {
    auto extractor = net.create_extractor();
    require(extractor.input("in", input) == 0 && extractor.extract("out", result, commands) == 0,
            "exécution du graphe NCNN impossible");
  } else {
    require(relu->forward_inplace(input, commands, opt) == 0, "exécution de ReLU Vulkan impossible");
    result = input;
  }
  require(!result.empty() && result.dims == 3 && result.w == kWidth && result.h == kHeight &&
              result.c == kChannels && result.elempack == 1 && result.elemsize == sizeof(float) &&
              result.cstep == input.cstep,
          "format de la sortie Vulkan inattendu");
  const bool same_view = input.buffer() == result.buffer() && input.buffer_offset() == result.buffer_offset();
  require(same_view != extractor_path, "identité de la vue Vulkan inattendue");
  const auto before_consumer = commands.pending_dispatch_total();
  require(before_consumer > producer_groups, "aucun groupe de travail ReLU enregistré");
  commands.record_pipeline(&consumer, {result}, {}, dispatch);
  const auto all_groups = commands.pending_dispatch_total();
  require(all_groups - before_consumer == slang_groups, "groupes du consommateur Slang inattendus");
  commands.record_clone(result, output, opt);
  require(commands.pending_dispatch_total() == all_groups,
          "lecture finale avec traitement de conversion inattendu");
  require(commands.submit_and_wait() == 0, "soumission de la chaîne Vulkan impossible");
  verify_output(output);

  std::cout << "mode=" << (extractor_path ? "extractor" : "inplace") << " gpu=\""
            << device->info.device_name() << "\" largeur=" << kWidth << " hauteur=" << kHeight
            << " canaux=" << kChannels << " cstep=" << input.cstep
            << " offset_entree_octets=" << input.buffer_offset()
            << " offset_sortie_octets=" << result.buffer_offset() << " meme_vue=" << same_view
            << " dispatches=3 groupes=" << all_groups << " soumissions_chaine=1 lectures_cpu=1"
            << " oracle_exact=" << kPlane * kChannels << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 2 && argc <= 4,
            "usage : zero_copy_probe shader.spv [--verify-spv | index_gpu [extractor]]");
    const auto shader = read_shader(argv[1]);
    if (argc == 3 && std::string_view(argv[2]) == "--verify-spv") {
      std::cout << "interface NCNN validée sur CPU, constantes=4 buffers=1\n";
      return 0;
    }
    int gpu = 0;
    if (argc >= 3) {
      const std::string_view index(argv[2]);
      const auto [end, error] = std::from_chars(index.data(), index.data() + index.size(), gpu);
      require(error == std::errc{} && end == index.data() + index.size() && gpu >= 0, "index GPU invalide");
    }
    const bool extractor = argc == 4 && std::string_view(argv[3]) == "extractor";
    require(argc < 4 || extractor, "mode inconnu");
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
    kirari::ncnn_portable::KirariContextProbe host;
    host.prove_queue_alive();
    const auto& render = host.render();
    require(render.pci_vendor == kirari::pci::kNvidia && render.name == "NVIDIA GeForce RTX 4070 Ti",
            "device Kirari différent du GPU de la sonde");
    const auto& vk = *render.vulkan;
    const ncnn::BorrowedVulkanContext borrowed{
        .get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(vk.get_instance_proc_addr),
        .instance = static_cast<VkInstance>(vk.instance),
        .physical_device = static_cast<VkPhysicalDevice>(vk.physical_device),
        .device = static_cast<VkDevice>(vk.device),
        .queue = static_cast<VkQueue>(host.queue()),
        .api_version = vk.api_version,
        .queue_family = vk.compute.family,
        .queue_index = vk.compute.index,
        .storage_buffer_16_bit_access = VK_FALSE,
        .uniform_and_storage_buffer_16_bit_access = VK_FALSE,
        .shader_float16 = VK_FALSE,
        .queue_context = nullptr,
        .lock_queue = nullptr,
        .unlock_queue = nullptr};
    require(ncnn::adopt_gpu_instance(borrowed) == 0, "adoption du contexte Kirari refusée");
#else
    require(ncnn::create_gpu_instance() == 0, "initialisation de Vulkan impossible");
#endif
    {
      struct GpuInstance {
        ~GpuInstance() { ncnn::destroy_gpu_instance(); }
      } instance;
      require(gpu < ncnn::get_gpu_count(), "GPU introuvable");
      const auto* device = ncnn::get_gpu_device(gpu);
      require(device && device->is_valid(), "appareil Vulkan invalide");
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
      require(kirari::ncnn_portable::validate_context(render, device->vkdevice()).empty(),
              "le VkDevice de NCNN diffère de celui de Kirari");
#endif
      run(device, shader, extractor);
    }
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
    host.prove_queue_alive();
    std::cout << "vkdevice_emprunte=1 file_kirari_valide_apres_arret_ncnn=1\n";
#endif
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
