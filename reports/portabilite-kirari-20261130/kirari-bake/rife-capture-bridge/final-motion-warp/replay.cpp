#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/pipeline.h>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../../adopt-device/kirari_adopt.h"
#include "../../kirari_context_probe.h"

namespace {

namespace fs = std::filesystem;
constexpr int kWidth = 1920;
constexpr int kActiveHeight = 1080;
constexpr int kMotionHeight = 1088;
constexpr int kTop = 4;
constexpr int kBlock = 16;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

std::vector<std::uint32_t> read_shader(const char* path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  require(size >= 20 && size <= 65536 && size % 4 == 0, "taille SPIR-V incorrecte");
  std::vector<std::uint32_t> shader(static_cast<std::size_t>(size) / sizeof(std::uint32_t));
  in.seekg(0);
  require(in.read(reinterpret_cast<char*>(shader.data()), size) && shader.front() == 0x07230203,
          "lecture SPIR-V impossible");
  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(shader.data(), shader.size() * sizeof(shader[0]), info) == 0 &&
              info.specialization_count == 14 && info.push_constant_count == 0 && info.binding_count == 5 &&
              std::all_of(info.binding_types, info.binding_types + 5, [](int type) { return type == 1; }),
          "interface SPIR-V du warp incorrecte");
  return shader;
}

ncnn::Mat read_input(const char* path, int channels) {
  ncnn::Mat host(kWidth, kMotionHeight, channels, sizeof(std::uint16_t), 1);
  require(!host.empty() && host.cstep == static_cast<std::size_t>(kWidth * kMotionHeight),
          "entrée FP16 non contiguë");
  std::ifstream in(path, std::ios::binary);
  const auto bytes = static_cast<std::streamsize>(host.total() * sizeof(std::uint16_t));
  require(in.read(static_cast<char*>(host.data), bytes) && in.peek() == std::char_traits<char>::eof(),
          "fichier d'entrée FP16 incorrect");
  return host;
}

void write_rgb(const fs::path& path, const ncnn::Mat& result, int repeat) {
  require(!result.empty() && result.dims == 3 && result.w == kWidth * repeat &&
              result.h == kActiveHeight * repeat && result.c == 3 && result.elempack == 1 &&
              result.elemsize == sizeof(std::uint16_t),
          "format de sortie RGB différent");
  const auto pixels = static_cast<std::size_t>(result.w * result.h);
  std::ofstream out(path, std::ios::binary);
  for (int c = 0; c < result.c; ++c) {
    const auto channel = result.channel(c);
    const auto* words = static_cast<const std::uint16_t*>(channel.data);
    require(std::all_of(words, words + pixels, [](std::uint16_t b) { return b <= 0x3c00U || b == 0x8000U; }),
            "pixel empoisonné, non fini ou RGB hors [0,1]");
    require(std::all_of(words + pixels, words + result.cstep, [](std::uint16_t b) { return b == 0x7e00U; }),
            "bourrage de sortie modifié");
    out.write(reinterpret_cast<const char*>(words), static_cast<std::streamsize>(pixels * sizeof(words[0])));
  }
  out.close();
  require(out.good(), "écriture RGB impossible");
}

void run(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& shader,
         const std::array<ncnn::Mat, 3>& input, const fs::path& out) {
  require(device->info.support_fp16_storage(), "stockage FP16 absent");
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  std::array<ncnn::VkMat, 3> gpu;
  std::array<ncnn::VkMat, 2> gpu_rgb;
  std::array<ncnn::Mat, 2> rgb;
  std::array<ncnn::Pipeline, 2> pipeline{ncnn::Pipeline(device), ncnn::Pipeline(device)};
  ncnn::VkCompute commands(device);
  for (std::size_t i = 0; i < input.size(); ++i) {
    commands.record_clone(input[i], gpu[i], opt);
    require(!gpu[i].empty() && gpu[i].cstep == input[i].cstep && gpu[i].elempack == 1 &&
                gpu[i].elemsize == sizeof(std::uint16_t),
            "vue GPU FP16 différente de l'entrée");
  }

  const auto source_step = static_cast<std::uint32_t>(gpu[0].cstep);
  const auto motion_step = static_cast<std::uint32_t>(gpu[1].cstep);
  for (std::size_t index = 0; index < rgb.size(); ++index) {
    const auto repeat = static_cast<int>(index + 1);
    const int width = kWidth * repeat;
    const int height = kActiveHeight * repeat;
    ncnn::Mat poison(width, height, 3, sizeof(std::uint16_t), 1);
    require(!poison.empty(), "allocation de sortie FP16 impossible");
    std::fill_n(static_cast<std::uint16_t*>(poison.data), poison.total(), 0x7e00);
    commands.record_clone(poison, gpu_rgb[index], opt);
    require(!gpu_rgb[index].empty() && gpu_rgb[index].cstep == poison.cstep, "sortie Vulkan indisponible");
    const std::array<std::uint32_t, 14> params{static_cast<std::uint32_t>(width),
                                               static_cast<std::uint32_t>(height),
                                               kWidth,
                                               motion_step,
                                               0,
                                               kTop,
                                               kWidth,
                                               kActiveHeight,
                                               source_step,
                                               source_step,
                                               kTop * kWidth,
                                               3 * source_step + kTop * kWidth,
                                               static_cast<std::uint32_t>(gpu_rgb[index].cstep),
                                               static_cast<std::uint32_t>(repeat)};
    std::vector<ncnn::vk_specialization_type> specs(params.size());
    for (std::size_t i = 0; i < params.size(); ++i) specs[i].u32 = params[i];
    pipeline[index].set_local_size_xyz(kBlock, kBlock, 1);
    require(pipeline[index].create(shader.data(), shader.size() * sizeof(shader[0]), specs) == 0,
            "création du pipeline Slang refusée");
    const ncnn::Mat dispatcher(width, height, static_cast<void*>(nullptr));
    const auto before = commands.pending_dispatch_total();
    commands.record_pipeline(&pipeline[index], {gpu[0], gpu[0], gpu[1], gpu[2], gpu_rgb[index]}, {}, {},
                             dispatcher);
    require(commands.pending_dispatch_total() > before, "dispatch final absent");
    commands.record_clone(gpu_rgb[index], rgb[index], opt);
  }
  require(commands.submit_and_wait() == 0, "soumission Vulkan impossible");
  require(fs::create_directory(out), "dossier de sortie déjà présent ou inaccessible");
  write_rgb(out / "warp1.f16", rgb[0], 1);
  write_rgb(out / "warp2.f16", rgb[1], 2);
  std::cout
      << "warps=2 soumissions=1 flow_mask_copy_between_dispatches=0 stockage=f16 x2_virtual_nearest=1\n";
}

}  // namespace

int main(int argc, char** argv) {
  using namespace kirari::ncnn_portable;
  try {
    require(argc == 6 || (argc == 3 && std::string_view(argv[2]) == "--verify-spv"),
            "usage : replay shader.spv [--verify-spv | pair.f16 flow.f16 mask.f16 directory]");
    const auto shader = read_shader(argv[1]);
    if (argc == 3) {
      std::cout << "NCNN : 14 spécialisations, 5 tampons, aucune constante poussée\n";
      return 0;
    }
    const std::array input{read_input(argv[2], 11), read_input(argv[3], 4), read_input(argv[4], 1)};
    const KirariContextProbe host;
    const auto& render = host.render();
    require(render.pci_vendor == kirari::pci::kNvidia && render.name == "NVIDIA GeForce RTX 4070 Ti",
            "appareil de la sonde différent de la RTX cible");
    {
      const auto adopted = adopt_context(render, {true, false, false}, QueueUse::Exclusive);
      require(adopted.has_value(), "adoption du contexte de calcul impossible");
      struct BorrowedInstance {
        ~BorrowedInstance() { ncnn::destroy_gpu_instance(); }
      } instance;
      run(*adopted, shader, input, argv[5]);
    }
    host.prove_queue_alive();
    std::cout << "device=borrowed_kirari_vkdevice file_kirari_valide_apres_arret_ncnn=1\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
