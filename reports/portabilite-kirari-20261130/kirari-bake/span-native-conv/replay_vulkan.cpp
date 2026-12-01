#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/pipeline.h>
#include <string_view>

#include "../adopt-device/kirari_adopt.h"
#include "../kirari_context_probe.h"
#include "fixture.h"

namespace {
using namespace kirari::bake::span::c1;

template <class T>
ncnn::Mat view(std::vector<T>& values) {
  require(values.size() <= INT32_MAX, "tampon trop grand pour la sonde");
  return ncnn::Mat(static_cast<int>(values.size()), values.data(), sizeof(T), 1);
}

std::vector<std::uint32_t> shader(const fs::path& path) {
  const auto bytes = fs::file_size(path);
  require(bytes >= 20 && bytes <= 256 * 1024 && bytes % 4 == 0, "taille SPIR-V incorrecte");
  auto code = load<std::uint32_t>(path, bytes / 4);
  require(code[0] == 0x07230203, "signature SPIR-V incorrecte");
  ncnn::ShaderInfo info{};
  require(
      ncnn::resolve_shader_info(code.data(), bytes, info) == 0 &&
          static_cast<std::size_t>(info.binding_count) == kBindings && info.push_constant_count == 5 &&
          info.specialization_count == 0 &&
          std::all_of(info.binding_types, info.binding_types + kBindings, [](int type) { return type == 1; }),
      "interface SPIR-V différente du contrat NCNN");
  return code;
}

void run(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& code, Fixture& data,
         const fs::path& path) {
  require(device && device->is_valid() && device->info.vendor_id() == 0x10de &&
              device->info.device_id() == 0x2782 && device->info.support_fp16_storage(),
          "GPU Vulkan/FP16 du banc invalide");
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  ncnn::Pipeline pipeline(device);
  pipeline.set_local_size_xyz(64, 1, 1);
  require(pipeline.create(code.data(), code.size() * sizeof(code[0]), {}) == 0, "création du pipeline");

  const std::array input{view(data.source),
                         view(data.seed),
                         view(data.weights),
                         view(data.bias),
                         view(data.mask)
#ifdef SPAN_GATE
                             ,
                         view(data.skip),
                         view(data.attention),
                         view(data.attention_bias)
#endif
  };
  std::vector<ncnn::VkMat> gpu(input.size());
  ncnn::VkCompute commands(device);
  for (std::size_t i = 0; i < input.size(); ++i) commands.record_clone(input[i], gpu[i], opt);
  for (std::size_t i = 0; i < gpu.size(); ++i) {
    require(!gpu[i].empty(), "allocation d'une vue Vulkan impossible");
    for (std::size_t j = 0; j < i; ++j) {
      if (gpu[i].buffer() != gpu[j].buffer()) continue;
      const auto a = gpu[i].buffer_offset(), b = gpu[j].buffer_offset();
      const auto len_a = input[i].total() * input[i].elemsize;
      const auto len_b = input[j].total() * input[j].elemsize;
      require(a + len_a <= b || b + len_b <= a, "chevauchement des vues");
    }
  }
  std::vector<ncnn::vk_constant_type> constants(5);
  const auto& p = data.params;
  constants[0].u32 = p.width;
  constants[1].u32 = p.height;
  constants[2].u32 = p.row_begin;
  constants[3].u32 = p.row_end;
  constants[4].u32 = p.use_mask;
  const ncnn::Mat dispatcher(static_cast<int>(p.width * 64), static_cast<int>(group_rows(p, data.sizes)),
                             static_cast<void*>(nullptr));
  commands.record_pipeline(&pipeline, gpu, {}, constants, dispatcher);
  std::array<ncnn::Mat, kBindings> returned;
  for (std::size_t i = 0; i < gpu.size(); ++i) commands.record_clone(gpu[i], returned[i], opt);
  require(commands.submit_and_wait() == VK_SUCCESS, "échec de soumission");
  for (std::size_t i = 0; i < returned.size(); ++i) {
    require(!returned[i].empty() && returned[i].total() == input[i].total() &&
                returned[i].elemsize == input[i].elemsize,
            "lecture Vulkan incomplète");
    if (i != 1)
      require(std::memcmp(returned[i].data, input[i].data, input[i].total() * input[i].elemsize) == 0,
              "une entrée en lecture seule a changé");
  }
  save(path, returned[1].data, input[1].total() * input[1].elemsize);
  std::cout << "mots=" << input[1].total() << " read_only=1\n";
}

struct Instance {
  ~Instance() { ncnn::destroy_gpu_instance(); }
};
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 4 || argc == 5,
          "usage : replay_vulkan SHADER FIXTURE --verify-spv | SHADER FIXTURE --borrowed SORTIE");
  const auto code = shader(argv[1]);
  auto data = fixture(argv[2]);
  if (argc == 4 && std::string_view(argv[3]) == "--verify-spv") {
    std::cout << "stockage=" << kBindings << " push=5 mots=" << data.sizes.image_elements << '\n';
    return 0;
  }
  require(argc == 5 && std::string_view(argv[3]) == "--borrowed" && !fs::exists(argv[4]),
          "mode explicite et nouvelle sortie requis");
  using namespace kirari::ncnn_portable;
  const KirariContextProbe context;
  {
    auto adopted = adopt_context(context.render(), {true, false, false}, QueueUse::Exclusive);
    if (!adopted) throw std::runtime_error(std::string(adopted.error()));
    const Instance ncnn;
    run(*adopted, code, data, argv[4]);
  }
  context.prove_queue_alive();
  std::cout << "file_kirari_valide_apres_arret_ncnn=1\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
