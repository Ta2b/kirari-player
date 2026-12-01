#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/pipeline.h>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../adopt-device/kirari_adopt.h"
#include "../kirari_context_probe.h"
#include "gate_cat_abi.h"

namespace {
namespace fs = std::filesystem;
using namespace kirari::bake::span;

void require(bool ok, std::string_view why) {
  if (!ok) throw std::runtime_error(std::string(why));
}

template <class T>
std::vector<T> load(const fs::path& path, std::uint64_t entries) {
  const auto size = entries * sizeof(T);
  require(fs::file_size(path) == size, path.string() + " : taille incohérente");
  std::vector<T> result(static_cast<std::size_t>(entries));
  std::ifstream input(path, std::ios::binary);
  require(static_cast<bool>(
              input.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(size))),
          path.string() + " : lecture incomplète");
  return result;
}

std::vector<std::uint32_t> shader(const fs::path& path) {
  const auto bytes = fs::file_size(path);
  require(bytes >= 20 && bytes <= 256 * 1024 && bytes % 4 == 0, "taille SPIR-V incorrecte");
  auto words = load<std::uint32_t>(path, bytes / 4);
  require(words[0] == 0x07230203, "signature SPIR-V incorrecte");

  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(words.data(), static_cast<std::size_t>(bytes), info) == 0 &&
              info.binding_count == 8 && info.push_constant_count == 5 && info.specialization_count == 0 &&
              std::all_of(info.binding_types, info.binding_types + 8, [](int type) { return type == 1; }),
          "interface SPIR-V différente du contrat NCNN");
  return words;
}

struct Fixture {
  GateCatParams params;
  GateCatRanges sizes;
  std::array<ncnn::Mat, 8> host;
};

template <class T>
ncnn::Mat host_buffer(const fs::path& path, std::uint64_t entries) {
  require(entries <= static_cast<std::uint64_t>(std::numeric_limits<int>::max()), "vue NCNN trop grande");
  ncnn::Mat result(static_cast<int>(entries), sizeof(T));
  require(!result.empty() && result.dims == 1 && result.elempack == 1 && result.elemsize == sizeof(T),
          "matrice NCNN hôte invalide");
  const auto data = load<T>(path, entries);
  std::memcpy(result.data, data.data(), data.size() * sizeof(T));
  return result;
}

Fixture fixture(const fs::path& folder) {
  const auto p = load<GateCatParams>(folder / "params.bin", 1).front();
  const auto span = ranges(p);
  require(span.has_value(), "géométrie ou bande invalide");
  const auto words = span->image_elements;
  return {p,
          *span,
          {host_buffer<std::uint16_t>(folder / "c2.f16", words),
           host_buffer<std::uint16_t>(folder / "skip.f16", words),
           host_buffer<std::uint16_t>(folder / "stem.f16", words),
           host_buffer<std::uint16_t>(folder / "first_gate.f16", words),
           host_buffer<std::uint16_t>(folder / "last_relu.f16", words),
           host_buffer<std::uint16_t>(folder / "weights.f16", kWeightElements),
           host_buffer<float>(folder / "bias.f32", kBiasElements),
           host_buffer<std::uint32_t>(folder / "mask.u32", span->mask_words)}};
}

std::size_t size_bytes(const ncnn::Mat& m) {
  return m.total() * m.elemsize;
}

void require_disjoint(const std::vector<ncnn::VkMat>& gpu) {
  for (std::size_t i = 0; i < gpu.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (gpu[i].buffer() == gpu[j].buffer()) {
        const auto first = gpu[i].buffer_offset();
        const auto second = gpu[j].buffer_offset();
        const auto first_bytes = gpu[i].total() * gpu[i].elemsize;
        const auto second_bytes = gpu[j].total() * gpu[j].elemsize;
        require(first + first_bytes <= second || second + second_bytes <= first,
                "tampons Vulkan se chevauchent");
      }
}

void dispatch(ncnn::VkCompute& cmd, const ncnn::Pipeline& pipeline, const std::vector<ncnn::VkMat>& bindings,
              GateCatParams p) {
  const auto shape = ranges(p);
  require(shape.has_value(), "bande de rejeu invalide");
  std::vector<ncnn::vk_constant_type> constants(5);
  constants[0].u32 = p.width;
  constants[1].u32 = p.height;
  constants[2].u32 = p.row_begin;
  constants[3].u32 = p.row_end;
  constants[4].u32 = p.use_mask;
  // NCNN déduit la grille en divisant ce dispatcher par la taille locale.
  const ncnn::Mat dispatcher(static_cast<int>(p.width * kChannels), static_cast<int>(shape->group_rows),
                             static_cast<void*>(nullptr));
  cmd.record_pipeline(&pipeline, bindings, {}, constants, dispatcher);
}

ncnn::Mat run_once(const ncnn::VulkanDevice* device, const ncnn::Pipeline& pipeline, const Fixture& input,
                   const ncnn::Option& opt, bool split_rows) {
  std::vector<ncnn::VkMat> gpu(input.host.size());
  std::array<ncnn::Mat, 8> returned;
  ncnn::VkCompute commands(device);
  for (std::size_t i = 0; i < input.host.size(); ++i) {
    const auto& m = input.host[i];
    commands.record_clone(m, gpu[i], opt);
    require(!gpu[i].empty() && gpu[i].dims == 1 && gpu[i].w == m.w && gpu[i].elemsize == m.elemsize &&
                gpu[i].elempack == 1 && gpu[i].total() == m.total() &&
                gpu[i].buffer_capacity() >= size_bytes(m),
            "la vue Vulkan n'est pas le vecteur scalaire demandé");
  }
  require_disjoint(gpu);
  auto p = input.params;
  if (split_rows) {
    auto begin = p;
    begin.row_end = p.row_begin + 3;
    dispatch(commands, pipeline, gpu, begin);
    p.row_begin = begin.row_end;
  }
  dispatch(commands, pipeline, gpu, p);
  for (std::size_t i = 0; i < gpu.size(); ++i) commands.record_clone(gpu[i], returned[i], opt);
  require(commands.submit_and_wait() == 0, "soumission ou clôture Vulkan en échec");
  for (std::size_t i = 0; i < returned.size(); ++i) {
    require(!returned[i].empty() && returned[i].dims == 1 && returned[i].elempack == 1 &&
                returned[i].elemsize == input.host[i].elemsize &&
                size_bytes(returned[i]) == size_bytes(input.host[i]),
            "téléchargement incomplet");
    if (i != StemAndOutput)
      require(std::memcmp(returned[i].data, input.host[i].data, size_bytes(input.host[i])) == 0,
              "une entrée en lecture seule a changé");
  }
  return returned[StemAndOutput];
}

void run(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& code, const Fixture& input,
         const fs::path& output) {
  require(device && device->is_valid() && device->info.vendor_id() == 0x10de &&
              device->info.device_id() == 0x2782 && device->info.api_version() >= VK_MAKE_VERSION(1, 2, 0) &&
              device->info.support_fp16_storage(),
          "cible RTX 4070 Ti Vulkan 1.2 FP16 attendue");
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  ncnn::Pipeline pipeline(device);
  pipeline.set_local_size_xyz(64, 1, 1);
  require(pipeline.create(code.data(), code.size() * sizeof(code[0]), {}) == 0,
          "création du pipeline impossible");

  auto direct = run_once(device, pipeline, input, opt, false);
  const auto end = input.params.row_end == 0 ? input.params.height : input.params.row_end;
  const bool split = end - input.params.row_begin > 3;
  const auto replay = run_once(device, pipeline, input, opt, split);
  require(std::memcmp(replay.data, direct.data, size_bytes(direct)) == 0, "rejeu par bandes différent");

  std::ofstream out(output, std::ios::binary);
  require(static_cast<bool>(out.write(static_cast<const char*>(direct.data),
                                      static_cast<std::streamsize>(size_bytes(direct)))),
          "écriture du résultat incomplète");
  std::cout << "gpu=" << device->info.device_name() << " passes=2 dispatches=" << (split ? 3 : 2)
            << " mots=" << input.sizes.image_elements << " split_exact=1 readonly_unchanged=1\n";
}

struct NcnnInstance {
  ~NcnnInstance() { ncnn::destroy_gpu_instance(); }
};
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 4 || argc == 5,
          "usage : replay_vulkan SHADER FIXTURE --verify-spv | SHADER FIXTURE --borrowed SORTIE");
  const auto code = shader(argv[1]);
  const auto inputs = fixture(argv[2]);
  if (argc == 4 && std::string_view(argv[3]) == "--verify-spv") {
    std::cout << "stockage=8 push=5 specialisations=0 mots=" << inputs.sizes.image_elements << '\n';
    return 0;
  }
  require(argc == 5 && std::string_view(argv[3]) == "--borrowed" && !fs::exists(argv[4]),
          "mode explicite --borrowed et nouvelle sortie requis");
  using namespace kirari::ncnn_portable;
  const KirariContextProbe context;
  {
    auto adopted = adopt_context(context.render(), {true, false, false}, QueueUse::Exclusive);
    if (!adopted) throw std::runtime_error(std::string(adopted.error()));
    const NcnnInstance ncnn;
    run(*adopted, code, inputs, argv[4]);
  }
  context.prove_queue_alive();
  std::cout << "file_kirari_valide_apres_arret_ncnn=1\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
