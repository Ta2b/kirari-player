#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/pipeline.h>

#include "../../adopt-device/kirari_adopt.h"
#include "../../kirari_context_probe.h"

namespace {
namespace fs = std::filesystem;
constexpr int kWidth = 480, kHeight = 272, kC = 32, kLayers = 8;
constexpr int kElements = kWidth * kHeight * kC, kWeightWords = 9 * kC * kC / 2;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <typename T>
std::vector<T> load(const fs::path& path, std::size_t count) {
  std::vector<T> data(count);
  std::ifstream in(path, std::ios::binary);
  require(static_cast<bool>(in.read(reinterpret_cast<char*>(data.data()),
                                    static_cast<std::streamsize>(count * sizeof(T)))) &&
              in.peek() == std::char_traits<char>::eof(),
          "taille de l’entrée de sonde incorrecte");
  return data;
}

std::vector<std::uint32_t> module(const fs::path& path) {
  const auto size = fs::file_size(path);
  require(size >= 20 && size <= 4 * 1024 * 1024 && size % 4 == 0, "taille du module SPIR-V incorrecte");
  auto words = load<std::uint32_t>(path, size / sizeof(std::uint32_t));
  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(words.data(), size, info) == 0 && info.binding_count == 5 &&
              info.specialization_count == 2 && info.push_constant_count == 0 &&
              std::all_of(info.binding_types, info.binding_types + 5, [](int type) { return type == 1; }),
          "interface des résiduels SPIR-V différente");
  return words;
}

void parity(const ncnn::Mat& data, const std::uint16_t* expected, unsigned layer) {
  require(!data.empty() && data.elemsize == 2 && data.w == kElements, "activation GPU incomplète");
  const auto* actual = static_cast<const std::uint16_t*>(data.data);
  const auto ordered = [](std::uint16_t word) {
    return (word & 0x8000U) ? 0x8000U - (word & 0x7fffU) : 0x8000U + word;
  };
  unsigned different = 0, above_one = 0, max_ulp = 0;
  double sum = 0, max_abs = 0;
  for (int i = 0; i < kElements; ++i) {
    require((actual[i] & 0x7c00U) != 0x7c00U && (expected[i] & 0x7c00U) != 0x7c00U,
            "activation GPU ou CUDA non finie");
    const auto a = ordered(actual[i]), b = ordered(expected[i]);
    const auto ulp = a > b ? a - b : b - a;
    different += actual[i] != expected[i];
    above_one += ulp > 1;
    max_ulp = std::max(max_ulp, ulp);
    const auto difference = std::abs(static_cast<double>(std::bit_cast<_Float16>(actual[i])) -
                                     static_cast<double>(std::bit_cast<_Float16>(expected[i])));
    sum += difference;
    max_abs = std::max(max_abs, difference);
  }
  std::cout << "layer=" << layer << " words=" << kElements << " differing=" << different
            << " above_one_ulp=" << above_one << " max_ulp=" << max_ulp
            << " max_abs=" << max_abs << " mae=" << sum / kElements << '\n';
}

void execute(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& shader,
             const fs::path& fixture, const fs::path& activation, bool same_input) {
  auto input = load<std::uint16_t>(fixture / "activation.f16", kElements);
  // Les noms des quatre slots sont ceux de la sonde CUDA déjà authentifiée.
  auto references = load<std::uint16_t>(fixture / "accumulated.f16", kLayers * kElements);
  auto weights = load<std::uint32_t>(fixture / "cuda_weights.u32", kLayers * kWeightWords);
  auto epilogue = load<float>(fixture / "bias.f32", kLayers * 2 * kC);

  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  ncnn::Pipeline pipeline(device);
  pipeline.set_local_size_xyz(128, 1, 1);
  std::vector<ncnn::vk_specialization_type> specs(2);
  specs[0].u32 = kWidth;
  specs[1].u32 = kHeight;
  require(pipeline.create(shader.data(), shader.size() * sizeof(shader[0]), specs) == 0,
          "création du pipeline résiduel refusée");

  std::array<ncnn::Mat, kLayers> actual;
  std::vector<ncnn::VkMat> views(5);
  std::array<ncnn::VkMat, kLayers> outputs;
  ncnn::VkCompute commands(device);
  commands.record_clone(ncnn::Mat(kElements, input.data(), 2U), views[0], opt);
  for (unsigned layer = 0; layer < kLayers; ++layer) {
    if (layer != 0) {
      if (same_input)
        commands.record_clone(ncnn::Mat(kElements, references.data() + (layer - 1) * kElements, 2U), views[0], opt);
      else
        views[0] = outputs[layer - 1];
    }
    commands.record_clone(ncnn::Mat(kWeightWords, weights.data() + layer * kWeightWords, 4U), views[1], opt);
    commands.record_clone(ncnn::Mat(kC, epilogue.data() + layer * 2 * kC, 4U), views[2], opt);
    commands.record_clone(ncnn::Mat(kC, epilogue.data() + layer * 2 * kC + kC, 4U), views[3], opt);
    outputs[layer] = ncnn::VkMat(kElements, 2U, &blob);
    views[4] = outputs[layer];
    require(std::none_of(views.begin(), views.end(), [](const ncnn::VkMat& view) { return view.empty(); }),
            "allocation d’activation ou de poids refusée");
    const ncnn::Mat dispatch(128 * 15, 68, 1, static_cast<void*>(nullptr));
    const auto before = commands.pending_dispatch_total();
    commands.record_pipeline(&pipeline, views, {}, {}, dispatch);
    require(commands.pending_dispatch_total() - before == 15 * 68, "dispatch résiduel absent");
  }
  for (unsigned layer = 0; layer < kLayers; ++layer) commands.record_clone(outputs[layer], actual[layer], opt);
  require(commands.submit_and_wait() == 0, "soumission des résiduels refusée");

  std::cout << "mode=" << (same_input ? "entrées CUDA" : "enchaîné") << '\n';
  for (unsigned layer = 0; layer < kLayers; ++layer)
    parity(actual[layer], references.data() + layer * kElements, layer);
  require(!fs::exists(activation), "sortie d’activation déjà présente");
  std::ofstream out(activation, std::ios::binary);
  require(static_cast<bool>(out.write(static_cast<const char*>(actual.back().data), kElements * 2)),
          "écriture de l’activation finale impossible");
}
}  // namespace

int main(int argc, char** argv) {
  using namespace kirari::ncnn_portable;
  try {
    require(argc >= 3, "usage : check_gpu spv --verify-spv | spv scalar|coop chain|same fixture activation.f16");
    const auto words = module(argv[1]);
    if (argc == 3 && std::string_view(argv[2]) == "--verify-spv") {
      std::cout << "interface résiduelle : 5 tampons, 2 spécialisations\n";
      return 0;
    }
    require(argc == 6, "arguments de sonde résiduelle invalides");
    const std::string_view variant = argv[2], mode = argv[3];
    require((variant == "scalar" || variant == "coop") && (mode == "chain" || mode == "same"),
            "variante ou mode résiduel inconnu");
    const bool cooperative = variant == "coop";
    const KirariContextProbe host(cooperative ? ProbeMatrix::Fp16M16N16K16 : ProbeMatrix::Disabled);
    require(host.render().name == "NVIDIA GeForce RTX 4070 Ti", "GPU différent de la capture CUDA");
    {
      const auto adopted = adopt_context(host.render(), {true, false, cooperative}, QueueUse::Exclusive);
      require(adopted.has_value(), "adoption NCNN refusée");
      struct Borrowed {
        ~Borrowed() { ncnn::destroy_gpu_instance(); }
      } borrowed;
      execute(*adopted, words, argv[4], argv[5], mode == "same");
    }
    host.prove_queue_alive();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
