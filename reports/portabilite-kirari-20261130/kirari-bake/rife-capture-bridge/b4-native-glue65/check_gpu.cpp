#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include "capture_layout.h"

namespace {
namespace fs = std::filesystem;
using namespace glue65;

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
  require(size >= 20 && size <= 4 * 1024 * 1024 && size % 4 == 0, "taille SPIR-V incorrecte");
  auto words = load<std::uint32_t>(path, size / sizeof(std::uint32_t));
  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(words.data(), size, info) == 0 && info.binding_count == 12 &&
              info.specialization_count == 2 && info.push_constant_count == 0 &&
              std::all_of(info.binding_types, info.binding_types + 12, [](int type) { return type == 1; }),
          "interface SPIR-V de la colle 65 différente");
  return words;
}

bool parity(const ncnn::Mat& data, const std::uint16_t* expected, int count,
            std::string_view name, const fs::path& dump) {
  require(!data.empty() && data.elemsize == 2 && data.w == count, "sortie Vulkan incomplète");
  const auto* actual = static_cast<const std::uint16_t*>(data.data);
  const auto ordered = [](std::uint16_t word) {
    return (word & 0x8000U) ? 0x8000U - (word & 0x7fffU) : 0x8000U + word;
  };
  unsigned different = 0, above_one = 0, max_ulp = 0;
  double sum = 0, max_abs = 0;
  for (int i = 0; i < count; ++i) {
    require((actual[i] & 0x7c00U) != 0x7c00U && (expected[i] & 0x7c00U) != 0x7c00U,
            "sortie Vulkan ou CUDA non finie");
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
  std::cout << name << " words=" << count << " differing=" << different << " above_one_ulp=" << above_one
            << " max_ulp=" << max_ulp << " max_abs=" << max_abs << " mae=" << sum / count << '\n';
  std::ofstream out(dump, std::ios::binary);
  require(static_cast<bool>(out.write(static_cast<const char*>(data.data), count * 2)), "écriture du résultat refusée");
  return different == 0;
}

void execute(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& shader,
             const fs::path& fixture, const fs::path& out) {
  auto input = load<std::uint16_t>(fixture / "activation.f16", kInputWords);
  const auto expected = load<std::uint16_t>(fixture / "accumulated.f16", kNext);
  auto weights = load<std::uint32_t>(fixture / "cuda_weights.u32", kWeights);
  const auto capture = load<std::uint16_t>(fixture / "bias.f32", 2 * kEpilogue + kCompact);
  std::array<float, kEpilogue> epilogue{};
  std::memcpy(epilogue.data(), capture.data(), 4 * kEpilogue);

  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  ncnn::Pipeline pipeline(device);
  pipeline.set_local_size_xyz(128, 1, 1);
  std::vector<ncnn::vk_specialization_type> specs(2);
  specs[0].u32 = kW;
  specs[1].u32 = kH;
  require(pipeline.create(shader.data(), shader.size() * sizeof(shader[0]), specs) == 0,
          "création du pipeline de la colle 65 refusée");

  ncnn::Mat next, flow;
  std::vector<ncnn::VkMat> views(12);
  ncnn::VkCompute commands(device);
  auto* at = input.data();
  for (unsigned i = 0; i < kSources.size(); ++i) {
    commands.record_clone(ncnn::Mat(kSources[i], at, 2U), views[i], opt);
    at += kSources[i];
  }
  commands.record_clone(ncnn::Mat(kWeights, weights.data(), 4U), views[7], opt);
  commands.record_clone(ncnn::Mat(16, epilogue.data(), 4U), views[8], opt);
  commands.record_clone(ncnn::Mat(16, epilogue.data() + 16, 4U), views[9], opt);
  views[10] = ncnn::VkMat(kNext, 2U, &blob);
  views[11] = ncnn::VkMat(kCompact, 2U, &blob);
  require(std::none_of(views.begin(), views.end(), [](const ncnn::VkMat& view) { return view.empty(); }),
          "allocation des vues refusée");
  const ncnn::Mat dispatch(128 * 60, 136, 1, static_cast<void*>(nullptr));
  commands.record_pipeline(&pipeline, views, {}, {}, dispatch);
  require(commands.pending_dispatch_total() == 60 * 136, "dispatch de colle 65 absent");
  commands.record_clone(views[10], next, opt);
  commands.record_clone(views[11], flow, opt);
  require(commands.submit_and_wait() == 0, "soumission de colle 65 refusée");
  require(fs::create_directory(out), "dossier résultat déjà présent");
  const bool same_next = parity(next, expected.data(), kNext, "activation", out / "to66.f16");
  const bool same_flow = parity(flow, capture.data() + 2 * kEpilogue, kCompact, "compact", out / "compact.f16");
  require(same_next && same_flow, "sortie de la colle 65 différente du témoin CUDA");
}
}  // namespace

int main(int argc, char** argv) {
  using namespace kirari::ncnn_portable;
  try {
    require(argc >= 3, "usage : check_gpu spv --verify-spv | spv capture sortie");
    const auto words = module(argv[1]);
    if (argc == 3 && std::string_view(argv[2]) == "--verify-spv") {
      std::cout << "interface colle 65 : 12 tampons, 2 spécialisations\n";
      return 0;
    }
    require(argc == 4, "arguments de sonde de colle incorrects");
    const KirariContextProbe host(ProbeMatrix::Fp16M16N16K16);
    require(host.render().name == "NVIDIA GeForce RTX 4070 Ti", "GPU différent de la capture CUDA");
    {
      const auto adopted = adopt_context(host.render(), {true, false, true}, QueueUse::Exclusive);
      require(adopted.has_value(), "adoption NCNN refusée");
      struct Borrowed {
        ~Borrowed() { ncnn::destroy_gpu_instance(); }
      } borrowed;
      execute(*adopted, words, argv[2], argv[3]);
    }
    host.prove_queue_alive();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
