#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/pipeline.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef KIRARI_NCNN_ADOPT_CONTEXT
#include "../adopt-device/kirari_adopt.h"
#include "../kirari_context_probe.h"
#endif

namespace {

constexpr int kWidth = 31;
constexpr int kHeight = 17;
constexpr std::size_t kPlane = kWidth * kHeight;
constexpr int kRgb = 3;
constexpr std::uint16_t kPoison = 0xffff;

struct WarpOp {
  std::string_view a, b, flow, mask, out;
  float time;
};

#include "warp_dispatches.inc"

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

std::vector<std::uint32_t> read_shader(const char* path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  require(size >= 20 && size <= 65536 && size % 4 == 0, "taille SPIR-V invalide");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / sizeof(std::uint32_t));
  input.seekg(0);
  require(
      static_cast<bool>(input.read(reinterpret_cast<char*>(words.data()), size)) && words[0] == 0x07230203,
      "lecture SPIR-V impossible");
  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(words.data(), words.size() * sizeof(words[0]), info) == 0 &&
              info.specialization_count == 4 && info.push_constant_count == 0 && info.binding_count == 5 &&
              std::all_of(info.binding_types, info.binding_types + 5, [](int type) { return type == 1; }),
          "interface SPIR-V refusée par NCNN");
  return words;
}

// Tous les numérateurs de la fixture historique tiennent dans la mantisse binary16.
// Encoder n/2^exponent exactement sans réutiliser les calculs flottants du shader.
constexpr std::uint16_t dyadic(unsigned numerator, unsigned exponent) {
  if (numerator == 0) return 0;
  const auto msb = static_cast<unsigned>(std::bit_width(numerator)) - 1u;
  const auto biased_exponent = 15u + msb - exponent;
  const auto fraction = (numerator << (10u - msb)) & 0x3ffu;
  return static_cast<std::uint16_t>((biased_exponent << 10) | fraction);
}

static_assert(dyadic(0, 7) == 0 && dyadic(32, 6) == 0x3800 && dyadic(1, 7) == 0x2000);

constexpr unsigned a_numerator(int x, int y, int channel) {
  return static_cast<unsigned>((x + 3 * y + 5 * channel) % 32);
}

constexpr unsigned b_numerator(int x, int y, int channel) {
  return static_cast<unsigned>((3 * x + y + 7 * channel) % 32);
}

constexpr unsigned midpoint_numerator(int x, int y, int channel) {
  return a_numerator(std::min(x + 1, kWidth - 1), y, channel) + b_numerator(std::max(x - 1, 0), y, channel);
}

constexpr std::uint16_t oracle(std::string_view role, int x, int y, int channel) {
  if (role == "tmp") return dyadic(midpoint_numerator(x, y, channel), 6);
  return dyadic(midpoint_numerator(std::min(x + 1, kWidth - 1), y, channel) +
                    2 * b_numerator(std::max(x - 1, 0), y, channel),
                7);
}

std::size_t pixel(int x, int y) {
  return static_cast<std::size_t>(y * kWidth + x);
}

ncnn::Mat buffer(int channels, std::uint16_t fill) {
  ncnn::Mat data(kWidth, kHeight, channels, sizeof(std::uint16_t), 1);
  require(!data.empty() && data.cstep >= kPlane, "allocation CPU impossible");
  std::fill_n(static_cast<std::uint16_t*>(data.data), data.total(), fill);
  return data;
}

std::map<std::string_view, ncnn::Mat> fixture(std::uint16_t poison) {
  auto a = buffer(kRgb, poison);
  auto b = buffer(kRgb, poison);
  for (int c = 0; c < kRgb; ++c) {
    auto* a_plane = static_cast<std::uint16_t*>(a.channel(c).data);
    auto* b_plane = static_cast<std::uint16_t*>(b.channel(c).data);
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        a_plane[pixel(x, y)] = dyadic(a_numerator(x, y, c), 5);
        b_plane[pixel(x, y)] = dyadic(b_numerator(x, y, c), 5);
      }
    }
  }
  auto flow = buffer(4, poison);
  const std::array<std::uint16_t, 4> displacements{0x3c00, 0, 0xbc00, 0};
  for (int c = 0; c < flow.c; ++c) {
    auto* plane = static_cast<std::uint16_t*>(flow.channel(c).data);
    std::fill_n(plane, kPlane, displacements[static_cast<std::size_t>(c)]);
  }
  auto mask = buffer(1, poison);
  std::fill_n(static_cast<std::uint16_t*>(mask.data), kPlane, dyadic(1, 1));
  return {{"a", a},
          {"b", b},
          {"flow", flow},
          {"mask", mask},
          {"tmp", buffer(kRgb, poison)},
          {"out", buffer(kRgb, poison)}};
}

void check_result(const ncnn::Mat& result, std::string_view role, std::size_t cstep, std::uint16_t poison) {
  require(result.w == kWidth && result.h == kHeight && result.c == kRgb && result.elempack == 1 &&
              result.elemsize == sizeof(std::uint16_t) && result.cstep == cstep,
          "forme de sortie différente");
  for (int c = 0; c < kRgb; ++c) {
    const auto* plane = static_cast<const std::uint16_t*>(result.channel(c).data);
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const auto expected = oracle(role, x, y, c);
        if (plane[pixel(x, y)] != expected) {
          std::cerr << role << " canal=" << c << " x=" << x << " y=" << y << " attendu=" << expected
                    << " obtenu=" << plane[pixel(x, y)] << '\n';
          throw std::runtime_error("valeur FP16 différente de l'oracle dyadique");
        }
      }
    }
    require(std::all_of(plane + kPlane, plane + cstep, [poison](auto value) { return value == poison; }),
            "bourrage de sortie écrasé");
  }
}

void run(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& shader) {
  require(device && device->is_valid() && device->info.api_version() >= VK_MAKE_VERSION(1, 2, 0) &&
              device->info.support_fp16_storage(),
          "Vulkan 1.2 et le stockage 16 bits sont requis");
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  const auto host = fixture(kPoison);
  const auto image_stride = host.at("a").cstep;
  const auto flow_stride = host.at("flow").cstep;
  std::vector<ncnn::vk_specialization_type> spec(4);
  spec[0].u32 = kWidth;
  spec[1].u32 = kHeight;
  spec[2].u32 = static_cast<std::uint32_t>(image_stride);
  spec[3].u32 = static_cast<std::uint32_t>(flow_stride);
  ncnn::Pipeline pipeline(device);
  pipeline.set_local_size_xyz(16, 16, 1);
  require(pipeline.create(shader.data(), shader.size() * sizeof(shader[0]), spec) == 0,
          "création du pipeline Slang impossible");

  for (const auto poison : {kPoison, std::uint16_t{0x7e00}}) {
    const auto inputs = poison == kPoison ? host : fixture(poison);
    std::map<std::string_view, ncnn::VkMat> gpu;
    ncnn::Mat midpoint, output;
    ncnn::VkCompute commands(device);
    for (const auto& [role, mat] : inputs) {
      auto& view = gpu[role];
      commands.record_clone(mat, view, opt);
      require(!view.empty() && view.w == kWidth && view.h == kHeight && view.c == mat.c &&
                  view.cstep == mat.cstep && view.elemsize == sizeof(std::uint16_t) && view.elempack == 1,
              "vue Vulkan différente du contrat NCHW FP16");
      require(view.cstep == (role == "flow" ? flow_stride : image_stride), "cstep différent à chaque rejeu");
    }
    // Un dispatcher 2D impose grid.z=1. Les trois plans RVB sont écrits par chaque fil du shader.
    const ncnn::Mat dispatcher(kWidth, kHeight, static_cast<void*>(nullptr));
    for (const auto& op : kOps) {
      const std::vector<ncnn::VkMat> bindings{gpu.at(op.a), gpu.at(op.b), gpu.at(op.flow), gpu.at(op.mask),
                                              gpu.at(op.out)};
      commands.record_pipeline(&pipeline, bindings, {}, {}, dispatcher);
    }
    commands.record_clone(gpu.at("tmp"), midpoint, opt);
    commands.record_clone(gpu.at("out"), output, opt);
    require(!midpoint.empty() && !output.empty() && commands.submit_and_wait() == 0,
            "soumission Vulkan impossible");
    check_result(midpoint, "tmp", image_stride, poison);
    check_result(output, "out", image_stride, poison);
  }
  std::cout << "gpu=\"" << device->info.device_name() << "\" cuda_edge=" << kCudaEdge[0] << "->"
            << kCudaEdge[1] << " dispatches_par_rejeu=" << kOps.size()
            << " soumissions=2 sorties_par_rejeu=2 valeurs_par_sortie=" << kPlane * kRgb
            << " cstep=" << image_stride << ',' << flow_stride << " oracle_bit_exact=1 gardes_intactes=1\n";
}

struct NcnnInstance {
  ~NcnnInstance() { ncnn::destroy_gpu_instance(); }
};

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3, "usage : replay shader.spv [--verify-spv | --borrowed | index_gpu]");
    const auto shader = read_shader(argv[1]);
    const std::string_view mode(argv[2]);
    if (mode == "--verify-spv") {
      std::cout << "specialisations=4 stockage=5 push_constants=0 cuda_edge=" << kCudaEdge[0] << "->"
                << kCudaEdge[1] << '\n';
      return 0;
    }
    if (mode == "--borrowed") {
#ifdef KIRARI_NCNN_ADOPT_CONTEXT
      using namespace kirari::ncnn_portable;
      const KirariContextProbe context;
      {
        const auto borrowed = adopt_context(context.render(), {true, false, false}, QueueUse::Exclusive);
        if (!borrowed) throw std::runtime_error(std::string(borrowed.error()));
        const NcnnInstance ncnn;
        run(*borrowed, shader);
      }
      context.prove_queue_alive();
      std::cout << "device=borrowed_kirari_vkdevice file_kirari_valide_apres_arret_ncnn=1\n";
      return 0;
#else
      throw std::runtime_error("construire avec le SDK NCNN d'adoption et KIRARI_NCNN_ADOPT_CONTEXT");
#endif
    }
    int gpu = 0;
    const auto [end, error] = std::from_chars(mode.data(), mode.data() + mode.size(), gpu);
    require(error == std::errc{} && end == mode.data() + mode.size() && gpu >= 0, "indice GPU invalide");
    require(ncnn::create_gpu_instance() == 0, "initialisation Vulkan impossible");
    const NcnnInstance ncnn;
    require(gpu < ncnn::get_gpu_count(), "GPU introuvable");
    run(ncnn::get_gpu_device(gpu), shader);
    std::cout << "device=ncnn_vkdevice\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
