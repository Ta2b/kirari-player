#include <algorithm>
#include <array>
#include <cmath>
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
#include "timestamps.h"

namespace {

namespace fs = std::filesystem;
struct Shape {
  int width;
  int height;
  int pixels() const { return width * height * 16; }
};

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

struct Shader {
  std::vector<std::uint32_t> words;
  bool cooperative;
};

Shader read_shader(const fs::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  require(size >= 20 && size <= 65536 && size % 4 == 0, "taille SPIR-V incorrecte");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / sizeof(std::uint32_t));
  in.seekg(0);
  require(in.read(reinterpret_cast<char*>(words.data()), size) && words.front() == 0x07230203,
          "lecture SPIR-V impossible");
  constexpr std::uint32_t op_capability = 17;
  constexpr std::uint32_t cap_cooperative_matrix_khr = 6022;
  bool cooperative = false;
  for (std::size_t i = 5; i < words.size();) {
    const auto count = words[i] >> 16;
    require(count > 0 && count <= words.size() - i, "instruction SPIR-V tronquée");
    if ((words[i] & 0xffffU) == op_capability && count == 2 && words[i + 1] == cap_cooperative_matrix_khr)
      cooperative = true;
    i += count;
  }
  ncnn::ShaderInfo info{};
  require(
      ncnn::resolve_shader_info(words.data(), words.size() * sizeof(words[0]), info) == 0 &&
          info.specialization_count == 6 && info.push_constant_count == 0 && info.binding_count == 6 &&
          std::all_of(info.binding_types, info.binding_types + 6, [](int binding) { return binding == 1; }),
      "interface SPIR-V incorrecte");
  return {std::move(words), cooperative};
}

ncnn::Mat input(const fs::path& path, int count, std::size_t elem_size) {
  ncnn::Mat mat(count, elem_size, 1);
  require(!mat.empty(), "allocation CPU refusée");
  std::ifstream in(path, std::ios::binary);
  require(in.read(static_cast<char*>(mat.data),
                  static_cast<std::streamsize>(elem_size * static_cast<unsigned>(count))) &&
              in.peek() == std::char_traits<char>::eof(),
          "taille de fixture incorrecte");
  return mat;
}

struct Errors {
  int max_ulp = 0;
  int differing_words = 0;
  int above_one_ulp = 0;
  double max_abs = 0;
  double abs_sum = 0;
};

float decode_half(std::uint16_t bits) {
  const int exponent = (bits >> 10U) & 31;
  const int fraction = bits & 1023;
  const float value = std::ldexp(static_cast<float>(exponent == 0 ? fraction : 1024 + fraction),
                                 exponent == 0 ? -24 : exponent - 25);
  return (bits & 0x8000U) == 0 ? value : -value;
}

Errors check(const ncnn::Mat& result, const fs::path& reference, Shape shape, int channels) {
  require(!result.empty() && result.dims == 3 && result.w == 4 * shape.width &&
              result.h == 4 * shape.height && result.c == channels &&
              result.elemsize == sizeof(std::uint16_t) && result.elempack == 1,
          "forme FP16 de sortie incorrecte");
  const int pixels = shape.pixels();
  const auto expected = input(reference, pixels * channels, sizeof(std::uint16_t));
  const auto* ref = static_cast<const std::uint16_t*>(expected.data);
  Errors errors;
  const auto key = [](std::uint16_t value) {
    return static_cast<int>(value & 0x7fff) * ((value & 0x8000) != 0 ? -1 : 1);
  };
  for (int c = 0; c < channels; ++c) {
    const auto* value = static_cast<const std::uint16_t*>(result.channel(c).data);
    for (int i = 0; i < pixels; ++i) {
      const auto actual = value[i];
      const auto expected_word = ref[c * pixels + i];
      require((actual & 0x7c00U) != 0x7c00U && (expected_word & 0x7c00U) != 0x7c00U,
              "FP16 non fini dans la sortie ou la référence");
      const int ulp = std::abs(key(actual) - key(expected_word));
      const double abs_error = std::abs(static_cast<double>(decode_half(actual)) -
                                        static_cast<double>(decode_half(expected_word)));
      errors.max_ulp = std::max(errors.max_ulp, ulp);
      errors.differing_words += actual != expected_word;
      errors.above_one_ulp += ulp > 1;
      errors.max_abs = std::max(errors.max_abs, abs_error);
      errors.abs_sum += abs_error;
    }
  }
  return errors;
}

void write_tensor(const fs::path& path, const ncnn::Mat& mat, int pixels) {
  std::ofstream out(path, std::ios::binary);
  const auto plane_bytes =
      static_cast<std::streamsize>(pixels) * static_cast<std::streamsize>(sizeof(std::uint16_t));
  for (int c = 0; c < mat.c; ++c) {
    out.write(static_cast<const char*>(mat.channel(c).data), plane_bytes);
  }
  out.close();
  require(out.good(), "écriture du tenseur FP16 impossible");
}

void run(const kirari::ncnn_portable::KirariContextProbe& host, const ncnn::VulkanDevice* device,
         const std::vector<std::uint32_t>& shader, const fs::path& fixture, Shape shape,
         bool require_reduced_parity, const fs::path& dump, bool timestamps) {
  constexpr auto f16 = sizeof(std::uint16_t);
  const int pixels = shape.pixels();
  std::array cpu{input(fixture / "activation.f16", shape.width * shape.height * 32, f16),
                 input(fixture / "cuda_weights.u32", 16384, sizeof(std::uint32_t)),
                 input(fixture / "bias.f32", 4 * 64, sizeof(float)),
                 input(fixture / "accumulated.f16", pixels * 4, f16),
                 ncnn::Mat(4 * shape.width, 4 * shape.height, 4, f16, 1),
                 ncnn::Mat(4 * shape.width, 4 * shape.height, 1, f16, 1)};
  for (unsigned i : {4U, 5U}) {
    require(!cpu[i].empty(), "allocation du résultat refusée");
    std::fill_n(static_cast<std::uint16_t*>(cpu[i].data), cpu[i].total(), 0x7e00);
  }
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  std::vector<ncnn::VkMat> gpu(cpu.size());
  ncnn::Pipeline pipeline(device);
  ncnn::Mat flow, mask;
  ncnn::VkCompute commands(device);
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    commands.record_clone(cpu[i], gpu[i], opt);
    require(!gpu[i].empty() && gpu[i].cstep == cpu[i].cstep && gpu[i].elemsize == cpu[i].elemsize,
            "vue de stockage Vulkan différente");
  }
  const std::array<std::uint32_t, 6> parameters{
      static_cast<std::uint32_t>(shape.width), static_cast<std::uint32_t>(shape.height), 32, 4,
      static_cast<std::uint32_t>(pixels),      static_cast<std::uint32_t>(gpu[4].cstep)};
  std::vector<ncnn::vk_specialization_type> specs(parameters.size());
  for (std::size_t i = 0; i < specs.size(); ++i) specs[i].u32 = parameters[i];
  pipeline.set_local_size_xyz(128, 1, 1);
  require(pipeline.create(shader.data(), shader.size() * sizeof(shader[0]), specs) == 0,
          "création du pipeline B4 refusée");
  const int grid_x = (shape.width + 31) / 32;
  const int grid_y = (shape.height + 7) / 8;
  const ncnn::Mat dispatch(128 * grid_x, grid_y, 4, static_cast<void*>(nullptr));
  commands.record_pipeline(&pipeline, gpu, {}, {}, dispatch);
  require(commands.pending_dispatch_total() == static_cast<std::uint64_t>(grid_x * grid_y * 4),
          "grille B4 différente");
  commands.record_clone(gpu[4], flow, opt);
  commands.record_clone(gpu[5], mask, opt);
  require(commands.submit_and_wait() == 0, "soumission B4 impossible");
  const Errors flow_errors = check(flow, fixture / "expected-flow.f16", shape, 4);
  const Errors mask_errors = check(mask, fixture / "expected-mask.f16", shape, 1);
  std::cout << "grid=" << grid_x << 'x' << grid_y << "x4 elements=" << 5 * pixels;
  const auto print = [](std::string_view name, const Errors& errors, int count) {
    std::cout << ' ' << name << "_max_fp16_ulp=" << errors.max_ulp << ' ' << name
              << "_differing_words=" << errors.differing_words << ' ' << name
              << "_above_one_ulp=" << errors.above_one_ulp << ' ' << name << "_max_abs=" << errors.max_abs
              << ' ' << name << "_mae=" << errors.abs_sum / static_cast<double>(count);
  };
  print("flow", flow_errors, 4 * pixels);
  print("mask", mask_errors, pixels);
  std::cout << '\n';
  require(!require_reduced_parity || (flow_errors.max_ulp <= 1 && mask_errors.max_ulp <= 1),
          "écart à l'oracle réduit B4 au-delà d'un ULP");
  if (!dump.empty()) {
    require(fs::create_directory(dump), "dossier de sortie déjà présent ou inaccessible");
    write_tensor(dump / "flow.f16", flow, pixels);
    write_tensor(dump / "mask.f16", mask, pixels);
  }
  if (timestamps) {
    std::array<kirari::ncnn_portable::TimestampBinding, 6> bindings{};
    for (std::size_t i = 0; i < bindings.size(); ++i)
      bindings[i] = {gpu[i].buffer(), gpu[i].buffer_offset(), gpu[i].buffer_capacity()};
    kirari::ncnn_portable::measure_dispatch(
        host, pipeline.pipeline(), pipeline.pipeline_layout(), pipeline.descriptorset_layout(), bindings,
        {static_cast<std::uint32_t>(grid_x), static_cast<std::uint32_t>(grid_y), 4});
  }
}

}  // namespace

int main(int argc, char** argv) {
  using namespace kirari::ncnn_portable;
  try {
    require(argc >= 3,
            "usage : check_gpu b4.spv "
            "[--verify-spv | [--cooperative] [--timestamps] [--full-native] fixture [--dump DIR]]");
    const auto shader = read_shader(argv[1]);
    if (argc == 3 && std::string_view(argv[2]) == "--verify-spv") {
      std::cout << "interface vérifiée : 6 tampons et 6 spécialisations\n";
      return 0;
    }
    const bool cooperative = std::string_view(argv[2]) == "--cooperative";
    require(cooperative == shader.cooperative, "l'option --cooperative doit correspondre au module SPIR-V");
    int first = cooperative ? 3 : 2;
    require(argc > first, "fixture B4 absente");
    const bool timestamps = std::string_view(argv[first]) == "--timestamps";
    first += static_cast<int>(timestamps);
    require(argc > first, "fixture B4 absente");
    const bool full = std::string_view(argv[first]) == "--full-native";
    const int fixture = first + static_cast<int>(full);
    const bool dump = argc == fixture + 3 && std::string_view(argv[fixture + 1]) == "--dump";
    require(argc == fixture + 1 || dump, "arguments de fixture ou d'export B4 invalides");
    // Pour chronométrer les deux shaders avec les mêmes fonctions activées sur le VkDevice.
    const bool matrix_context = cooperative || timestamps;
    const KirariContextProbe host(matrix_context ? ProbeMatrix::Fp16M16N16K16 : ProbeMatrix::Disabled);
    const auto& render = host.render();
    require(render.pci_vendor == kirari::pci::kNvidia && render.name == "NVIDIA GeForce RTX 4070 Ti",
            "appareil de la sonde différent de la RTX cible");
    {
      const auto adopted = adopt_context(render, {true, false, matrix_context}, QueueUse::Exclusive);
      require(adopted.has_value(), "adoption du contexte de calcul impossible");
      struct BorrowedInstance {
        ~BorrowedInstance() { ncnn::destroy_gpu_instance(); }
      } instance;
      if (cooperative) std::cerr << "KHR cooperative_matrix FP16 M16N16K16, sous-groupes de 32\n";
      if (timestamps)
        require((*adopted)->info.support_VK_KHR_push_descriptor() == 0,
                "la mesure B4 exige la disposition des descripteurs du contexte emprunté");
      run(host, *adopted, shader.words, argv[fixture], full ? Shape{480, 272} : Shape{7, 5}, !full,
          dump ? fs::path(argv[fixture + 2]) : fs::path{}, timestamps);
    }
    host.prove_queue_alive();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
