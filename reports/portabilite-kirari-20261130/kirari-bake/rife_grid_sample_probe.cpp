#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/pipeline.h>
#include <stdexcept>
#include <string_view>
#include <vector>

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
  require(size >= 20 && size <= 65536 && size % 4 == 0, "taille SPIR-V invalide");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / sizeof(std::uint32_t));
  file.seekg(0);
  require(static_cast<bool>(file.read(reinterpret_cast<char*>(words.data()), size)) && words[0] == 0x07230203,
          "lecture SPIR-V impossible");
  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(words.data(), words.size() * sizeof(words[0]), info) == 0 &&
              info.specialization_count == 8 && info.push_constant_count == 0 && info.binding_count == 3 &&
              info.binding_types[0] == 1 && info.binding_types[1] == 1 && info.binding_types[2] == 1,
          "interface SPIR-V refusée par NCNN");
  return words;
}

ncnn::Mat read_planes(std::ifstream& file, int w, int h, int c) {
  ncnn::Mat data(w, h, c, sizeof(float), 1);
  require(!data.empty(), "allocation CPU impossible");
  std::fill_n(static_cast<float*>(data.data), data.total(), std::numeric_limits<float>::quiet_NaN());
  for (int channel = 0; channel < c; ++channel) {
    float* plane = data.channel(channel);
    const auto bytes = static_cast<std::streamsize>(w * h * static_cast<int>(sizeof(float)));
    require(static_cast<bool>(file.read(reinterpret_cast<char*>(plane), bytes)), "entrée tronquée");
  }
  return data;
}

void run(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& shader, const ncnn::Mat& src,
         const ncnn::Mat& grid, const char* result_path) {
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;

  ncnn::Mat initial(grid.w, grid.h, src.c, sizeof(float), 1);
  require(!initial.empty(), "allocation CPU du témoin impossible");
  std::fill_n(static_cast<float*>(initial.data), initial.total(), std::numeric_limits<float>::quiet_NaN());
  ncnn::VkMat src_gpu, grid_gpu, out_gpu;
  ncnn::Mat result;
  ncnn::Pipeline pipeline(device);
  ncnn::VkCompute commands(device);
  commands.record_clone(src, src_gpu, opt);
  commands.record_clone(grid, grid_gpu, opt);
  commands.record_clone(initial, out_gpu, opt);
  require(!src_gpu.empty() && !grid_gpu.empty() && !out_gpu.empty(), "allocation Vulkan impossible");
  require(src_gpu.cstep == src.cstep && grid_gpu.cstep == grid.cstep && out_gpu.cstep == initial.cstep,
          "pas de plan modifié lors du transfert");
  const std::uint32_t values[] = {
      static_cast<std::uint32_t>(src_gpu.w),      static_cast<std::uint32_t>(src_gpu.h),
      static_cast<std::uint32_t>(src_gpu.cstep),  static_cast<std::uint32_t>(out_gpu.w),
      static_cast<std::uint32_t>(out_gpu.h),      static_cast<std::uint32_t>(out_gpu.cstep),
      static_cast<std::uint32_t>(grid_gpu.cstep), static_cast<std::uint32_t>(out_gpu.c)};
  std::vector<ncnn::vk_specialization_type> spec(8);
  for (std::size_t i = 0; i < spec.size(); ++i) spec[i].u32 = values[i];
  pipeline.set_local_size_xyz(32, 8, 1);
  require(pipeline.create(shader.data(), shader.size() * sizeof(shader[0]), spec) == 0,
          "création du pipeline GridSample impossible");

  commands.record_pipeline(&pipeline, {src_gpu, grid_gpu, out_gpu}, {}, out_gpu);
  commands.record_clone(out_gpu, result, opt);
  require(!result.empty() && commands.submit_and_wait() == 0, "soumission Vulkan impossible");
  require(result.w == initial.w && result.h == initial.h && result.c == initial.c && result.elempack == 1 &&
              result.elemsize == sizeof(float) && result.cstep == initial.cstep,
          "forme de sortie inattendue");
  std::ofstream output(result_path, std::ios::binary);
  const auto pixels = static_cast<std::size_t>(result.w * result.h);
  for (int channel = 0; channel < result.c; ++channel) {
    const float* plane = result.channel(channel);
    for (std::size_t i = pixels; i < result.cstep; ++i)
      require(std::bit_cast<std::uint32_t>(plane[i]) == 0, "bourrage de sortie non nul");
    output.write(reinterpret_cast<const char*>(plane), static_cast<std::streamsize>(pixels * sizeof(float)));
  }
  output.close();
  require(static_cast<bool>(output), "écriture de la sortie impossible");
  std::cout << "gpu=\"" << device->info.device_name() << "\" cstep=" << src.cstep << ',' << grid.cstep << ','
            << result.cstep
            << " bourrage_nul=" << (result.cstep - pixels) * static_cast<std::size_t>(result.c) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 3, "usage : probe shader.spv --verify-spv | shader.spv GPU SW SH OW OH C entree sortie");
    const auto shader = read_shader(argv[1]);
    if (argc == 3 && std::string_view(argv[2]) == "--verify-spv") {
      std::cout << "SPIR-V NCNN : 8 constantes, 3 tampons, aucun push constant\n";
      return 0;
    }
    require(argc == 10, "arguments de la sonde incomplets");
    const int gpu = number(argv[2], 0, 31);
    const int sw = number(argv[3], 1, 128);
    const int sh = number(argv[4], 1, 128);
    const int ow = number(argv[5], 1, 128);
    const int oh = number(argv[6], 1, 128);
    const int c = number(argv[7], 1, 16);
    std::ifstream input(argv[8], std::ios::binary);
    const auto source = read_planes(input, sw, sh, c);
    const auto grid = read_planes(input, ow, oh, 2);
    require(input.peek() == std::char_traits<char>::eof(), "entrée de taille inattendue");

    require(ncnn::create_gpu_instance() == 0, "initialisation de Vulkan impossible");
    struct GpuInstance {
      ~GpuInstance() { ncnn::destroy_gpu_instance(); }
    } instance;
    require(gpu < ncnn::get_gpu_count(), "GPU introuvable");
    const auto* device = ncnn::get_gpu_device(gpu);
    require(device && device->is_valid(), "appareil Vulkan invalide");
    run(device, shader, source, grid, argv[9]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
