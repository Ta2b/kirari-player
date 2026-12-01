#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <ncnn/command.h>
#include <ncnn/pipeline.h>
#include <stdexcept>
#include <vector>

#include "../adopt-device/kirari_adopt.h"
#include "../kirari_context_probe.h"

namespace {

constexpr std::uint16_t poison = 0x7e01;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

std::uint16_t f16(float value) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}

struct Plan {
  int width, height, padded_width, padded_height, left, top, planes;
  bool mesh, replicate;
  std::uint16_t time, black;
};

std::vector<std::uint32_t> read_shader(const char* filename) {
  std::ifstream input(filename, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  require(size >= 20 && size <= 65536 && size % 4 == 0, "taille SPIR-V invalide");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / 4);
  input.seekg(0);
  require(static_cast<bool>(input.read(reinterpret_cast<char*>(words.data()), size)), "lecture SPIR-V");
  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(words.data(), words.size() * 4, info) == 0 && info.binding_count == 3 &&
              info.specialization_count == 12 && info.push_constant_count == 2 &&
              std::all_of(info.binding_types, info.binding_types + 3, [](int type) { return type == 1; }),
          "interface SPIR-V de préparation invalide");
  return words;
}

std::uint16_t source(unsigned image, unsigned channel, int x, int y) {
  return static_cast<std::uint16_t>(0x2000 | ((613 * image + 379 * channel + 17 * x + 7 * y) & 0x0fff));
}

void test(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& shader, const Plan& p) {
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.use_packing_layout = false;
  opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = opt.use_fp16_uniform = false;
  opt.blob_vkallocator = opt.workspace_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  std::array<ncnn::Mat, 2> images;
  for (unsigned i = 0; i < images.size(); ++i) {
    auto& image = images[i];
    image.create(p.width, p.height, 3, 2U, 1);
    require(!image.empty(), "allocation source");
    for (unsigned c = 0; c < 3; ++c) {
      auto plane = image.channel(c);
      auto* begin = static_cast<std::uint16_t*>(plane.data);
      std::fill_n(begin, image.cstep, poison);
      for (int y = 0; y < p.height; ++y)
        for (int x = 0; x < p.width; ++x) begin[y * p.width + x] = source(i, c, x, y);
    }
  }
  ncnn::Mat initial(p.padded_width, p.padded_height, 11, 2U, 1);
  require(!initial.empty(), "allocation destination");
  std::fill_n(static_cast<std::uint16_t*>(initial.data), initial.cstep * initial.c, poison);
  std::vector<ncnn::VkMat> buffers(3);
  ncnn::Mat actual;
  ncnn::Pipeline pipeline(device);
  ncnn::VkCompute cmd(device);
  cmd.record_clone(images[0], buffers[0], opt);
  cmd.record_clone(images[1], buffers[1], opt);
  cmd.record_clone(initial, buffers[2], opt);
  const auto cast = [](auto value) { return static_cast<std::uint32_t>(value); };
  const std::array specs{cast(p.width),          cast(p.height),         cast(p.padded_width),
                         cast(p.padded_height),  cast(p.left),           cast(p.top),
                         cast(buffers[0].cstep), cast(buffers[1].cstep), cast(buffers[2].cstep),
                         cast(p.planes),         cast(p.mesh),           cast(p.replicate)};
  std::vector<ncnn::vk_specialization_type> constants(specs.size());
  for (std::size_t i = 0; i < specs.size(); ++i) constants[i].u32 = specs[i];
  std::vector<ncnn::vk_constant_type> push(2);
  push[0].u32 = p.time;
  push[1].u32 = p.black;
  pipeline.set_local_size_xyz(16, 16, 1);
  require(pipeline.create(shader.data(), shader.size() * 4, constants) == 0, "création pipeline de paire");
  ncnn::VkMat grid;
  grid.w = p.padded_width;
  grid.h = p.padded_height;
  grid.c = 1;
  cmd.record_pipeline(&pipeline, buffers, push, grid);
  require(cmd.pending_dispatch_total() > 0, "dispatch de paire absent");
  cmd.record_clone(buffers[2], actual, opt);
  require(cmd.submit_and_wait() == 0 && actual.w == p.padded_width && actual.h == p.padded_height &&
              actual.c == 11 && actual.elemsize == 2 && actual.elempack == 1,
          "paire GPU indisponible");

  std::size_t words = 0;
  for (unsigned c = 0; c < 11; ++c) {
    const auto plane = actual.channel(c);
    const auto* values = static_cast<const std::uint16_t*>(plane.data);
    for (int y = 0; y < p.padded_height; ++y) {
      for (int x = 0; x < p.padded_width; ++x) {
        std::uint16_t expected = poison;
        if (c < 6) {
          const int sx = x - p.left, sy = y - p.top;
          const bool inside = sx >= 0 && sy >= 0 && sx < p.width && sy < p.height;
          expected = inside || p.replicate ? source(c / 3, c % 3, std::clamp(sx, 0, p.width - 1),
                                                    std::clamp(sy, 0, p.height - 1))
                                           : p.black;
        } else if (p.planes > 6 && c == 6) {
          expected = p.time;
        } else if (p.planes == 11 && p.mesh) {
          switch (c) {
            case 7:
              expected = f16(2.0F * static_cast<float>(x) / (p.padded_width - 1) - 1.0F);
              break;
            case 8:
              expected = f16(2.0F * static_cast<float>(y) / (p.padded_height - 1) - 1.0F);
              break;
            case 9:
              expected = f16(2.0F / (p.padded_width - 1));
              break;
            case 10:
              expected = f16(2.0F / (p.padded_height - 1));
              break;
          }
        }
        if (values[y * p.padded_width + x] != expected) {
          std::cerr << "canal=" << c << " x=" << x << " y=" << y << " attendu=" << expected
                    << " obtenu=" << values[y * p.padded_width + x] << '\n';
          throw std::runtime_error("écart entre le shader et l'oracle Scalaire FP16");
        }
        ++words;
      }
    }
  }
  std::cout << "padded=" << p.padded_width << "x" << p.padded_height << " planes=" << p.planes
            << " mesh=" << p.mesh << " replicate=" << p.replicate << " exact_words=" << words << '\n';
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3, "usage : check_prepare_pair SPIRV --verify-spv|--local-authorized");
  const auto shader = read_shader(argv[1]);
  const std::string_view mode(argv[2]);
  if (mode == "--verify-spv") return 0;
  require(mode == "--local-authorized", "autorisation GPU explicite requise");
  kirari::ncnn_portable::KirariContextProbe host;
  const auto adopted = kirari::ncnn_portable::adopt_context(host.render(), {true, false, false},
                                                            kirari::ncnn_portable::QueueUse::Exclusive);
  require(adopted.has_value(), "adoption du périphérique refusée");
  struct Instance {
    ~Instance() { ncnn::destroy_gpu_instance(); }
  } instance;
  test(*adopted, shader, {1920, 1080, 1920, 1088, 0, 4, 11, true, false, 0x3800, 0});
  test(*adopted, shader, {17, 7, 24, 16, 3, 4, 11, false, true, 0x3a00, 0});
  test(*adopted, shader, {17, 7, 24, 16, 3, 4, 7, false, false, 0x3400, 0x3000});
  test(*adopted, shader, {17, 7, 24, 16, 3, 4, 6, false, true, 0, 0});
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
