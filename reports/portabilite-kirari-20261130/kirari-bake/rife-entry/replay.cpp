#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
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

constexpr int kWidth = 1920;
constexpr int kHeight = 1088;
constexpr int kReduce = 8;
constexpr int kOutWidth = kWidth / kReduce;
constexpr int kOutHeight = kHeight / kReduce;
constexpr int kOutChannels = 15;
constexpr int kPaddedChannels = 16;
constexpr std::uint16_t kPoison = 0x7e00;
constexpr std::uint16_t kTime = 0x3555;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

std::vector<std::uint32_t> read_shader(const char* path, int bindings, int specials) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  require(size >= 20 && size <= 65536 && size % 4 == 0, "taille SPIR-V invalide");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / sizeof(std::uint32_t));
  input.seekg(0);
  require(
      static_cast<bool>(input.read(reinterpret_cast<char*>(words.data()), size)) && words[0] == 0x07230203,
      "lecture SPIR-V impossible");
  ncnn::ShaderInfo info{};
  require(
      ncnn::resolve_shader_info(words.data(), words.size() * sizeof(words[0]), info) == 0 &&
          info.specialization_count == specials && info.push_constant_count == 0 &&
          info.binding_count == bindings &&
          std::all_of(info.binding_types, info.binding_types + bindings, [](int type) { return type == 1; }),
      "interface SPIR-V refusée par NCNN");
  return words;
}

std::size_t pixel(int x, int y, int width) {
  return static_cast<std::size_t>(y * width + x);
}

// Valeurs FP16 d'un même exposant par canal. Le mélange des bas bits crée des cas d'égalité RNE.
constexpr unsigned mantissa(int x, int y, int channel) {
  const int value = 13 * x + 71 * y + 97 * channel + ((x + 1) * (y + 3) * (channel + 1)) % 313;
  return static_cast<unsigned>(value) & 0x1ffu;
}

constexpr std::uint16_t value_bits(unsigned fraction, int channel) {
  const unsigned sign = channel % 2 == 0 ? 0u : 0x8000u;
  return static_cast<std::uint16_t>(sign | 0x3800u | fraction);
}

constexpr unsigned patch_sum(int x, int y, int channel) {
  const int left = x * 8 + 3;
  const int top = y * 8 + 3;
  return mantissa(left, top, channel) + mantissa(left + 1, top, channel) + mantissa(left, top + 1, channel) +
         mantissa(left + 1, top + 1, channel);
}

constexpr std::uint16_t rne_average(unsigned sum, int channel) {
  const auto integral = sum / 4u;
  const auto remainder = sum % 4u;
  return value_bits(integral + (remainder > 2u || (remainder == 2u && integral % 2u == 1u)), channel);
}

constexpr std::uint16_t expected_half(int x, int y, int channel) {
  return channel == 14 ? kTime : rne_average(patch_sum(x, y, channel), channel);
}

// Les valeurs de la fixture sont des FP16 normales, toujours convertibles exactement en FP32.
constexpr std::uint32_t f32_bits(std::uint16_t h) {
  const auto bits = static_cast<std::uint32_t>(h);
  return ((bits & 0x8000u) << 16u) | ((((bits >> 10u) & 0x1fu) + 112u) << 23u) | ((bits & 0x3ffu) << 13u);
}

static_assert(rne_average(2, 0) == 0x3800 && rne_average(6, 0) == 0x3802 && f32_bits(0x3800) == 0x3f000000);

void verify_fixture() {
  std::array<unsigned, 2> ties{};
  for (int c = 0; c < 14; ++c)
    for (int y = 0; y < kOutHeight; ++y)
      for (int x = 0; x < kOutWidth; ++x) {
        const auto sum = patch_sum(x, y, c);
        if (sum % 4u == 2u) ++ties[(sum / 4u) % 2u];
      }
  require(ties[0] > 0 && ties[1] > 0 && expected_half(kOutWidth - 1, kOutHeight - 1, 14) == kTime,
          "fixture RNE incomplète");
  std::cout << "departages_rne_pair=" << ties[0] << " departages_rne_impair=" << ties[1] << '\n';
}

ncnn::Mat half_mat(int w, int h, int channels, int pitch) {
  ncnn::Mat result = pitch == 0 ? ncnn::Mat(w, h, channels, sizeof(std::uint16_t), 1)
                                : ncnn::Mat(w * h * pitch, sizeof(std::uint16_t), 1);
  require(!result.empty(), "allocation CPU FP16 impossible");
  std::fill_n(static_cast<std::uint16_t*>(result.data), result.total(), kPoison);
  return result;
}

void load_fixture(ncnn::Mat& target, int channels, int first_channel, int pitch) {
  for (int channel = 0; channel < channels; ++channel) {
    auto* plane = static_cast<std::uint16_t*>(pitch == 0 ? target.channel(channel).data : target.data);
    for (int y = 0; y < kHeight; ++y)
      for (int x = 0; x < kWidth; ++x) {
        const auto at = pixel(x, y, kWidth);
        const auto index =
            pitch == 0 ? at : at * static_cast<unsigned>(pitch) + static_cast<unsigned>(channel);
        plane[index] = value_bits(mantissa(x, y, first_channel + channel), first_channel + channel);
      }
  }
}

void check_results(const ncnn::Mat& half, const ncnn::Mat& single, int pitch, std::size_t fp16_stride,
                   std::size_t fp32_stride) {
  require(half.elemsize == sizeof(std::uint16_t) && half.elempack == 1 && half.cstep == fp16_stride &&
              single.dims == 3 && single.w == kOutWidth && single.h == kOutHeight &&
              single.c == kOutChannels && single.elemsize == sizeof(float) && single.elempack == 1 &&
              single.cstep == fp32_stride,
          "formes des sorties différentes");
  require(pitch == 0 ? half.dims == 3 && half.w == kOutWidth && half.h == kOutHeight && half.c == kOutChannels
                     : half.dims == 1 && half.w == kOutWidth * kOutHeight * pitch,
          "forme FP16 différente");
  for (int channel = 0; channel < kOutChannels; ++channel) {
    const auto* half_plane =
        static_cast<const std::uint16_t*>(pitch == 0 ? half.channel(channel).data : half.data);
    const auto* single_plane = static_cast<const float*>(single.channel(channel).data);
    for (int y = 0; y < kOutHeight; ++y)
      for (int x = 0; x < kOutWidth; ++x) {
        const auto at = pixel(x, y, kOutWidth);
        const auto index =
            pitch == 0 ? at : at * static_cast<unsigned>(pitch) + static_cast<unsigned>(channel);
        const auto expected = expected_half(x, y, channel);
        if (half_plane[index] != expected ||
            std::bit_cast<std::uint32_t>(single_plane[at]) != f32_bits(expected)) {
          std::cerr << "canal=" << channel << " x=" << x << " y=" << y << " fp16=" << half_plane[index]
                    << " attendu=" << expected << " fp32=" << single_plane[at] << '\n';
          throw std::runtime_error("valeur différente de l'oracle RNE");
        }
      }
  }
  if (pitch != 0) {
    const auto* words = static_cast<const std::uint16_t*>(half.data);
    for (int at = 0; at < kOutWidth * kOutHeight; ++at)
      require(words[at * pitch + 15] == 0, "le canal de bourrage HWC16 doit être +0 FP16");
  }
}

std::vector<ncnn::vk_specialization_type> specialization(std::initializer_list<std::uint32_t> values) {
  std::vector<ncnn::vk_specialization_type> result(values.size());
  std::size_t index = 0;
  for (const auto value : values) result[index++].u32 = value;
  return result;
}

void run_case(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& entry,
              const std::vector<std::uint32_t>& bridge, const std::array<ncnn::Mat, 3>& input,
              bool encode_hwc4, int output_pitch) {
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  const auto initial_half = half_mat(kOutWidth, kOutHeight, kOutChannels, output_pitch);
  ncnn::Mat initial_single(kOutWidth, kOutHeight, kOutChannels, sizeof(float), 1);
  require(!initial_single.empty(), "allocation CPU FP32 impossible");
  std::fill_n(static_cast<float*>(initial_single.data), initial_single.total(),
              std::numeric_limits<float>::quiet_NaN());

  std::array<ncnn::VkMat, 5> gpu;
  const std::array<ncnn::Mat, 5> host{input[0], input[1], input[2], initial_half, initial_single};
  ncnn::Pipeline entry_pipeline(device), bridge_pipeline(device);
  ncnn::Mat output_half, output_single;
  ncnn::VkCompute commands(device);
  for (std::size_t index = 0; index < host.size(); ++index) {
    commands.record_clone(host[index], gpu[index], opt);
    require(!gpu[index].empty() && gpu[index].cstep == host[index].cstep &&
                gpu[index].elemsize == host[index].elemsize && gpu[index].elempack == 1,
            "vue Vulkan différente du contrat");
  }
  require(gpu[1].cstep == gpu[2].cstep, "pas des plans d'encodage différents");

  const auto input_stride = static_cast<std::uint32_t>(gpu[0].cstep);
  const auto encode_stride = static_cast<std::uint32_t>(gpu[1].cstep);
  const auto half_stride = static_cast<std::uint32_t>(gpu[3].cstep);
  const auto single_stride = static_cast<std::uint32_t>(gpu[4].cstep);
  const auto encode_flag = static_cast<std::uint32_t>(encode_hwc4);
  const auto pitch = static_cast<std::uint32_t>(output_pitch);
  entry_pipeline.set_local_size_xyz(32, 8, 1);
  bridge_pipeline.set_local_size_xyz(32, 8, 1);
  require(entry_pipeline.create(entry.data(), entry.size() * sizeof(entry[0]),
                                specialization({kWidth, kHeight, kReduce, input_stride, encode_stride,
                                                half_stride, encode_flag, pitch})) == 0,
          "création du pipeline d'entrée impossible");
  require(
      bridge_pipeline.create(bridge.data(), bridge.size() * sizeof(bridge[0]),
                             specialization({kOutWidth, kOutHeight, half_stride, pitch, single_stride})) == 0,
      "création du pipeline FP32 impossible");
  const ncnn::Mat entry_dispatcher(kOutWidth, kOutHeight, static_cast<void*>(nullptr));
  commands.record_pipeline(&entry_pipeline, {gpu[0], gpu[1], gpu[2], gpu[3]}, {}, {}, entry_dispatcher);
  commands.record_pipeline(&bridge_pipeline, {gpu[3], gpu[4]}, {}, gpu[4]);
  commands.record_clone(gpu[3], output_half, opt);
  commands.record_clone(gpu[4], output_single, opt);
  require(!output_half.empty() && !output_single.empty() && commands.submit_and_wait() == 0,
          "soumission Vulkan impossible");
  check_results(output_half, output_single, output_pitch, half_stride, single_stride);
  std::cout << "encode_hwc4=" << encode_hwc4 << " output_pitch=" << output_pitch
            << " elements_par_sortie=" << kOutWidth * kOutHeight * kOutChannels
            << " fp16_bit_exact=1 fp32_bit_exact=1 soumissions=1\n";
}

void run(const ncnn::VulkanDevice* device, const std::vector<std::uint32_t>& entry,
         const std::vector<std::uint32_t>& bridge) {
  require(device && device->is_valid() && device->info.api_version() >= VK_MAKE_VERSION(1, 2, 0) &&
              device->info.support_fp16_storage(),
          "Vulkan 1.2 et le stockage 16 bits sont requis");
  verify_fixture();
  auto frames = half_mat(kWidth, kHeight, 11, 0);
  load_fixture(frames, 6, 0, 0);
  static_cast<std::uint16_t*>(frames.channel(6).data)[0] = kTime;
  for (const int encode_pitch : {0, 4}) {
    std::array<ncnn::Mat, 3> input{frames, half_mat(kWidth, kHeight, 4, encode_pitch),
                                   half_mat(kWidth, kHeight, 4, encode_pitch)};
    load_fixture(input[1], 4, 6, encode_pitch);
    load_fixture(input[2], 4, 10, encode_pitch);
    for (const int output_pitch : {kPaddedChannels, 0})
      run_case(device, entry, bridge, input, encode_pitch != 0, output_pitch);
  }
  std::cout << "gpu=\"" << device->info.device_name() << "\" entry=1920x1088->240x136\n";
}

struct NcnnInstance {
  ~NcnnInstance() { ncnn::destroy_gpu_instance(); }
};

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 4, "usage : replay rife_entry.spv x0_to_f32.spv [--verify-spv | --borrowed | index_gpu]");
    const auto entry = read_shader(argv[1], 4, 8);
    const auto bridge = read_shader(argv[2], 2, 5);
    const std::string_view mode(argv[3]);
    if (mode == "--verify-spv") {
      verify_fixture();
      std::cout << "entry_stockage=4 entry_specialisations=8 pont_stockage=2 pont_specialisations=5\n";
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
        run(*borrowed, entry, bridge);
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
    run(ncnn::get_gpu_device(gpu), entry, bridge);
    std::cout << "device=ncnn_vkdevice\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
