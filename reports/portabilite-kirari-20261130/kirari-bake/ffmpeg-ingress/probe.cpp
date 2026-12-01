#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <ncnn/command.h>
#include <ncnn/datareader.h>
#include <ncnn/gpu.h>
#include <ncnn/net.h>
#include <ncnn/pipeline.h>
#include <stdexcept>
#include <string_view>

#include "../adopt-device/kirari_adopt.h"
#ifdef KIRARI_DECODE_PRESENT
#include "../rife-capture-bridge/placebo_probe.h"
#include "kernels/ref/color.h"
#include "kernels/ref/half.h"
#include "kernels/spec/tolerance.h"
#endif
#include "native.h"

namespace {
using namespace kirari::bake::ingress;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class T>
std::vector<T> load(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  require(size > 0 && static_cast<std::size_t>(size) % sizeof(T) == 0, "taille de fichier invalide");
  std::vector<T> data(static_cast<std::size_t>(size) / sizeof(T));
  input.seekg(0);
  require(static_cast<bool>(input.read(reinterpret_cast<char*>(data.data()), size)), "lecture incomplète");
  return data;
}

struct Fixture {
  Profile profile;
  std::vector<std::uint8_t> yuv;
  std::vector<std::uint32_t> spirv;
};

std::vector<std::uint8_t> inspect_oracle(const std::filesystem::path& oracle, Profile profile) {
  auto yuv = load<std::uint8_t>(oracle);
  const int bytes = profile.bytes();
  require(yuv.size() == static_cast<std::size_t>(kFrames * bytes), "oracle 4:2:0 incomplet");
  require(!std::equal(yuv.begin(), yuv.begin() + bytes, yuv.begin() + bytes),
          "les deux images de référence doivent différer");
  if (profile.p010) {
    for (std::size_t i = 0; i < yuv.size(); i += 2)
      require((yuv[i] & 63) == 0, "six bits de remplissage P010 non nuls dans l'oracle logiciel");
  }
  return yuv;
}

Fixture inspect(const std::filesystem::path& oracle, const std::filesystem::path& shader, Profile profile) {
  return {profile, inspect_oracle(oracle, profile), load<std::uint32_t>(shader)};
}

void inspect_shader(const std::vector<std::uint32_t>& code) {
  require(code.size() >= 5 && code[0] == 0x07230203, "signature SPIR-V incorrecte");
  ncnn::ShaderInfo info{};
  require(ncnn::resolve_shader_info(code.data(), code.size() * sizeof(std::uint32_t), info) == 0 &&
              info.binding_count == 2 && info.push_constant_count == 3 && info.specialization_count == 0 &&
              info.binding_types[0] == 1 && info.binding_types[1] == 1,
          "ABI de shader inattendue");
}

int source_code(const std::uint8_t* expected, Profile profile, int x, int y, int c) {
  const int pixel = y * profile.width + x;
  const int uv = profile.pixels() + (y / 2) * profile.width + (x / 2) * 2;
  const int index = (c == 0 ? pixel : uv + c - 1) * profile.code_bytes();
  const int word = profile.p010 ? (expected[index] | (expected[index + 1] << 8)) / 64 : expected[index];
  return word - profile.center();
}

#ifdef KIRARI_DECODE_PRESENT
namespace k = kirari::kernels;

k::RgbImage rgb_oracle(const std::uint8_t* expected, Profile profile) {
  k::YuvImage yuv(profile.p010 ? k::Format::P010 : k::Format::Nv12, profile.width, profile.height, 0, 0, 0);
  const auto word_at = [&](std::size_t sample) {
    const auto offset = sample * static_cast<std::size_t>(profile.code_bytes());
    const int word = profile.p010 ? expected[offset] | (expected[offset + 1] << 8) : expected[offset];
    return static_cast<std::uint16_t>(word);
  };
  for (std::size_t j = 0; j < yuv.y.data.size(); ++j) yuv.y.data[j] = word_at(j);
  for (std::size_t j = 0; j < yuv.u.data.size(); ++j) {
    const auto uv = yuv.y.data.size() + 2 * j;
    yuv.u.data[j] = word_at(uv);
    yuv.v.data[j] = word_at(uv + 1);
  }
  const k::ref::ColorSpec color{.matrix = profile.p010 ? k::Matrix::Bt2020Ncl : k::Matrix::Bt709,
                                .range = k::Range::Limited,
                                .siting = k::Siting::Left};
  auto oracle = k::ref::yuv_to_rgb(yuv, color);
  if (!oracle) throw std::runtime_error(oracle.error().detail);
  return std::move(*oracle);
}

void compare_rgb(const ncnn::Mat& actual, const k::RgbImage& expected, int index) {
  require(!actual.empty() && actual.dims == 3 && actual.w == expected.width() &&
              actual.h == expected.height() && actual.c == 3 && actual.elemsize == 2 && actual.elempack == 1,
          "vue RGB FP16 téléchargée invalide");
  float max_error = 0.0F;
  double square = 0.0;
  std::size_t count = 0, words_different = 0;
  for (int c = 0; c < 3; ++c) {
    const auto* words = static_cast<const std::uint16_t*>(actual.channel(c).data);
    const auto& plane = expected.planes[static_cast<std::size_t>(c)].data;
    for (std::size_t j = 0; j < plane.size(); ++j) {
      const auto got = k::ref::half_to_float(words[j]);
      require(std::isfinite(got), "code RGB GPU non fini");
      const auto error = std::abs(got - plane[j]);
      max_error = std::max(max_error, error);
      square += static_cast<double>(error) * error;
      words_different += words[j] != k::ref::float_to_half(plane[j]);
    }
    count += plane.size();
  }
  std::cout << "image=" << index << " rgb_mots=" << count << " fp16_mots_differents=" << words_different
            << " ecart_max_fp32=" << max_error
            << " rms_fp32=" << std::sqrt(square / static_cast<double>(count))
            << " borne=" << k::tolerance::kRgbF16 << '\n';
  require(max_error <= k::tolerance::kRgbF16, "écart à la référence RGB de Kirari");
}

void run_rgb(Native& host, const ncnn::VulkanDevice* device, Profile profile,
             const std::vector<std::uint8_t>& yuv) {
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.blob_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  const ncnn::VkMat reserved_prefix(64, std::size_t{4}, 1, &blob);
  require(!reserved_prefix.empty(), "préfixe de sous-allocation indisponible");
  for (int i = 0; i < kFrames; ++i) {
    const ncnn::VkMat rgb(profile.width, profile.height, 3, std::size_t{2}, 1, &blob);
    const auto pixels = static_cast<std::size_t>(profile.pixels());
    const auto bytes = 6 * pixels;
    require(!rgb.empty() && rgb.cstep == pixels && rgb.buffer_capacity() >= bytes, "RGB GPU dense requis");
    ncnn::VkMat consumed;
    ncnn::VkCompute commands(device);
    commands.record_clone(rgb, consumed, opt);
    require(!consumed.empty() &&
                (rgb.buffer() != consumed.buffer() || rgb.buffer_offset() != consumed.buffer_offset()),
            "une nouvelle vue NCNN de consommation est requise");
    struct Drain {
      Native& host;
      ~Drain() {
        if (!host.drain()) std::terminate();
      }
    } drain{host};
    const auto ingress = host.ingest_rgb(
        i, {reinterpret_cast<std::uintptr_t>(rgb.buffer()), rgb.buffer_offset(), rgb.buffer_capacity()});
    const auto& color = ingress.color;
    require(color.matrix == (profile.p010 ? kirari::ColorMatrix::Bt2020Ncl : kirari::ColorMatrix::Bt709) &&
                color.range == kirari::ColorRange::Limited && color.siting == kirari::ChromaSiting::Left,
            "métadonnées de la fixture RGB inattendues");
    const ncnn::VkComputeTimelinePoint begin{reinterpret_cast<VkSemaphore>(ingress.ready.semaphore),
                                             ingress.ready.value};
    const ncnn::VkComputeTimelinePoint done{reinterpret_cast<VkSemaphore>(ingress.done.semaphore),
                                            ingress.done.value};
    require(
        commands.submit_async(&begin, done) == VK_SUCCESS && commands.wait_async(5'000'000'000) == VK_SUCCESS,
        "échec de la consommation GPU du RGB via le point prêt");
    ncnn::Mat downloaded;
    ncnn::VkCompute verify(device);
    verify.record_clone(consumed, downloaded, opt);
    require(verify.submit_and_wait() == VK_SUCCESS, "téléchargement de vérification RGB impossible");
    std::cout << "pts_us=" << ingress.pts_us << " ffmpeg_attendu=" << ingress.decoded_value
              << " ffmpeg_rendu=" << ingress.returned_value << " format=" << (profile.p010 ? "P010" : "NV12")
              << " cstep=" << rgb.cstep << " offset_gpu=" << rgb.buffer_offset() << ' ';
    const auto oracle = rgb_oracle(yuv.data() + i * profile.bytes(), profile);
    compare_rgb(downloaded, oracle, i);
  }
}

struct Presentation {
  kirari::bake::PlaceboProbe& host;
  const std::vector<std::uint32_t>& shader;
  std::filesystem::path directory;
};

void compare_ring(const std::filesystem::path& path, const std::uint8_t* expected, Profile profile) {
  const auto rgba = load<std::uint16_t>(path);
  require(rgba.size() == static_cast<std::size_t>(profile.pixels() * 4), "taille RGBA16 du slot incorrecte");
  int max_error = 0;
  std::size_t changed = 0;
  for (int y = 0; y < profile.height; ++y) {
    for (int x = 0; x < profile.width; ++x) {
      const auto offset = static_cast<std::size_t>(y * profile.width + x) * 4;
      require(rgba[offset + 3] == 65535, "alpha du slot incorrect");
      for (int c = 0; c < 3; ++c) {
        const int relu = std::max(source_code(expected, profile, x, y, c), 0);
        const int unorm = (relu * 65535 + profile.center() / 2) / profile.center();
        const int error = std::abs(rgba[offset + static_cast<std::size_t>(c)] - unorm);
        changed += error != 0;
        max_error = std::max(max_error, error);
      }
    }
  }
  std::cout << "slot_rgba16=" << rgba.size() << " codes_differents=" << changed
            << " erreur_rgba16_max=" << max_error << '\n';
  require(max_error <= 1, "écart à l'oracle des codes RGBA16 supérieur à un code UNORM");
}
#endif

void compare(const ncnn::Mat& tensor, const ncnn::Mat& relu, const std::uint8_t* expected, Profile profile) {
  for (const ncnn::Mat* m : {&tensor, &relu})
    require(!m->empty() && m->dims == 3 && m->w == profile.width && m->h == profile.height && m->c == 3 &&
                m->elemsize == sizeof(float) && m->elempack == 1,
            "vue de vérification incompatible");
  std::array<int, 3> mismatched{};
  std::array<float, 3> max_error{};
  std::array<int, 3> mismatched_relu{};
  for (int c = 0; c < 3; ++c) {
    const auto channel = static_cast<std::size_t>(c);
    const auto* actual = static_cast<const float*>(tensor.channel(c).data);
    const auto* filtered = static_cast<const float*>(relu.channel(c).data);
    for (int y = 0; y < profile.height; ++y) {
      for (int x = 0; x < profile.width; ++x) {
        const int pixel = y * profile.width + x;
        const float value = static_cast<float>(source_code(expected, profile, x, y, c));
        if (actual[pixel] != value) {
          ++mismatched[channel];
          max_error[channel] = std::max(max_error[channel], std::abs(actual[pixel] - value));
        }
        if (filtered[pixel] != std::max(value, 0.0F)) ++mismatched_relu[channel];
      }
    }
  }
  std::cout << "erreurs_ingress_yuv=" << mismatched[0] << ',' << mismatched[1] << ',' << mismatched[2]
            << " max_ingress_yuv=" << max_error[0] << ',' << max_error[1] << ',' << max_error[2]
            << " erreurs_relu_yuv=" << mismatched_relu[0] << ',' << mismatched_relu[1] << ','
            << mismatched_relu[2] << '\n';
  const std::array<int, 3> zero{};
  require(mismatched == zero && mismatched_relu == zero, "écart à l'oracle FFmpeg logiciel");
}

void run(Native& host, const ncnn::VulkanDevice* device, const Fixture& data
#ifdef KIRARI_DECODE_PRESENT
         ,
         const Presentation* presentation = nullptr
#endif
) {
  const auto& profile = data.profile;
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.use_vulkan_compute = true;
  opt.use_packing_layout = false;
  opt.use_fp16_storage = false;
  opt.use_fp16_packed = false;
  opt.use_fp16_arithmetic = false;
  opt.use_bf16_storage = false;
  opt.use_bf16_packed = false;
  opt.use_int8_inference = false;
  opt.blob_vkallocator = &blob;
  opt.workspace_vkallocator = &blob;
  opt.staging_vkallocator = &staging;

  ncnn::Pipeline pipeline(device);
  pipeline.set_local_size_xyz(64, 1, 1);
  require(pipeline.create(data.spirv.data(), data.spirv.size() * sizeof(std::uint32_t), {}) == 0,
          "pipeline Slang inutilisable par NCNN");

#ifdef KIRARI_DECODE_PRESENT
  ncnn::Pipeline packing(device);
  if (presentation) {
    packing.set_local_size_xyz(64, 1, 1);
    require(packing.create(presentation->shader.data(), presentation->shader.size() * sizeof(std::uint32_t),
                           {}) == 0,
            "pipeline de sortie Slang inutilisable par NCNN");
  }
#endif

  ncnn::Net net;
  net.opt = opt;
  net.set_vulkan_device(device);
  require(net.load_param_mem("7767517\n2 2\nInput input 0 1 in\nReLU positive 1 1 in out\n") == 0,
          "chargement du réseau de vérification impossible");
  const unsigned char no_weights[] = {0, 0, 0, 0};
  const unsigned char* weights = no_weights;
  const ncnn::DataReaderFromMemory reader(weights);
  require(net.load_model(reader) == 0, "initialisation ReLU impossible");

  for (int i = 0; i < kFrames; ++i) {
    const ncnn::VkMat encoded(profile.bytes() / 4, std::size_t{4}, 1, &blob);
    const ncnn::VkMat tensor(profile.width, profile.height, 3, sizeof(float), 1, &blob);
    require(!encoded.empty() && !tensor.empty() &&
                tensor.cstep >= static_cast<std::size_t>(profile.pixels()) && tensor.cstep <= INT32_MAX &&
                encoded.buffer_capacity() >= static_cast<std::size_t>(profile.bytes()),
            "vues Vulkan d'ingestion invalides");

    auto ex = net.create_extractor();
    ex.set_light_mode(false);  // Conserver l'entrée Slang pour l'oracle du même rejeu.
    ncnn::VkMat result;
#ifdef KIRARI_DECODE_PRESENT
    ncnn::VkMat packed;
#endif
    ncnn::VkCompute commands(device);
    std::vector<ncnn::vk_constant_type> constants(3);
    constants[0].i = profile.width;
    constants[1].i = profile.height;
    constants[2].i = static_cast<std::int32_t>(tensor.cstep);
    const ncnn::Mat dispatcher(profile.pixels(), nullptr, std::size_t{4});
    commands.record_pipeline(&pipeline, {encoded, tensor}, {}, constants, dispatcher);
    require(ex.input("in", tensor) == 0 && ex.extract("out", result, commands) == 0 && !result.empty() &&
                commands.pending_dispatch_total() >= 2 &&
                (result.buffer() != tensor.buffer() || result.buffer_offset() != tensor.buffer_offset()),
            "Slang et ReLU GPU attendus sur deux vues indépendantes");

#ifdef KIRARI_DECODE_PRESENT
    if (presentation) {
      require(result.cstep >= static_cast<std::size_t>(profile.pixels()) && result.cstep <= INT32_MAX &&
                  result.elemsize == sizeof(float) && result.elempack == 1 && result.w == profile.width &&
                  result.h == profile.height && result.c == 3,
              "vue planaire incompatible avec le ring");
      packed.create(profile.pixels() * 3, std::size_t{2}, 1, &blob);
      require(!packed.empty() && packed.buffer_capacity() >= static_cast<std::size_t>(profile.pixels() * 6),
              "vue FP16 du ring indisponible");
      constants[2].i = static_cast<std::int32_t>(result.cstep);
      commands.record_pipeline(&packing, {result, packed}, {}, constants, dispatcher);
      require(commands.pending_dispatch_total() >= 3, "sortie Slang du ring non enregistrée");
    }
#endif

    struct Drain {
      Native& host;
      ~Drain() {
        if (!host.drain()) std::terminate();
      }
    } drain{host};
    const auto access = host.copy(i, reinterpret_cast<std::uintptr_t>(encoded.buffer()),
                                  encoded.buffer_offset(), encoded.buffer_capacity());
    const ncnn::VkComputeTimelinePoint begin{reinterpret_cast<VkSemaphore>(access.copied.semaphore),
                                             access.copied.value};
    Point completion = access.inferred;
#ifdef KIRARI_DECODE_PRESENT
    if (presentation) completion = {presentation->host.completion(), static_cast<std::uint64_t>(i + 1)};
#endif
    const ncnn::VkComputeTimelinePoint end{reinterpret_cast<VkSemaphore>(completion.semaphore),
                                           completion.value};
    require(commands.submit_async(&begin, end) == VK_SUCCESS, "échec de la chaîne decode → Vulkan → NCNN");
#ifdef KIRARI_DECODE_PRESENT
    if (presentation) {
      const auto path = presentation->directory / ("image-" + std::to_string(i) + ".rgba16");
      presentation->host.render_slot(reinterpret_cast<std::uintptr_t>(packed.buffer()),
                                     packed.buffer_offset(), static_cast<std::size_t>(profile.pixels() * 6),
                                     completion.value, path);
      compare_ring(path, data.yuv.data() + i * profile.bytes(), profile);
    }
#endif
    require(commands.wait_async(5'000'000'000) == VK_SUCCESS, "le calcul NCNN ne s'est pas retiré");

    // Téléchargement de vérification des vues planaires, après le passage au ring le cas échéant.
    ncnn::Mat cpu_ingress, cpu_result;
    ncnn::VkCompute verify(device);
    verify.record_clone(tensor, cpu_ingress, opt);
    verify.record_clone(result, cpu_result, opt);
    require(verify.submit_and_wait() == VK_SUCCESS, "téléchargement de vérification impossible");
    std::cout << "image=" << i << " pts_us=" << access.pts_us << " ffmpeg_attendu=" << access.decoded_value
              << " ffmpeg_rendu=" << access.returned_value << " format=" << (profile.p010 ? "P010" : "NV12")
              << " octets=" << profile.bytes() << " uv_offset=" << profile.chroma_offset()
              << " y_uv_pitch_octets=" << profile.width * profile.code_bytes()
              << " offset_gpu=" << encoded.buffer_offset() << ' ';
    compare(cpu_ingress, cpu_result, data.yuv.data() + i * profile.bytes(), profile);
  }
  std::cout << "ffmpeg_vulkan_ncnn_meme_device=1 decode_hote=0 copies_image_tampon_par_image=1\n";
}
}  // namespace

int main(int argc, char** argv) try {
  static_assert(std::endian::native == std::endian::little);
  struct Release {
    ~Release() { ncnn::destroy_gpu_instance(); }
  };
#ifdef KIRARI_DECODE_PRESENT
  const std::string_view mode = argc > 1 ? argv[1] : "";
  const bool p010 = mode == "--placebo-p010" || mode == "--p010-preflight" || mode == "--rgb-p010" ||
                    mode == "--rgb-p010-preflight";
  const auto profile = p010 ? kP010 : kNv12;
  if (argc == 3 && (mode == "--rgb-preflight" || mode == "--rgb-p010-preflight")) {
    const auto yuv = inspect_oracle(argv[2], profile);
    for (int i = 0; i < kFrames; ++i) {
      const auto oracle = rgb_oracle(yuv.data() + i * profile.bytes(), profile);
      require(oracle.width() == profile.width && oracle.height() == profile.height, "oracle RGB invalide");
      for (const auto& plane : oracle.planes)
        require(std::all_of(plane.data.begin(), plane.data.end(), [](float v) { return std::isfinite(v); }),
                "code RGB de référence non fini");
    }
    std::cout << "preflight_rgb=1 images=" << kFrames << " format=" << (p010 ? "P010" : "NV12")
              << " largeur=" << profile.width << " hauteur=" << profile.height << '\n';
    return 0;
  }
  if (argc == 5 && (mode == "--rgb" || mode == "--rgb-p010")) {
    const auto yuv = inspect_oracle(argv[3], profile);
    kirari::bake::PlaceboProbe renderer(profile.width, profile.height, argv[4], true);
    Native host(argv[2], renderer.render(), renderer.decode_device(), profile);
    const auto device = kirari::ncnn_portable::adopt_context(host.device(), {true, false, false},
                                                             kirari::ncnn_portable::QueueUse::Shared);
    if (!device) throw std::runtime_error(std::string(device.error()));
    const Release release;
    run_rgb(host, *device, profile, yuv);
    std::cout << "renderer_proprietaire=libplacebo lecteur_rgb_production=1 consommation_ncnn_timeline=1\n";
    return 0;
  }
  if (argc == 5 && (mode == "--placebo-preflight" || mode == "--p010-preflight")) {
    const auto data = inspect(argv[2], argv[3], profile);
    inspect_shader(data.spirv);
    inspect_shader(load<std::uint32_t>(argv[4]));
    std::cout << "preflight_placebo=1 images=" << kFrames << " octets=" << data.yuv.size()
              << " format=" << (p010 ? "P010" : "NV12") << " abi=storage:2,push:3 shaders=2\n";
    return 0;
  }
  if (argc == 8 && (mode == "--placebo" || mode == "--placebo-p010")) {
    const auto data = inspect(argv[3], argv[4], profile);
    inspect_shader(data.spirv);
    const auto packing = load<std::uint32_t>(argv[5]);
    inspect_shader(packing);
    require(std::filesystem::create_directory(argv[7]), "nouveau répertoire de résultats requis");
    kirari::bake::PlaceboProbe renderer(profile.width, profile.height, argv[6], true);
    Native host(argv[2], renderer.render(), renderer.decode_device(), profile);
    const auto device = kirari::ncnn_portable::adopt_context(host.device(), {true, false, false},
                                                             kirari::ncnn_portable::QueueUse::Shared);
    if (!device) throw std::runtime_error(std::string(device.error()));
    const Release release;
    const Presentation presentation{renderer, packing, argv[7]};
    run(host, *device, data, &presentation);
    std::cout << "renderer_proprietaire=libplacebo slot_reutilise=1 soumissions_file_partagee="
              << renderer.ncnn_submissions() << '\n';
    return 0;
  }
#endif
  require(argc == 4, "usage : ffmpeg_ingress CLIP|--preflight ORACLE_NV12 SPIRV");
  const auto fixture = inspect(argv[2], argv[3], kNv12);
  inspect_shader(fixture.spirv);
  if (std::string_view(argv[1]) == "--preflight") {
    std::cout << "preflight=1 images=" << kFrames << " nv12_octets=" << fixture.yuv.size()
              << " abi=storage:2,push:3\n";
    return 0;
  }
  Native host(argv[1]);
  const auto device =
      kirari::ncnn_portable::adopt_context(host.device(), {}, kirari::ncnn_portable::QueueUse::Shared);
  if (!device) throw std::runtime_error(std::string(device.error()));
  const Release release;
  run(host, *device, fixture);
  return 0;
} catch (const std::exception& error) {
  std::cerr << "ffmpeg_ingress: " << error.what() << '\n';
  return 1;
}
