// Sonde isolée NCNN Vulkan 20261020. Aucune initialisation GPU avant les gardes CLI.
// Entrée stdin : NCHW lot=1 en demi-flottants little-endian ; sortie stdout : NCHW FP32.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/net.h>
#include <ncnn/pipeline.h>

#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
#include "../kirari-bake/adopt-device/kirari_adopt.h"
#include "../kirari-bake/kirari_context_probe.h"
#endif

#if !NCNN_VULKAN
#error Un paquet NCNN avec Vulkan est obligatoire.
#endif

namespace {
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int integer(const char* text, int lower, int upper) {
  std::size_t used{};
  const auto value = std::stoll(text, &used, 0);
  require(text[used] == '\0' && value >= lower && value <= upper, "entier hors contrat");
  return static_cast<int>(value);
}

struct Instance {
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
  explicit Instance(const kirari::ncnn_portable::KirariContextProbe& context) {
    using namespace kirari::ncnn_portable;
    context.prove_queue_alive();
    const auto adopted = adopt_context(context.render(), {false, false, false}, QueueUse::Exclusive);
    if (!adopted) throw std::runtime_error(std::string(adopted.error()));
  }
#else
  Instance() { require(ncnn::create_gpu_instance() == 0, "initialisation Vulkan refusée"); }
#endif
  ~Instance() { ncnn::destroy_gpu_instance(); }
  Instance(const Instance&) = delete;
  Instance& operator=(const Instance&) = delete;
};

struct Allocators {
  const ncnn::VulkanDevice* device;
  ncnn::VkAllocator* blob;
  ncnn::VkAllocator* staging;

  explicit Allocators(const ncnn::VulkanDevice* d)
      : device(d), blob(d->acquire_blob_allocator()), staging(d->acquire_staging_allocator()) {
    if (!blob || !staging) {
      if (blob) device->reclaim_blob_allocator(blob);
      if (staging) device->reclaim_staging_allocator(staging);
      throw std::runtime_error("allocateurs Vulkan indisponibles");
    }
  }
  ~Allocators() {
    device->reclaim_staging_allocator(staging);
    device->reclaim_blob_allocator(blob);
  }
  Allocators(const Allocators&) = delete;
  Allocators& operator=(const Allocators&) = delete;
};

std::size_t audit(const ncnn::Net& net) {
  require(net.opt.use_vulkan_compute, "runtime Vulkan désactivé");
  std::size_t compute_layers{};
  for (const auto* layer : net.layers()) {
    require(layer != nullptr, "couche NCNN nulle");
    if (layer->type == "Input") continue; // Le dispatch upstream ne calcule pas Input.
    // Sous-ensemble inspecté des blocs et du SPAN entier. Rejeter les couches personnalisées.
    const auto& type = layer->type;
    require(type == "Convolution" || type == "ConvolutionDepthWise" ||
            type == "Deconvolution" || type == "BinaryOp" || type == "ReLU" ||
            type == "TanH" || type == "Split" || type == "MemoryData" ||
            type == "Concat" || type == "PixelShuffle" || type == "Reorg" ||
            type == "Clip" || type == "Interp",
            "couche hors sous-ensemble audité");
    // NCNN 20261020 : get_masked_option() désactive Vulkan au bit 4.
    if (!layer->support_vulkan || (layer->featmask & (1 << 4)) != 0 ||
        layer->vkdev != net.vulkan_device()) {
      std::cerr << "REPLI INTERDIT " << layer->type << " " << layer->name << '\n';
      throw std::runtime_error("couche sans chemin Vulkan");
    }
    ++compute_layers;
  }
  require(compute_layers > 0, "aucune couche GPU");
  return compute_layers;
}

ncnn::Mat read_input(int c, int h, int w, bool interleaved) {
  static_assert(std::endian::native == std::endian::little);
  const auto scalar_bytes = sizeof(float);
  ncnn::Mat input = interleaved ? ncnn::Mat(w * c, h, scalar_bytes) : ncnn::Mat(w, h, c, scalar_bytes);
  require(!input.empty(), "allocation entrée échouée");
  std::vector<std::uint16_t> row(static_cast<std::size_t>(w));
  for (int channel = 0; channel < c; ++channel) {
    for (int line = 0; line < h; ++line) {
      std::cin.read(reinterpret_cast<char*>(row.data()),
                    static_cast<std::streamsize>(row.size() * sizeof(std::uint16_t)));
      require(static_cast<bool>(std::cin), "stdin FP16 tronquée");
      float* dest = interleaved ? input.row(line) + channel : input.channel(channel).row(line);
      for (int col = 0; col < w; ++col) {
        const auto value = ncnn::float16_to_float32(row[static_cast<std::size_t>(col)]);
        require(std::isfinite(value), "entrée non finie");
        dest[col * (interleaved ? c : 1)] = value;
      }
    }
  }
  require(std::cin.peek() == std::char_traits<char>::eof(), "stdin FP16 trop longue");
  return input;
}

std::vector<std::uint32_t> read_layout_shader(const char* path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto size = file.tellg();
  require(size >= 20 && size <= 1024 * 1024 && size % 4 == 0, "taille SPIR-V invalide");
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / 4);
  file.seekg(0);
  require(static_cast<bool>(file.read(reinterpret_cast<char*>(words.data()), size)),
          "lecture SPIR-V impossible");
  ncnn::ShaderInfo info{};
  require(words.front() == 0x07230203 &&
              ncnn::resolve_shader_info(words.data(), words.size() * sizeof(words[0]), info) == 0 &&
              info.specialization_count == 4 && info.binding_count == 2 && info.binding_types[0] == 1 &&
              info.binding_types[1] == 1 && info.push_constant_count == 0,
          "interface SPIR-V Slang refusée");
  return words;
}

void record_layout(ncnn::VkCompute& command, ncnn::Pipeline& pipeline,
                   const std::vector<std::uint32_t>& shader, const ncnn::VkMat& interleaved,
                   const ncnn::VkMat& planar, bool output) {
  require(!interleaved.empty() && !planar.empty() &&
              planar.dims == 3 && planar.c == 3 && planar.n == 1 && planar.elempack == 1 &&
              planar.elemsize == sizeof(float) &&
              planar.cstep >= static_cast<std::size_t>(planar.w) * static_cast<std::size_t>(planar.h) &&
              planar.cstep <= std::numeric_limits<std::uint32_t>::max() / 3 &&
              interleaved.dims == 2 && interleaved.w == planar.w * 3 && interleaved.h == planar.h &&
              interleaved.n == 1 && interleaved.elempack == 1 && interleaved.elemsize == sizeof(float),
          "formes Slang/NCNN incompatibles");
  std::vector<ncnn::vk_specialization_type> specs(4);
  specs[0].u32 = static_cast<std::uint32_t>(planar.w);
  specs[1].u32 = static_cast<std::uint32_t>(planar.h);
  specs[2].u32 = static_cast<std::uint32_t>(planar.cstep);
  specs[3].u32 = output;
  pipeline.set_local_size_xyz(32, 8, 1);
  require(pipeline.create(shader.data(), shader.size() * sizeof(shader[0]), specs) == 0,
          "pipeline Slang refusé");
  const auto groups = command.pending_dispatch_total();
  command.record_pipeline(&pipeline, {interleaved, planar}, {}, planar);
  require(command.pending_dispatch_total() > groups, "dispatch Slang absent");
}

std::string json_string(std::string_view text) {
  std::string result = "\"";
  for (char ch : text) {
    if (ch == '"' || ch == '\\') result += '\\';
    if (static_cast<unsigned char>(ch) < 0x20) throw std::runtime_error("nom GPU non imprimable");
    result += ch;
  }
  return result + '"';
}

#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
int run(int argc, char** argv, std::optional<kirari::ncnn_portable::KirariContextProbe>& borrowed_context) {
#else
int run(int argc, char** argv) {
#endif
  // L'ordre est volontairement fixe pour éviter un mode de secours implicite.
  require((argc >= 14 && argc <= 17) && std::string_view(argv[1]) == "--require-gpu",
          "usage: ncnn_vulkan --require-gpu INDEX VENDOR NOM PARAM BIN C H W OUT_C OUT_H OUT_W REPS "
          "[PRECISION [WARMUPS [LAYOUT_SPV]]]");
  const auto index = integer(argv[2], 0, 128);
  const auto vendor = integer(argv[3], 1, 65535);
  const std::string expected_name = argv[4];
  require(!expected_name.empty(), "nom du GPU requis");
  const int c = integer(argv[7], 1, 512);
  const int h = integer(argv[8], 1, 4096);
  const int w = integer(argv[9], 1, 4096);
  const int oc = integer(argv[10], 1, 512);
  const int oh = integer(argv[11], 1, 4096);
  const int ow = integer(argv[12], 1, 4096);
  const int reps = integer(argv[13], 0, 30);
  const std::string_view precision = argc >= 15 ? argv[14] : "fp32";
  const int warmups = argc >= 16 ? integer(argv[15], 1, 10) : 1;
  const bool slang_layout = argc == 17;
  require(!slang_layout || (precision == "fp32" && reps == 0 && warmups == 1 && c == 3 && oc == 3),
          "le témoin Slang exige une passe FP32 RGB hors chronométrage");
  const auto layout_shader = slang_layout ? read_layout_shader(argv[16]) : std::vector<std::uint32_t>{};
  require(precision == "fp32" || precision == "fp16-storage" || precision == "fp16-arithmetic",
          "précision inconnue");
  const bool fp16_storage = precision != "fp32";
  const bool fp16_arithmetic = precision == "fp16-arithmetic";
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
  require(index == 0 && !fp16_storage, "le contexte emprunté expose un GPU à l'index 0 en FP32");
  // NCNN crée Reshape dans les convolutions 1×1 même si le graphe ne le déclare pas.
  const std::unique_ptr<ncnn::Layer> reshape(ncnn::create_layer_vulkan("Reshape"));
  require(reshape != nullptr, "le SDK NCNN doit fournir Reshape Vulkan pour les convolutions 1×1");
#endif
  const auto in_elements = static_cast<std::uint64_t>(c) * h * w;
  const auto out_elements = static_cast<std::uint64_t>(oc) * oh * ow;
  require(in_elements <= 64ULL * 1024 * 1024 && out_elements <= 64ULL * 1024 * 1024,
          "volume hors éprouvette");
  const auto host_input = read_input(c, h, w, slang_layout);

#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
  const auto& context = borrowed_context.emplace();
  const auto& render = context.render();
  require(render.pci_vendor == static_cast<std::uint32_t>(vendor) && render.name == expected_name,
          "identité du GPU Kirari différente");
  Instance instance(context);
#else
  Instance instance;
#endif
  require(index < ncnn::get_gpu_count(), "index GPU NCNN indisponible");
  const auto& info = ncnn::get_gpu_info(index);
  require(info.type() == 0 || info.type() == 1, "dispositif logiciel/virtuel interdit");
  require(info.vendor_id() == static_cast<std::uint32_t>(vendor) &&
          expected_name == info.device_name(), "identité GPU différente");
  if (fp16_storage)
    require(info.support_fp16_storage() && info.support_fp16_packed(), "stockage FP16 indisponible");
  if (fp16_arithmetic)
    require(info.support_fp16_arithmetic(), "arithmétique FP16 indisponible");
  const auto* device = ncnn::get_gpu_device(index);
  require(device && device->is_valid(), "GPU Vulkan non valide");
  Allocators allocators(device);
  ncnn::Net net;
  net.set_vulkan_device(device);
  auto& opt = net.opt;
  opt.use_vulkan_compute = true;
  opt.use_fp16_storage = fp16_storage;
  opt.use_fp16_packed = fp16_storage;
  opt.use_fp16_arithmetic = fp16_arithmetic;
  opt.use_fp16_uniform = false;
  opt.use_bf16_storage = false;
  opt.use_bf16_packed = false;
  opt.use_int8_inference = false;
  opt.use_int8_storage = false;
  opt.use_int8_packed = false;
  opt.use_int8_arithmetic = false;
  opt.use_int8_uniform = false;
  opt.use_packing_layout = false;
  opt.num_threads = 2;
  opt.blob_vkallocator = allocators.blob;
  opt.workspace_vkallocator = allocators.blob;
  opt.staging_vkallocator = allocators.staging;
  require(net.load_param(argv[5]) == 0, "load_param refusé");
  (void)audit(net); // Avant transfert des poids.
  require(net.load_model(argv[6]) == 0, "load_model refusé");
  const auto layer_count = audit(net);
  require(opt.use_fp16_storage == fp16_storage && opt.use_fp16_packed == fp16_storage &&
          opt.use_fp16_arithmetic == fp16_arithmetic, "précision modifiée par le runtime");
  require(net.input_indexes().size() == 1 && net.output_indexes().size() == 1,
          "ABI non scalaire en entrée/sortie");

  ncnn::VkMat dev_input;
  const auto upload_start = Clock::now();
  {
    ncnn::VkCompute upload(device);
    if (slang_layout) upload.record_clone(host_input, dev_input, opt);
    else upload.record_upload(host_input, dev_input, opt);
    require(!dev_input.empty(), "upload vide");
    require(upload.submit_and_wait() == 0, "upload non soumis");
  }
  const int requested_bits = fp16_storage ? 16 : 32;
  require(dev_input.elembits() == requested_bits, "format entrée device inattendu");
  require(dev_input.h == h && dev_input.n == 1 &&
              (slang_layout ? (dev_input.dims == 2 && dev_input.w == w * c && dev_input.elempack == 1)
                            : (dev_input.dims == 3 && dev_input.w == w && dev_input.c * dev_input.elempack == c)),
          "forme entrée device inattendue");
  const double upload_ms = elapsed_ms(upload_start);

  ncnn::VkMat interleaved_output;
  std::size_t model_input_offset{};
  std::size_t model_output_offset{};
  auto compute = [&](ncnn::VkMat& dev_output) {
    const auto start = Clock::now();
    auto ex = net.create_extractor();
    ex.set_blob_vkallocator(allocators.blob);
    ex.set_workspace_vkallocator(allocators.blob);
    ex.set_staging_vkallocator(allocators.staging);
    std::optional<ncnn::Pipeline> ingest, pack;
    ncnn::VkMat model_input;
    ncnn::VkCompute command(device);
    const ncnn::VkMat* input = &dev_input;
    if (slang_layout) {
      model_input.create(w, h, c, sizeof(float), 1, allocators.blob);
      ingest.emplace(device);
      record_layout(command, *ingest, layout_shader, dev_input, model_input, false);
      model_input_offset = model_input.buffer_offset();
      input = &model_input;
    }
    const auto groups_before_inference = command.pending_dispatch_total();
    require(ex.input(net.input_indexes()[0], *input) == 0, "entrée GPU refusée");
    require(ex.extract(net.output_indexes()[0], dev_output, command) == 0, "sortie GPU refusée");
    require(!dev_output.empty() &&
                (!slang_layout || command.pending_dispatch_total() > groups_before_inference),
            "inférence Vulkan absente");
    if (slang_layout) {
      require(dev_output.w == ow && dev_output.h == oh && dev_output.c == oc, "forme de sortie NCNN inattendue");
      interleaved_output.create(ow * oc, oh, sizeof(float), allocators.blob);
      pack.emplace(device);
      record_layout(command, *pack, layout_shader, interleaved_output, dev_output, true);
      model_output_offset = dev_output.buffer_offset();
    }
    require(command.submit_and_wait() == 0, "calcul non soumis");
    return elapsed_ms(start);
  };
  ncnn::VkMat dev_output;
  for (int i = 0; i < warmups; ++i) {
    dev_output.release();
    (void)compute(dev_output);
    (void)audit(net);
  }
  std::vector<double> service_ms;
  for (int iteration = 0; iteration < reps; ++iteration) {
    dev_output.release(); // nouveau calcul sur la même entrée device.
    service_ms.push_back(compute(dev_output));
    (void)audit(net); // hors intervalle chronométré
  }
  require(dev_output.elembits() == requested_bits, "format sortie device inattendu");
  require(dev_output.dims == 3 && dev_output.c * dev_output.elempack == oc &&
          dev_output.h == oh && dev_output.w == ow && dev_output.n == 1, "forme sortie device inattendue");

  ncnn::Mat output;
  const auto download_start = Clock::now();
  {
    ncnn::VkCompute download(device);
    if (slang_layout) download.record_clone(interleaved_output, output, opt);
    else download.record_download(dev_output, output, opt);
    require(download.submit_and_wait() == 0 && !output.empty(), "download refusé");
  }
  const double download_ms = elapsed_ms(download_start);
  require(output.h == oh && output.elempack == 1 && output.elemsize == sizeof(float) &&
              (slang_layout ? (output.dims == 2 && output.w == ow * oc)
                            : (output.dims == 3 && output.w == ow && output.c == oc)),
          "forme/format sortie incorrects");
  std::vector<float> planar_row(slang_layout ? static_cast<std::size_t>(ow) : 0);
  for (int channel = 0; channel < oc; ++channel) {
    for (int line = 0; line < oh; ++line) {
      const float* source = slang_layout ? output.row(line) + channel : output.channel(channel).row(line);
      if (slang_layout) {
        for (int col = 0; col < ow; ++col) planar_row[col] = source[col * oc];
        source = planar_row.data();
      }
      require(std::all_of(source, source + ow, [](float f) { return std::isfinite(f); }),
              "sortie non finie");
      std::cout.write(reinterpret_cast<const char*>(source), static_cast<std::streamsize>(ow * sizeof(float)));
      require(static_cast<bool>(std::cout), "stdout FP32 refusée");
    }
  }
  std::cerr << "KIRARI_NCNN_RESULT {\"device\":" << json_string(info.device_name())
            << ",\"vendor\":" << info.vendor_id() << ",\"device_id\":" << info.device_id()
            << ",\"driver_version\":" << info.driver_version() << ",\"device_index\":" << index
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
            << ",\"borrowed_kirari_vkdevice\":true"
#endif
            << ",\"layer_audit_non_input\":" << layer_count
            << ",\"precision\":" << json_string(precision) << ",\"cpu_fallback\":false"
            << ",\"fp16_packed\":" << (opt.use_fp16_packed ? "true" : "false")
            << ",\"fp16_storage\":" << (opt.use_fp16_storage ? "true" : "false")
            << ",\"fp16_arithmetic\":" << (opt.use_fp16_arithmetic ? "true" : "false")
            << ",\"device_input_bits\":" << dev_input.elembits()
            << ",\"device_output_bits\":" << dev_output.elembits()
            << ",\"device_input_elempack\":" << dev_input.elempack
            << ",\"device_output_elempack\":" << dev_output.elempack
            << ",\"explicit_h2d_count\":1,\"explicit_d2h_count\":1"
            << ",\"logical_h2d_bytes\":" << in_elements * (dev_input.elembits() / 8)
            << ",\"logical_d2h_bytes\":" << out_elements * (dev_output.elembits() / 8)
            << ",\"host_input_fp16_bytes\":" << in_elements * sizeof(std::uint16_t)
            << ",\"host_output_fp32_bytes\":" << out_elements * sizeof(float);
  if (slang_layout) {
    std::cerr << ",\"slang_layout\":{\"stages\":2,\"chain_submissions\":1,\"explicit_boundary_copies\":0"
              << ",\"model_input_offset\":" << model_input_offset
              << ",\"model_output_offset\":" << model_output_offset << '}';
  }
  if (reps > 0) std::cerr << ",\"upload_ms_host\":" << upload_ms
                          << ",\"download_ms_host\":" << download_ms;
  std::cerr << ",\"warmups\":" << warmups << ",\"service_ms_host_excluding_explicit_io\":[";
  for (std::size_t i = 0; i < service_ms.size(); ++i) {
    if (i) std::cerr << ',';
    std::cerr << service_ms[i];
  }
  std::cerr << "]}\n";
  return 0;
}
} // namespace

int main(int argc, char** argv) {
  try {
    std::ios::sync_with_stdio(false);
#if defined(KIRARI_NCNN_ADOPT_CONTEXT)
    std::optional<kirari::ncnn_portable::KirariContextProbe> borrowed_context;
    const int status = run(argc, argv, borrowed_context);
    borrowed_context->prove_queue_alive();
    std::cerr << "file_kirari_valide_apres_arret_ncnn=1\n";
    return status;
#else
    return run(argc, argv);
#endif
  } catch (const std::exception& error) {
    std::cerr << "ECHEC NCNN VULKAN: " << error.what() << '\n';
    return 2;
  }
}
