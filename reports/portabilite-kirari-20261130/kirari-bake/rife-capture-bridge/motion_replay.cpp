#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <ncnn/command.h>
#include <ncnn/layer.h>
#include <ncnn/net.h>
#include <ncnn/pipeline.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../adopt-device/kirari_adopt.h"
#include "../kirari_context_probe.h"
#include "../rife-finish/finish_motion_abi.h"
#include "core/frame.h"
#include "kernels/spec/rife_fused.h"
#if defined(KIRARI_NCNN_ASYNC_PRESENT)
#include "placebo_probe.h"
#include "span-endpoints/span_endpoints.h"
#endif
#if defined(KIRARI_NCNN_MEDIA_PRESENT)
#include "../ffmpeg-ingress/native.h"
#endif
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
#include "../span-native-graph/shared_span.h"
#include "gpu-phase-timestamps/phase_plan.h"
#include "production-present/production_screen.h"
#include "core/clock.h"
#endif

namespace {
namespace fs = std::filesystem;
using kirari::kernels::FusedDims;
using kirari::kernels::RifeFusedPlan;
constexpr int height = 1088;
constexpr int width = 1920;
constexpr int active_top = 4;
constexpr int active_height = height - 2 * active_top;
constexpr RifeFusedPlan plan{5, {8, 8, 4, 2, 1}};
static_assert(kirari::kernels::rife_fused_size_valid(plan, height, width));
static_assert(std::endian::native == std::endian::little);
constexpr FusedDims rgb{3, height, width};
constexpr FusedDims encoding{4, height, width};
constexpr FusedDims mask_dims{1, height, width};

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

bool matches(const ncnn::VkMat& mat, const FusedDims& shape, std::size_t scalar_size) {
  return !mat.empty() && mat.n == 1 && mat.dims == 3 && mat.w == shape.width && mat.h == shape.height &&
         (mat.elempack == 1 || mat.elempack == 4) && mat.c * mat.elempack == shape.channels &&
         mat.elemsize == scalar_size * mat.elempack;
}

std::uint32_t stride(const ncnn::VkMat& mat) {
  require(mat.cstep > 0 && mat.cstep <= UINT32_MAX, "pas de plan non représentable");
  return static_cast<std::uint32_t>(mat.cstep);
}

ncnn::VkMat allocate(const FusedDims& view, std::size_t bytes, ncnn::VkAllocator& allocator) {
  ncnn::VkMat buffer(view.width, view.height, view.channels, bytes, 1, &allocator);
  require(matches(buffer, view, bytes), "allocation d'un tenseur mouvement impossible");
  return buffer;
}

ncnn::Mat read_pair(const fs::path& path) {
  ncnn::Mat mat(width, height, 11, 2U, 1);
  require(!mat.empty() && mat.cstep == static_cast<std::size_t>(width) * height, "paire hôte non contiguë");
  std::ifstream stream(path, std::ios::binary);
  require(static_cast<bool>(stream.read(static_cast<char*>(mat.data), mat.total() * 2)) &&
              stream.peek() == std::char_traits<char>::eof(),
          "fichier de paire FP16 de taille incorrecte");
  return mat;
}

void write_half(const fs::path& path, const ncnn::Mat& mat, FusedDims want) {
  require(!mat.empty() && mat.n == 1 && mat.dims == 3 && mat.w == want.width && mat.h == want.height &&
              mat.c == want.channels && mat.elempack == 1 && mat.elemsize == 2,
          "sortie mouvement FP16 incorrecte");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  const auto plane = static_cast<std::streamsize>(want.width) * want.height * 2;
  for (int c = 0; c < mat.c; ++c) {
    const auto channel = mat.channel(c);
    out.write(static_cast<const char*>(channel.data), plane);
  }
  out.close();
  require(static_cast<bool>(out), "écriture du mouvement impossible");
}

void write_diagnostic(const fs::path& path, const ncnn::Mat& mat, FusedDims want) {
  require(!mat.empty() && mat.n == 1 && mat.dims == 3 && mat.w == want.width && mat.h == want.height &&
              (mat.elempack == 1 || mat.elempack == 4) && mat.c * mat.elempack == want.channels &&
              mat.elemsize == sizeof(float) * mat.elempack,
          "tenseur de diagnostic FP32 incorrect");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  const std::size_t pixels = static_cast<std::size_t>(want.width) * want.height;
  std::vector<float> channel(pixels);
  for (int c = 0; c < want.channels; ++c) {
    const auto group = mat.channel(c / mat.elempack);
    const auto* values = static_cast<const float*>(group.data);
    for (std::size_t p = 0; p < pixels; ++p) channel[p] = values[p * mat.elempack + c % mat.elempack];
    out.write(reinterpret_cast<const char*>(channel.data()), pixels * sizeof(float));
  }
  out.close();
  require(static_cast<bool>(out), "écriture du diagnostic impossible");
}

struct Shader {
  const ncnn::VulkanDevice* device;
  std::vector<std::uint32_t> words;
  int block_x;
  int block_y;
  std::vector<std::pair<std::vector<std::uint32_t>, std::unique_ptr<ncnn::Pipeline>>> pipelines;

  Shader(const ncnn::VulkanDevice* gpu, const fs::path& path, int bindings, int specs, int push, int x = 32,
         int y = 8)
      : device(gpu), block_x(x), block_y(y) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size < 20 || size > 4 * 1024 * 1024 || size % 4 != 0)
      throw std::runtime_error("taille SPIR-V incorrecte : " + path.string());
    words.resize(static_cast<std::size_t>(size) / sizeof(words[0]));
    file.seekg(0);
    require(
        static_cast<bool>(file.read(reinterpret_cast<char*>(words.data()), size)) && words[0] == 0x07230203,
        "lecture SPIR-V impossible");
    ncnn::ShaderInfo info{};
    require(ncnn::resolve_shader_info(words.data(), words.size() * sizeof(words[0]), info) == 0 &&
                info.binding_count == bindings && info.specialization_count == specs &&
                info.push_constant_count == push &&
                std::all_of(info.binding_types, info.binding_types + bindings,
                            [](int binding) { return binding == 1; }),
            path.c_str());
  }

  void record(ncnn::VkCompute& cmd, const std::vector<ncnn::VkMat>& bindings, FusedDims dispatch,
              const std::vector<std::uint32_t>& specs, std::span<const std::uint32_t> push = {}) {
    auto found = std::find_if(pipelines.begin(), pipelines.end(),
                              [&](const auto& entry) { return entry.first == specs; });
    if (found == pipelines.end()) {
      auto pipeline = std::make_unique<ncnn::Pipeline>(device);
      pipeline->set_local_size_xyz(block_x, block_y, 1);
      std::vector<ncnn::vk_specialization_type> constants(specs.size());
      for (std::size_t i = 0; i < specs.size(); ++i) constants[i].u32 = specs[i];
      require(pipeline->create(words.data(), words.size() * sizeof(words[0]), constants) == 0,
              "création du pipeline Slang refusée");
      pipelines.emplace_back(specs, std::move(pipeline));
      found = std::prev(pipelines.end());
    }
    std::vector<ncnn::vk_constant_type> constants(push.size());
    for (std::size_t i = 0; i < push.size(); ++i) constants[i].u32 = push[i];
    ncnn::VkMat launch;
    launch.w = dispatch.width;
    launch.h = dispatch.height;
    launch.c = dispatch.channels;
    const auto before = cmd.pending_dispatch_total();
    cmd.record_pipeline(found->second.get(), bindings, constants, launch);
    require(cmd.pending_dispatch_total() > before, "dispatch Slang absent");
  }
};

void audit_net(const ncnn::Net& net, const ncnn::VulkanDevice* device) {
  require(net.opt.use_vulkan_compute && net.vulkan_device() == device && net.input_indexes().size() == 1 &&
              net.output_indexes().size() == 1,
          "interface réseau Vulkan incorrecte");
  for (const auto* layer : net.layers()) {
    require(layer != nullptr, "couche NCNN absente");
    if (layer->type == "Input") continue;
    if (!layer->support_vulkan || layer->vkdev != device || (layer->featmask & (1 << 4))) {
      std::cerr << layer->type << ' ' << layer->name << '\n';
      throw std::runtime_error("couche RIFE hors Vulkan");
    }
  }
}

std::unique_ptr<ncnn::Net> load_net(const ncnn::VulkanDevice* device, const fs::path& path,
                                    ncnn::VkAllocator& blob, ncnn::VkAllocator& staging) {
  auto net = std::make_unique<ncnn::Net>();
  auto& opt = net->opt;
  opt.num_threads = 1;
  opt.use_vulkan_compute = true;
  opt.use_packing_layout = false;
  opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = opt.use_fp16_uniform = false;
  opt.use_bf16_storage = opt.use_bf16_packed = false;
  opt.use_int8_inference = opt.use_int8_storage = opt.use_int8_packed = opt.use_int8_arithmetic =
      opt.use_int8_uniform = false;
  opt.blob_vkallocator = opt.workspace_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  net->set_vulkan_device(device);
  require(net->load_param((path / "model.param").c_str()) == 0, "chargement des paramètres RIFE refusé");
  audit_net(*net, device);
  require(net->load_model((path / "model.bin").c_str()) == 0, "chargement des poids RIFE refusé");
  audit_net(*net, device);
  return net;
}

ncnn::VkMat infer(const ncnn::Net& net, const ncnn::VkMat& input, FusedDims in, FusedDims out,
                  ncnn::VkCompute& command, const char* output_name = "out0") {
  require(matches(input, in, 4), "entrée NCNN RIFE incorrecte");
  auto extractor = net.create_extractor();
  require(extractor.input("in0", input) == 0, "entrée NCNN RIFE refusée");
  ncnn::VkMat result;
  require(extractor.extract(output_name, result, command) == 0 && matches(result, out, 4),
          "sortie NCNN RIFE incorrecte");
  return result;
}

enum class Encodes { Both, Second, None };
enum class ReplayMode { Motion, DiagnoseTail, Warp };

struct NativeHead {
  static constexpr FusedDims body_dims{32, height / 4, width / 4};
  ncnn::VkAllocator& blob;
  std::unique_ptr<ncnn::Net> body;
  Shader pack;
  Shader finish;
  ncnn::VkMat weights;
  ncnn::VkMat bias;

  NativeHead(const ncnn::VulkanDevice* gpu, ncnn::VkAllocator& allocator, ncnn::VkAllocator& staging,
             const fs::path& directory)
      : blob(allocator),
        body(load_net(gpu, directory, allocator, staging)),
        pack(gpu, directory / "pack_head.spv", 2, 5, 0, 256, 1),
        finish(gpu, directory / "b4-coop.spv", 6, 6, 0, 128, 1) {
    const auto load = [&](std::string_view name, int words) {
      ncnn::Mat data(words, sizeof(std::uint32_t), 1);
      std::ifstream source(directory / name, std::ios::binary);
      require(!data.empty() && static_cast<bool>(source.read(static_cast<char*>(data.data), words * 4)) &&
                  source.peek() == std::char_traits<char>::eof(),
              "table CUDA B4 invalide");
      return data;
    };
    const auto host_weights = load("cuda_weights.u32", 16384);
    const auto host_bias = load("bias.f32", 256);
    ncnn::VkCompute upload(gpu);
    upload.record_clone(host_weights, weights, body->opt);
    upload.record_clone(host_bias, bias, body->opt);
    require(!weights.empty() && !bias.empty() && upload.submit_and_wait() == 0,
            "envoi des poids de tête B4 refusé");
  }

  void record(ncnn::VkCompute& cmd, const ncnn::VkMat& x4, const ncnn::VkMat& flow, const ncnn::VkMat& mask,
              std::array<ncnn::VkMat, 3>& keep, const auto& mark) {
    constexpr std::uint32_t low_pixels = body_dims.width * body_dims.height;
    constexpr std::uint32_t full_pixels = width * height;
    const auto dims = kirari::kernels::rife_fused_x(plan, 4, height, width);
    keep[0] = infer(*body, x4, dims, body_dims, cmd, "58");
    mark("B4_body");
    keep[1] = allocate({1, 1, low_pixels * 32}, 2, blob);
    keep[2] = allocate({1, 1, full_pixels * 4}, 2, blob);
    pack.record(cmd, {keep[0], keep[1]}, {1, 1, low_pixels * 32},
                {low_pixels, stride(keep[0]), static_cast<std::uint32_t>(keep[0].elempack), 0, 32});
    pack.record(cmd, {x4, keep[2]}, {1, 1, full_pixels * 4}, {full_pixels, stride(x4), 1, 24, 4});
    mark("B4_pack");
    finish.record(cmd, {keep[1], weights, bias, keep[2], flow, mask}, {4, 34, 15 * 128},
                  {body_dims.width, body_dims.height, 32, 4, full_pixels, stride(flow)});
    mark("B4_head");
  }
};

struct PairInput {
  const ncnn::Mat* host = nullptr;
  const std::array<ncnn::VkMat, 2>* rgb = nullptr;
  VkSemaphore source_timeline = VK_NULL_HANDLE;
  std::uint64_t source_value = 0;
  std::uint16_t time = 0;
  std::int64_t pts = kirari::kNoPts;
  std::int64_t source_pts = kirari::kNoPts;
  kirari::SourceId left{1};
  kirari::SourceId right{2};
};

#if defined(KIRARI_NCNN_ASYNC_PRESENT)
struct Presentation {
  std::unique_ptr<kirari::bake::PlaceboProbe> offscreen;
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
  std::unique_ptr<kirari::bake::ProductionScreenProbe> screen;
  std::ofstream sequence_log;
  std::int64_t host_origin = 0;
  std::int64_t media_origin = 0;

  void begin_sequence(const fs::path& output) {
    sequence_log.open(output / "sequence.tsv");
    require(sequence_log.good(), "journal du rejeu séquencé inaccessible");
    sequence_log << "pts_us\tleft\tright\tt_num\tt_den\ttarget_us\tsubmit_us\tpresent_id\tfeedback_id\t"
                    "visible_us\n";
  }

  void show(const ncnn::VkMat& image, std::uint64_t value, kirari::RingFrame frame,
            const fs::path& snapshot = {}) {
    require(screen->pump_events(), "fenêtre de contrôle fermée");
    std::int64_t target = 0;
    if (sequence_log.is_open()) {
      if (host_origin == 0) {
        host_origin = kirari::host_now_us() + 50'000;
        media_origin = frame.pts_us;
      }
      target = host_origin + frame.pts_us - media_origin;
      const auto remaining = target - kirari::host_now_us();
      if (remaining > 0) std::this_thread::sleep_for(std::chrono::microseconds(remaining));
    }
    const auto receipt = screen->present(
        {reinterpret_cast<std::uintptr_t>(image.buffer()), image.buffer_offset(), image.cstep * 6,
         {screen->completion(), value}},
        frame, snapshot, target);
    screen->wait(receipt.input_done);
    const auto& timing = receipt.timing;
    require(timing.presented, "la fenêtre n'a pas soumis l'image prévue");
    if (sequence_log.is_open()) {
      sequence_log << frame.pts_us << '\t' << frame.left.value << '\t' << frame.right.value << '\t'
                   << frame.t_num << '\t' << frame.t_den << '\t' << target << '\t' << timing.present_us << '\t'
                   << timing.present_id << '\t' << timing.feedback_id << '\t' << timing.visible_us << '\n';
    }
  }
#endif

  bool snapshot_each_frame() const {
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    if (screen) return !sequence_log.is_open();
#endif
    return true;
  }

  const kirari::GpuDevice& render() const {
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    if (screen) return screen->render();
#endif
    return offscreen->engine_render();
  }

  const kirari::GpuDevice& ncnn_render() const {
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    if (screen) return screen->ncnn_render();
#endif
    return offscreen->render();
  }

  const kirari::media::HwDeviceSource& decode_device() const {
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    if (screen) return screen->decode_device();
#endif
    return offscreen->decode_device();
  }

  using ReadyPoint = kirari::bake::PlaceboProbe::ReadyPoint;
  ReadyPoint join_decoded(ReadyPoint first, ReadyPoint second) {
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    if (screen) {
      const auto ready = screen->join_decoded({first.semaphore, first.value}, {second.semaphore, second.value});
      return {ready.semaphore, ready.value};
    }
#endif
    return offscreen->join_decoded(first, second);
  }

  std::uintptr_t completion() const {
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    if (screen) return screen->completion();
#endif
    return offscreen->completion();
  }

  std::uint64_t ncnn_submissions() const {
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    if (screen) return screen->ncnn_submissions();
#endif
    return offscreen->ncnn_submissions();
  }

  void render_slot(const ncnn::VkMat& image, std::uint64_t value, const PairInput& pair,
                   const fs::path& output) {
    const auto buffer = reinterpret_cast<std::uintptr_t>(image.buffer());
    const auto offset = image.buffer_offset();
    const auto bytes = image.cstep * 6;
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    if (screen) {
      const auto numerator = static_cast<std::int64_t>(std::bit_cast<_Float16>(pair.time) * 4);
      const fs::path snapshot = snapshot_each_frame() ? fs::path(output.string() + ".pq.ppm") : fs::path{};
      show(image, value,
           {.pts_us = pair.pts, .left = pair.left, .right = pair.right, .t_num = numerator, .t_den = 4},
           snapshot);
      return;
    }
#else
    (void)pair;
#endif
    offscreen->render_slot(buffer, offset, bytes, value, output.string() + ".ring.rgba16");
  }
};
#endif

struct Replay {
  const ncnn::VulkanDevice* device;
  ncnn::VkBlobAllocator blob;
  ncnn::VkStagingAllocator staging;
  std::array<std::unique_ptr<ncnn::Net>, 6> nets;
  Shader cast;
  Shader entry;
  Shader glue;
  Shader finish;
  const ReplayMode mode;
  std::unique_ptr<Shader> warp;
  std::unique_ptr<Shader> prepare_pair;
  std::unique_ptr<Shader> update_pair_time;
  std::unique_ptr<NativeHead> native_head;
  ncnn::VkMat pair;
  std::array<ncnn::VkMat, 2> enc;
  unsigned slot_a = 0;
  bool retained = false;
#if defined(KIRARI_NCNN_ASYNC_PRESENT)
  Presentation* presentation = nullptr;
  std::unique_ptr<kirari::bake::SpanEndpoints> span;
  std::array<kirari::bake::SpanEndpoint, 2> endpoints;
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
  std::unique_ptr<kirari::bake::span_native::SharedSpan> span_slang;
  std::array<ncnn::VkMat, 2> span_slang_sources;
  std::array<std::unique_ptr<kirari::bake::span_native::SpanPass>, 2> span_slang_passes;
#endif
  std::uint64_t presented = 0;
#endif

  Replay(const ncnn::VulkanDevice* gpu, const fs::path& package, const fs::path& shaders,
         ReplayMode replay_mode)
      : device(gpu),
        blob(gpu),
        staging(gpu),
        cast(gpu, shaders / "pair_rgb_to_f32.spv", 2, 5, 0),
        entry(gpu, shaders / "rife_entry_ncnn_f32.spv", 4, 9, 0),
        glue(gpu, shaders / "glue-1-storage.spv", 8, 0, 22, 8, 8),
        finish(gpu, shaders / "finish-motion-x32-y32.spv", 4, 0, 9),
        mode(replay_mode) {
    if (mode == ReplayMode::Warp)
      warp = std::make_unique<Shader>(gpu, shaders / "final_motion_warp.spv", 5, 14, 0, 16, 16);
    for (const auto* name : {"Reshape", "Crop", "Padding"}) {
      const std::unique_ptr<ncnn::Layer> layer(ncnn::create_layer_vulkan(name));
      require(layer && layer->support_vulkan, "couverture interne du SDK NCNN incomplète");
    }
    nets[0] = load_net(gpu, package / "encode", blob, staging);
    for (int k = 0; k < plan.blocks; ++k)
      nets[k + 1] = load_net(gpu, package / ("bloc" + std::to_string(k)), blob, staging);
  }

  void record_pair(ncnn::VkCompute& cmd, const PairInput& input) {
    const FusedDims source{3, active_height, width};
    const auto& left = (*input.rgb)[0];
    const auto& right = (*input.rgb)[1];
    require(prepare_pair && matches(left, source, 2) && matches(right, source, 2) && left.elempack == 1 &&
                right.elempack == 1 && input.time > 0 && input.time < 0x3c00,
            "images RGB ou instant GPU invalides");
    if (pair.empty()) pair = allocate({11, height, width}, 2, blob);
    const std::array<std::uint32_t, 2> push{input.time, 0};
    prepare_pair->record(cmd, {left, right, pair}, {1, height, width},
                         {width, active_height, width, height, 0, active_top, stride(left), stride(right),
                          stride(pair), 11, 1, 0},
                         push);
  }

  void record_warp(ncnn::VkCompute& cmd, const ncnn::VkMat& flow, const ncnn::VkMat& mask, ncnn::VkMat& image,
                   int scale, const ncnn::VkMat& image_a, const ncnn::VkMat& image_b, std::uint32_t base_a,
                   std::uint32_t base_b, std::uint32_t repeat) {
    const FusedDims output{3, active_height * scale, width * scale};
    image = allocate(output, 2, blob);
    warp->record(cmd, {image_a, image_b, flow, mask, image}, {1, output.height, output.width},
                 {static_cast<std::uint32_t>(output.width), static_cast<std::uint32_t>(output.height), width,
                  stride(flow), 0, active_top, width, active_height, stride(image_a), stride(image_b), base_a,
                  base_b, stride(image), repeat});
  }

  void record_fixture_warp(ncnn::VkCompute& cmd, const ncnn::VkMat& flow, const ncnn::VkMat& mask,
                           ncnn::VkMat& image, int scale) {
    // Les deux vues RGB référencent la paire, chaque image commence à sa zone active.
    // Pour le diagnostic à l'échelle 2, le shader répète les pixels source.
    const std::uint32_t base_a = active_top * width;
    record_warp(cmd, flow, mask, image, scale, pair, pair, base_a, 3 * stride(pair) + base_a,
                static_cast<std::uint32_t>(scale));
  }

  void run(const ncnn::Mat& host_pair, Encodes reuse, const fs::path& output) {
    run(PairInput{.host = &host_pair}, reuse, output);
  }

  void run(const PairInput& input, Encodes reuse, const fs::path& output) {
    require(reuse == Encodes::Both || retained, "cache demandé sans paire valide");
    require((input.host == nullptr) != (input.rgb == nullptr), "entrée de paire ambiguë");
    auto opt = nets[0]->opt;
    auto flow = allocate(encoding, 2, blob);
    auto mask = allocate(mask_dims, 2, blob);
    std::array<ncnn::VkMat, 2> rgb_buffers;
    std::array<ncnn::VkMat, 5> x;
    std::array<ncnn::VkMat, 5> y;
    std::array<ncnn::VkMat, 3> native_head_views;
    std::array<ncnn::VkMat, 2> warped;
    std::array<ncnn::Mat, 2> host_warped;
    ncnn::Mat host_flow, host_mask, host_x4, host_y4, host_a, host_b;
    ncnn::VkCompute cmd(device);
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    kirari::bake::NcnnPhasePlan phases;
    const auto mark = [&](const char* name) {
      require(phases.end(name, cmd.pending_dispatch_total()), "frontière d'horodatage RIFE invalide");
    };
#else
    const auto mark = [](const char*) {};
#endif
    const auto old_buffer = pair.empty() ? VK_NULL_HANDLE : pair.buffer();
    const auto old_offset = pair.empty() ? 0 : pair.buffer_offset();
#if defined(KIRARI_NCNN_ASYNC_PRESENT)
    std::uint64_t initial_submits = 0;
    bool pair_time_only = false;
    if (presentation != nullptr) {
      if (input.rgb != nullptr) {
        require(input.source_timeline != VK_NULL_HANDLE && input.source_value > 0, "attente vidéo absente");
        pair_time_only = reuse == Encodes::None && update_pair_time != nullptr;
        if (pair_time_only) {
          require(!pair.empty() && input.time > 0 && input.time < 0x3c00, "instant GPU invalide");
          const std::array<std::uint32_t, 2> push{stride(pair), input.time};
          update_pair_time->record(cmd, {pair}, {1, 1, 1}, {}, push);
        } else {
          record_pair(cmd, input);
        }
      } else {
        ncnn::VkCompute upload(device);
        upload.record_clone(*input.host, pair, opt);
        require(upload.submit_and_wait() == 0, "envoi de la fixture refusé");
      }
      initial_submits = presentation->ncnn_submissions();
    } else
#endif
    {
      require(input.host != nullptr, "la paire GPU exige le parcours asynchrone");
      cmd.record_clone(*input.host, pair, opt);
    }
    mark("pair");
    require(matches(pair, {11, height, width}, 2) && pair.elempack == 1, "paire GPU FP16 incorrecte");
    if (reuse == Encodes::None)
      require(pair.buffer() == old_buffer && pair.buffer_offset() == old_offset,
              "la passe temporelle a changé la vue de paire");
    retained = false;
    if (reuse == Encodes::Both) slot_a = 0;
    if (reuse == Encodes::Second) slot_a ^= 1U;
    const auto encode = [&](unsigned slot, std::uint32_t first_channel) {
      rgb_buffers[slot] = allocate(rgb, 4, blob);
      auto& image = rgb_buffers[slot];
      cast.record(cmd, {pair, image}, rgb, {width, height, stride(pair), first_channel, stride(image)});
      enc[slot] = infer(*nets[0], image, rgb, encoding, cmd);
    };
    if (reuse == Encodes::Both) encode(slot_a, 0);
    if (reuse != Encodes::None) encode(slot_a ^ 1U, 3);
    mark("E");
    const auto& a = enc[slot_a];
    const auto& b = enc[slot_a ^ 1U];
    require(matches(a, encoding, 4) && matches(b, encoding, 4) && a.elempack == b.elempack,
            "encodages retenus différents du contrat");
    const auto pack_a = static_cast<std::uint32_t>(a.elempack);
    const auto pack_b = static_cast<std::uint32_t>(b.elempack);
    const auto first = kirari::kernels::rife_fused_x(plan, 0, height, width);
    x[0] = allocate(first, 4, blob);
    entry.record(cmd, {pair, a, b, x[0]}, {1, first.height, first.width},
                 {width, height, 8, stride(pair), stride(a), stride(b), stride(x[0]), pack_a, pack_b});
    mark("entry");
    constexpr std::array blocks{"B0", "B1", "B2", "B3", "B4"};
    constexpr std::array glue_stages{"glue1", "glue2", "glue3", "glue4"};
    for (int k = 0; k < plan.blocks; ++k) {
      const auto in = kirari::kernels::rife_fused_x(plan, k, height, width);
      if (k > 0) {
        x[k] = allocate(in, 4, blob);
        std::vector<ncnn::VkMat> bindings{pair, a, b};
        std::array<std::uint32_t, 22> fields{width,
                                             height,
                                             static_cast<std::uint32_t>(plan.reduce[k]),
                                             static_cast<std::uint32_t>(k),
                                             stride(pair),
                                             stride(a),
                                             stride(b),
                                             stride(x[k]),
                                             pack_a == 4 ? 4U : 0U,
                                             0};
        for (int i = 0; i < 4; ++i) {
          // Les descripteurs inactifs restent valides, le shader ne les lit pas.
          const auto& source = y[i < k ? i : 0];
          bindings.push_back(source);
          fields[10 + i] = static_cast<std::uint32_t>(plan.reduce[i]);
          fields[14 + i] = source.elempack == 4 ? 4U : 0U;
          fields[18 + i] = stride(source);
        }
        bindings.push_back(x[k]);
        glue.record(cmd, bindings, {1, in.height, in.width}, {}, fields);
        mark(glue_stages[k - 1]);
      }
      if (k == plan.blocks - 1 && native_head != nullptr) {
        native_head->record(cmd, x[k], flow, mask, native_head_views, mark);
      } else {
        y[k] = infer(*nets[k + 1], x[k], in, kirari::kernels::rife_fused_y(plan, k, height, width), cmd);
        mark(blocks[k]);
      }
    }
    if (native_head == nullptr) {
      const kirari::bake::rife::MotionParams motion{width,
                                                    height,
                                                    stride(x.back()),
                                                    stride(y.back()),
                                                    stride(flow),
                                                    0,
                                                    0,
                                                    1,
                                                    static_cast<std::uint32_t>(y.back().elempack)};
      require(kirari::bake::rife::ranges(motion).has_value(), "frontière de sortie RIFE incorrecte");
      const auto motion_fields = std::bit_cast<std::array<std::uint32_t, 9>>(motion);
      finish.record(cmd, {x.back(), y.back(), flow, mask}, {1, height, width}, {}, motion_fields);
      mark("finish");
    }
#if defined(KIRARI_NCNN_ASYNC_PRESENT)
    if (presentation != nullptr) {
      std::vector<std::unique_ptr<ncnn::VkCompute>> stages;
      const auto timeline = reinterpret_cast<VkSemaphore>(presentation->completion());
      std::uint64_t explicit_submits = 0;
      unsigned span_slang_submits = 0;
      bool has_span_slang = false;
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
      has_span_slang = span_slang != nullptr;
#endif
      const bool has_span = span != nullptr || has_span_slang;
      std::vector<std::uint64_t> dispatch_groups;
      const auto submit = [&](ncnn::VkCompute& stage) {
        const ncnn::VkComputeTimelinePoint wait =
            explicit_submits == 0 ? ncnn::VkComputeTimelinePoint{input.source_timeline, input.source_value}
                                  : ncnn::VkComputeTimelinePoint{timeline, presented};
        const ncnn::VkComputeTimelinePoint signal{timeline, presented + 1};
        dispatch_groups.push_back(stage.pending_dispatch_total());
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
        if (&stage == &cmd)
          require(phases.arm(&cmd), "plan d'horodatage RIFE refusé");
#endif
        require(stage.submit_async(wait.semaphore != VK_NULL_HANDLE ? &wait : nullptr, signal) == VK_SUCCESS,
                "soumission NCNN asynchrone refusée");
        presented = signal.value;
        ++explicit_submits;
      };
      const auto add_stage = [&]() -> ncnn::VkCompute& {
        stages.push_back(std::make_unique<ncnn::VkCompute>(device));
        return *stages.back();
      };
      auto* render_commands = &cmd;
      if (has_span) {
        // Chaque réseau conserve la limite NCNN ordinaire de groupes. La timeline
        // relie les petites soumissions sans attente CPU au milieu d'une image.
        const bool refresh_span = reuse != Encodes::None;
        if (refresh_span) submit(cmd);
        const auto upscale = [&](unsigned slot, unsigned first_channel) {
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
          if (has_span_slang) {
            require(input.rgb != nullptr, "le SPAN Slang attend les sources RVB du décodeur");
            const auto& source = (*input.rgb)[first_channel / 3];
            auto& target = endpoints[slot].output_f16;
            auto& previous_source = span_slang_sources[slot];
            auto& pass = span_slang_passes[slot];
            if (target.empty()) target = allocate({3, 2 * active_height, 2 * width}, 2, blob);
            require(source.elempack == 1 && source.cstep == width * active_height &&
                        target.elempack == 1 && target.cstep == 4 * width * active_height,
                    "vues des tenseurs FP16 du SPAN Slang incorrectes");
            if (!pass || previous_source.buffer() != source.buffer() ||
                previous_source.buffer_offset() != source.buffer_offset()) {
              const auto view = [](const ncnn::VkMat& mat) -> kirari::bake::span_native::BufferRange {
                return {reinterpret_cast<std::uintptr_t>(mat.buffer()), mat.buffer_offset(), mat.cstep * 6};
              };
              pass = span_slang->bind(view(source), view(target));
              previous_source = source;
            }
            const auto semaphore = presentation->completion();
            pass->submit({semaphore, presented}, {semaphore, presented + 1});
            ++presented;
            ++span_slang_submits;
            return;
          }
#endif
          endpoints[slot] = {};
          // Le profil RTX vérifié tient dans trois enregistrements (au plus 3 904 072 groupes
          // chacun). Les autres découpages gardent une soumission par partition.
          const std::size_t chunk = span->part_count() == 9 && device->info.rough_score() == 62 ? 3 : 1;
          for (std::size_t first = 0; first < span->part_count(); first += chunk) {
            auto& stage = add_stage();
            const auto implicit_before = presentation->ncnn_submissions();
            for (std::size_t part = first; part < std::min(first + chunk, span->part_count()); ++part)
              span->record_part(part, stage, pair, first_channel, endpoints[slot]);
            if (chunk > 1)
              require(stage.pending_dispatch_total() <= 4U * 1024 * 1024 &&
                          presentation->ncnn_submissions() == implicit_before,
                      "le regroupement SPAN dépasse la limite NCNN observée");
            submit(stage);
          }
        };
        if (reuse == Encodes::Both) upscale(slot_a, 0);
        if (reuse != Encodes::None) upscale(slot_a ^ 1U, 3);
        const auto& left = endpoints[slot_a].output_f16;
        const auto& right = endpoints[slot_a ^ 1U].output_f16;
        const FusedDims output{3, 2 * active_height, 2 * width};
        require(matches(left, output, 2) && matches(right, output, 2) && left.elempack == 1 &&
                    right.elempack == 1,
                "sorties SPAN Balanced incompatibles avec le warp");
        if (refresh_span) render_commands = &add_stage();
        record_warp(*render_commands, flow, mask, warped[1], 2, left, right, 0, 0, 1);
      } else {
        record_fixture_warp(cmd, flow, mask, warped[1], 2);
      }
      if (render_commands == &cmd) mark("warp");
      const auto& image = warped[1];
      require(stride(image) == static_cast<std::uint32_t>(4 * width * active_height),
              "les plans RGB du slot doivent être contigus");
      submit(*render_commands);
      const auto implicit_submits = presentation->ncnn_submissions() - initial_submits - explicit_submits;
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
      if (input.source_pts != kirari::kNoPts) {
        require(presentation->screen && has_span, "trame source sans SPAN ou fenêtre");
        presentation->show(endpoints[slot_a].output_f16, presented,
                           {.pts_us = input.source_pts, .left = input.left, .right = input.left});
      }
#endif
      presentation->render_slot(image, presented, input, output);
      require(cmd.wait_async(10'000'000'000ULL) == VK_SUCCESS, "soumission RIFE non retraitée");
      for (const auto& stage : stages)
        require(stage->wait_async(10'000'000'000ULL) == VK_SUCCESS, "soumission SPAN/warp non retraitée");
      for (auto& endpoint : endpoints) {
        auto output_f16 = std::move(endpoint.output_f16);
        endpoint = {};
        endpoint.output_f16 = std::move(output_f16);
      }
      retained = true;
      std::cout << output.filename().string() << " render_value=" << presented
                << " gpu_motion_readbacks=0 frame_readbacks=" << presentation->snapshot_each_frame()
                << " decoded_pair_gpu=" << (input.rgb != nullptr)
                << " span_balanced=" << has_span << " span_slang=" << has_span_slang
                << " pair_time_only=" << pair_time_only
                << " b4_cooperative=" << (native_head != nullptr)
                << " ncnn_score=" << device->info.rough_score() << " explicit_submits=" << explicit_submits
                << " implicit_submits=" << implicit_submits << " span_slang_submits=" << span_slang_submits
                << " dispatch_groups=";
      for (const auto groups : dispatch_groups) std::cout << groups << ',';
      std::cout << '\n';
      return;
    }
#endif
    if (warp != nullptr) {
      record_fixture_warp(cmd, flow, mask, warped[0], 1);
      record_fixture_warp(cmd, flow, mask, warped[1], 2);
    }
    const auto groups = cmd.pending_dispatch_total();
    if (warp != nullptr) {
      cmd.record_clone(warped[0], host_warped[0], opt);
      cmd.record_clone(warped[1], host_warped[1], opt);
    } else {
      cmd.record_clone(flow, host_flow, opt);
      cmd.record_clone(mask, host_mask, opt);
    }
    if (mode == ReplayMode::DiagnoseTail) {
      cmd.record_clone(x.back(), host_x4, opt);
      cmd.record_clone(y.back(), host_y4, opt);
      cmd.record_clone(a, host_a, opt);
      cmd.record_clone(b, host_b, opt);
    }
    require(cmd.pending_dispatch_total() == groups && cmd.submit_and_wait() == 0,
            "soumission RIFE ou lecture d'oracle refusée");
    retained = true;
    if (warp != nullptr) {
      write_half(output.string() + ".warp-x1.f16", host_warped[0], {3, active_height, width});
      write_half(output.string() + ".warp-x2.f16", host_warped[1], {3, 2 * active_height, 2 * width});
    } else {
      write_half(output.string() + ".flow.f16", host_flow, encoding);
      write_half(output.string() + ".mask.f16", host_mask, mask_dims);
    }
    if (mode == ReplayMode::DiagnoseTail) {
      write_diagnostic(output.string() + ".x4.f32", host_x4,
                       kirari::kernels::rife_fused_x(plan, 4, height, width));
      write_diagnostic(output.string() + ".y4.f32", host_y4,
                       kirari::kernels::rife_fused_y(plan, 4, height, width));
      write_diagnostic(output.string() + ".encode-a.f32", host_a, encoding);
      write_diagnostic(output.string() + ".encode-b.f32", host_b, encoding);
    }
    const int count = reuse == Encodes::Both ? 2 : reuse == Encodes::Second ? 1 : 0;
    std::cout << output.filename().string() << " encodes=" << count << " slot_a=" << slot_a
              << " computations=1 explicit_oracle_readbacks=" << (mode == ReplayMode::DiagnoseTail ? 6 : 2)
              << " direct_warps=" << (warp != nullptr ? 2 : 0) << " groups=" << groups << '\n';
  }
};

void validate_sequence(const ncnn::Mat& both, const ncnn::Mat& times, const ncnn::Mat& next) {
  const auto bytes = static_cast<std::size_t>(height) * width * 2;
  const auto* first = static_cast<const unsigned char*>(both.data);
  const auto* changed = static_cast<const unsigned char*>(times.data);
  const auto* following = static_cast<const unsigned char*>(next.data);
  const auto after_time = 6 * bytes + 2;
  require(std::memcmp(first, changed, 6 * bytes) == 0 &&
              std::memcmp(first + after_time, changed + after_time, 11 * bytes - after_time) == 0 &&
              std::memcmp(first + 6 * bytes, changed + 6 * bytes, 2) != 0,
          "la paire temporelle modifie autre chose que l'instant");
  require(std::memcmp(first + 3 * bytes, following, 3 * bytes) == 0,
          "la paire suivante ne reprend pas l'image B");
}

#if defined(KIRARI_NCNN_MEDIA_PRESENT)
void run_media(Replay& run, const fs::path& input, const fs::path& shaders, const fs::path& output,
               bool p010, bool sequence) {
  namespace ingress = kirari::bake::ingress;
  const std::size_t frames = sequence ? 9 : ingress::kFrames;
  run.prepare_pair = std::make_unique<Shader>(run.device, shaders / "prepare_pair.spv", 3, 12, 2, 16, 16);
  const auto time_shader = shaders / "update_pair_time.spv";
  if (fs::is_regular_file(time_shader)) {
    run.update_pair_time = std::make_unique<Shader>(run.device, time_shader, 1, 0, 2, 1, 1);
  }
  const FusedDims source{3, active_height, width};
  std::array views{allocate(source, 2, run.blob), allocate(source, 2, run.blob)};
  auto& pl = *run.presentation;
  ingress::Native decoded(input, pl.render(), pl.decode_device(), {width, active_height, p010}, frames);
  const auto upload = [&](int slot, std::size_t frame) {
    const auto& rgb_view = views[slot];
    require(stride(rgb_view) == static_cast<std::uint32_t>(active_height * width),
            "le décodeur attend une vue RGB dense");
    const ingress::BufferRange target{reinterpret_cast<std::uintptr_t>(rgb_view.buffer()),
                                      rgb_view.buffer_offset(), rgb_view.cstep * 6};
    return decoded.ingest_rgb(slot, frame, target);
  };
  bool show_quarter = false;
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
  show_quarter = pl.screen != nullptr;
  if (sequence) pl.begin_sequence(output);
#endif
  auto a = upload(0, 0);
  auto b = upload(1, 1);
  int left_slot = 0;
  for (std::size_t right_frame = 1; right_frame < frames; ++right_frame) {
    if (right_frame > 1) {
      decoded.recycle(left_slot);
      a = b;
      b = upload(left_slot, right_frame);
      left_slot ^= 1;
    }
    require(a.pts_us != kirari::kNoPts && a.pts_us < b.pts_us,
            "les deux images ne partagent pas une progression vidéo ordonnée");
    require(a.color.matrix == b.color.matrix && a.color.range == b.color.range &&
                a.color.primaries == b.color.primaries && a.color.transfer == b.color.transfer,
            "variation colorimétrique dans la paire de contrôle");
    const auto ready = pl.join_decoded({a.ready.semaphore, a.ready.value}, {b.ready.semaphore, b.ready.value});
    const auto timeline = reinterpret_cast<VkSemaphore>(ready.semaphore);
    std::cout << "decode=ffmpeg_vulkan pts_a=" << a.pts_us << " pts_b=" << b.pts_us
              << " format=" << (p010 ? "P010" : "NV12") << " source_wait=" << ready.value << '\n';
    const auto duration = b.pts_us - a.pts_us;
    const std::array pair_views{views[left_slot], views[left_slot ^ 1]};
    const auto present_at = [&](std::uint16_t time, int quarter, Encodes reuse, const char* name) {
      const auto label = sequence ? std::to_string(right_frame) + "-" + name : std::string(name);
      run.run(PairInput{.rgb = &pair_views,
                        .source_timeline = timeline,
                        .source_value = ready.value,
                        .time = time,
                        .pts = a.pts_us + duration * quarter / 4,
                        .source_pts = sequence && quarter == 1 ? a.pts_us : kirari::kNoPts,
                        .left = {static_cast<std::uint32_t>(right_frame)},
                        .right = {static_cast<std::uint32_t>(right_frame + 1)}},
              reuse, output / label);
    };
    const auto refresh = right_frame == 1 ? Encodes::Both : Encodes::Second;
    if (show_quarter) present_at(0x3400, 1, refresh, "quarter");
    present_at(0x3800, 2, show_quarter ? Encodes::None : refresh, "both");
    present_at(0x3a00, 3, Encodes::None, "times");
  }
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
  if (sequence) {
    const kirari::SourceId last{static_cast<std::uint32_t>(frames)};
    pl.show(run.endpoints[run.slot_a ^ 1U].output_f16, run.presented,
            {.pts_us = b.pts_us, .left = last, .right = last});
    require(pl.sequence_log.good(), "écriture du journal séquencé refusée");
  }
#endif
  require(decoded.drain(), "les enregistrements du décodeur ne sont pas retraités");
}
#endif
}  // namespace

int main(int argc, char** argv) {
  try {
    constexpr char usage[] =
        "usage: motion_replay PAQUET SHADERS ENTREES SORTIES "
        "[--diagnose-tail|--warp-direct|--present-offscreen RING_SPV [SPAN_PAQUET [B4_PAQUET]]|"
        "--{present-media,screen-media,screen-sequence}[-slang-span]-p010|"
        "--{present,screen}-media-nv12 RING_SPV SPAN_PAQUET [B4_PAQUET]]";
    require(argc >= 5 && argc <= 9, usage);
    const std::string_view flag = argc == 6 ? argv[5] : "";
    const std::string_view present_flag = argc >= 7 ? argv[5] : "";
    const bool span_slang = present_flag == "--present-media-slang-span-p010" ||
                           present_flag == "--screen-media-slang-span-p010" ||
                           present_flag == "--screen-sequence-slang-span-p010";
    const bool sequence = present_flag == "--screen-sequence-p010" ||
                          present_flag == "--screen-sequence-slang-span-p010";
    const bool screen = sequence || present_flag == "--screen-media-p010" ||
                        present_flag == "--screen-media-slang-span-p010" || present_flag == "--screen-media-nv12";
    const bool p010 = span_slang || sequence || present_flag == "--present-media-p010" ||
                      present_flag == "--screen-media-p010";
    const bool media = argc >= 8 && (screen || p010 || present_flag == "--present-media-nv12");
    const bool present = media || present_flag == "--present-offscreen";
    const bool cooperative = argc == 9;
#ifndef KIRARI_NCNN_ASYNC_PRESENT
    require(!present, "compiler la sonde libplacebo avec le SDK NCNN asynchrone");
#endif
#ifndef KIRARI_NCNN_MEDIA_PRESENT
    require(!media, "compiler la sonde avec le partage vidéo FFmpeg");
#endif
#ifndef KIRARI_NCNN_SCREEN_PRESENT
    require(!screen && !span_slang, "compiler la sonde avec l'écran de production et le SPAN Slang");
#endif
    require((argc <= 6 || present) && (flag.empty() || flag == "--diagnose-tail" || flag == "--warp-direct"),
            usage);
    const ReplayMode mode = flag == "--diagnose-tail"              ? ReplayMode::DiagnoseTail
                            : (present || flag == "--warp-direct") ? ReplayMode::Warp
                                                                   : ReplayMode::Motion;
    const fs::path input = argv[3];
    const fs::path output = argv[4];
    require(fs::is_directory(output) && fs::is_empty(output), "dossier des résultats neuf attendu");
    std::unique_ptr<kirari::ncnn_portable::KirariContextProbe> host;
    const kirari::GpuDevice* device = nullptr;
    auto queue = kirari::ncnn_portable::QueueUse::Exclusive;
#if defined(KIRARI_NCNN_ASYNC_PRESENT)
    Presentation presentation;
    if (present) {
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
      if (screen) {
        const kirari::bake::ProductionScreenProbe::Options options{
            .video_width = 2 * width,
            .video_height = 2 * active_height,
            .screen = {.title = "Kirari – SPAN/RIFE Vulkan", .screen_stamps = output / "screen.tsv"},
            .color = {.matrix = kirari::ColorMatrix::Rgb,
                      .range = kirari::ColorRange::Full,
                      .transfer = p010 ? kirari::Transfer::Pq : kirari::Transfer::Bt1886,
                      .primaries = p010 ? kirari::Primaries::Bt2020 : kirari::Primaries::Bt709},
            .grade = kirari::bake::default_anime_grade()};
        presentation.screen = std::make_unique<kirari::bake::ProductionScreenProbe>(options, argv[6]);
      } else
#endif
      {
        presentation.offscreen =
            std::make_unique<kirari::bake::PlaceboProbe>(width * 2, active_height * 2, argv[6], media, cooperative);
      }
      device = &presentation.ncnn_render();
      queue = kirari::ncnn_portable::QueueUse::Shared;
    } else
#endif
    {
      host = std::make_unique<kirari::ncnn_portable::KirariContextProbe>();
      host->prove_queue_alive();
      device = &host->render();
    }
    require(device->pci_vendor == kirari::pci::kNvidia && device->name == "NVIDIA GeForce RTX 4070 Ti",
            "GPU de qualification incorrect");
    const auto adopted = kirari::ncnn_portable::adopt_context(*device, {true, false, cooperative}, queue);
    if (!adopted) throw std::runtime_error(std::string(adopted.error()));
    {
      struct Instance {
        ~Instance() { ncnn::destroy_gpu_instance(); }
      } instance;
      Replay run(*adopted, argv[1], argv[2], mode);
#if defined(KIRARI_NCNN_ASYNC_PRESENT)
      run.presentation = present ? &presentation : nullptr;
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
      if (media && span_slang) {
        run.span_slang = std::make_unique<kirari::bake::span_native::SharedSpan>(argv[7], presentation.render());
      } else
#endif
      if (argc >= 8)
        run.span =
            std::make_unique<kirari::bake::SpanEndpoints>(*adopted, run.blob, run.staging, argv[7], argv[2]);
      if (cooperative)
        run.native_head = std::make_unique<NativeHead>(*adopted, run.blob, run.staging, argv[8]);
#endif
#if defined(KIRARI_NCNN_MEDIA_PRESENT)
      if (media) {
        run_media(run, input, argv[2], output, p010, sequence);
      } else
#endif
      {
        const auto both = read_pair(input / "both.f16");
        const auto times = read_pair(input / "times.f16");
        const auto next = read_pair(input / "next.f16");
        validate_sequence(both, times, next);
        run.run(both, Encodes::Both, output / "both");
        if (mode == ReplayMode::Motion || present) run.run(times, Encodes::None, output / "times");
        if (mode == ReplayMode::Motion) {
          run.run(next, Encodes::Second, output / "next");
          run.run(times, Encodes::Both, output / "times_cold");
          run.run(next, Encodes::Both, output / "next_cold");
        }
      }
    }
    if (host != nullptr) {
      host->prove_queue_alive();
      std::cout << "borrowed_kirari_vkdevice=1 queue_after_teardown=1\n";
    }
#if defined(KIRARI_NCNN_SCREEN_PRESENT)
    if (presentation.screen) {
      const auto cadence = presentation.screen->cadence();
      std::cout << "borrowed_kirari_vkdevice=1 screen_libplacebo=1 hdr="
                << presentation.screen->hdr_output() << " submitted=" << cadence.submitted
                << " confirmed_before_teardown=" << cadence.confirmed << '\n';
    }
#endif
    if (present && !screen) {
      std::cout << "borrowed_kirari_vkdevice=1 offscreen_libplacebo=1\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
