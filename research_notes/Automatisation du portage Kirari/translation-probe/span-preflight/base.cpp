// Témoin des sous-graphes portables par le moteur Vulkan réel de Kirari, pas une réécriture de kernels.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_lower.h"
#include "gpu/vulkan/backend/vulkan_backend.h"
#include "gpu/vulkan/compute/buffer.h"

namespace fs = std::filesystem;
using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
struct Spec {
  std::string_view id;
  Shape in, out;
};
constexpr std::array<Spec, 4> specs{Spec{"temporalfix-b2", {{1, 26, 270, 480}}, {{1, 11, 68, 120}}},
                                    Spec{"span-c64-b4", {{1, 64, 540, 960}}, {{1, 64, 540, 960}}},
                                    Spec{"rife425-b4", {{1, 28, 384, 640}}, {{1, 52, 192, 320}}},
                                    Spec{"span-full-balanced-1080p", {{1, 3, 1080, 1920}}, {{1, 3, 2160, 3840}}}};

void need(bool valid, std::string_view why) {
  if (!valid) throw std::runtime_error(std::string(why));
}
template <class T>
T take(std::expected<T, Refusal> v) {
  if (!v) throw std::runtime_error(v.error().detail);
  return std::move(*v);
}
void ok(std::expected<void, Refusal> v) {
  if (!v) throw std::runtime_error(v.error().detail);
}
Spec find(std::string_view id) {
  for (auto s : specs)
    if (s.id == id) return s;
  throw std::runtime_error("fixture inconnue");
}
std::size_t bytes(const Shape& s) {
  return static_cast<std::size_t>(dense_tensor_bytes(TensorType::F16, s));
}
using Payload = std::vector<std::byte>;
Payload read(const fs::path& p, std::size_t n) {
  need(fs::file_size(p) == n, "longueur fixture");
  Payload v(n);
  std::ifstream f(p, std::ios::binary);
  need(bool(f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n))), "lecture fixture");
  return v;
}
void write(const fs::path& p, const Payload& v) {
  need(!fs::exists(p), "ne pas écraser une sortie");
  std::ofstream f(p, std::ios::binary);
  need(bool(f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()))),
       "écriture sortie");
}
void finish(VulkanBackend& b) {
  ok(b.queue().flush());
  ok(b.context().wait_on_host(b.queue().last()));
}
void copy(VulkanBackend& b, VkBuffer src, VkDeviceSize so, VkBuffer dst, VkDeviceSize d, VkDeviceSize n) {
  finish(b);
  auto& c = b.context();
  ok(c.run_once([&](VkCommandBuffer cb) {
    const VkMemoryBarrier before{.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
       .srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
       .dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    c.fn().vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
       VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&before,0,nullptr,0,nullptr);
    const VkBufferCopy region{.srcOffset = so, .dstOffset = d, .size = n};
    c.fn().vkCmdCopyBuffer(cb, src, dst, 1, &region);
    const VkMemoryBarrier after{.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,
       .srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT,
       .dstAccessMask=VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT};
    c.fn().vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_TRANSFER_BIT,
       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,0,1,&after,0,nullptr,0,nullptr);
  }));
}
void upload(VulkanBackend& b, const Tensor& t, const Payload& v) {
  auto stage = take(Buffer::create(b.context(), b.memory(), v.size(), MemoryUse::Upload));
  std::memcpy(stage.mapped(), v.data(), v.size());
  copy(b, stage.handle(), 0, detail::to_buffer(t.handle), t.offset, v.size());
}
Payload download(VulkanBackend& b, const Tensor& t, std::size_t n) {
  // Readback memory requires HOST_VISIBLE|HOST_COHERENT (exact memory.cpp).
  auto stage = take(Buffer::create(b.context(), b.memory(), n, MemoryUse::Readback));
  auto second = take(Buffer::create(b.context(), b.memory(), n, MemoryUse::Readback));
  need(stage.handle() != second.handle(), "readback distinct");
  std::memset(stage.mapped(), 0xa5, n);
  std::memset(second.mapped(), 0x5a, n);
  copy(b, detail::to_buffer(t.handle), t.offset, stage.handle(), 0, n);
  copy(b, detail::to_buffer(t.handle), t.offset, second.handle(), 0, n);
  need(std::memcmp(stage.mapped(), second.mapped(), n) == 0, "double readback différent");
  Payload v(n);
  std::memcpy(v.data(), stage.mapped(), n);
  return v;
}
void finite(const Payload& v) {
  for (std::size_t i = 0; i < v.size(); i += 2) {
    uint16_t h{};
    std::memcpy(&h, v.data() + i, 2);
    need((h & 0x7c00) != 0x7c00, "NaN/Inf ou poison non écrit");
  }
}
void graph_contract(const ir::Graph& g, Spec s) {
  need(g.inputs.size() == 1 && g.outputs.size() == 1, "interface mono I/O attendue");
  for (auto [id, shape] :
       std::array<std::pair<ir::TensorId, Shape>, 2>{{{g.inputs[0], s.in}, {g.outputs[0], s.out}}}) {
    const auto& t = g.tensors[id];
    need(t.type == ir::DataType::F16 && t.layout == ir::Layout::Nchw && std::ranges::equal(t.dims, shape.dims), "FP16 NCHW et forme exactes");
  }
}
void program(const net::Program& p) {
  std::cout << "dispatches=" << p.dispatches.size() << " scratch_bytes=" << p.scratch_bytes << "\n";
  const auto hashes = net::shader_hashes(p.dispatches);
  for (const auto& h : hashes) std::cout << "shader " << h.shader << ' ' << h.hash << '\n';
  for (const auto& d : p.dispatches)
    std::cout << "dispatch " << d.node << ' ' << d.shader << ' ' << d.groups[0] << 'x' << d.groups[1] << 'x'
              << d.groups[2] << " subgroup=" << d.subgroup << '\n';
}
int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << "vkgraph plan CASE ONNX SHA | run CASE ONNX SHA CACHE IN OUT fixed|autotune REPS [EXPECT]"
              << '\n';
    return 0;
  }
  need(argc >= 5, "arguments");
  const auto s = find(argv[2]);
  std::string_view mode = argv[1];
  const fs::path model = argv[3];
  std::string hash = argv[4];
  need(hash.size() == 64, "SHA attendu");
  if (mode == "plan") {
    need(argc == 5,
         "plan CPU");  // cible synthétique Ada, pas d'appel Vulkan et pas de qualification physique
    net::Target t{};
    t.f16_storage = true;
    t.f16_math = true;
    t.matrix_units = true;
    t.matrix_first = true;
    t.matrix_f16_acc = true;
    t.subgroup_size = 32;
    t.subgroup_min = 32;
    t.subgroup_max = 32;
    t.max_shared_memory = 49152;
    t.max_workgroup_invocations = 1024;
    net::BuildRequest rq{.onnx = model,
                         .model_id = std::string(s.id),
                         .model_sha256 = hash,
                         .input_shape = ir::Dims(s.in.dims.begin(), s.in.dims.end()),
                         .fp16 = true};
    auto g = take(net::prepare_graph(rq, t));
    graph_contract(g, s);
    auto choices = take(net::default_choices(g, t));
    auto p = take(net::lower(g, choices, t));
    std::cout << "CPU synthetic Ada default choices, nodes=" << g.nodes.size() << '\n';
    program(p);
    return 0;
  }
  need(mode == "run" && (argc == 10 || argc == 11),
       "run CASE ONNX SHA CACHE IN OUT fixed|autotune REPS [EXPECT]");
  const fs::path cache = argv[5], input = argv[6], output = argv[7];
  const std::string_view tuning = argv[8];
  need(tuning == "fixed" || tuning == "autotune", "mode construction");
  const int reps = std::stoi(argv[9]);
  need(reps >= 0 && reps <= 10 && (reps == 0 ? argc == 10 : argc == 11), "limite séries/garde précédente");
  need(!fs::exists(output), "sortie neuve");
  fs::create_directories(cache);
  BackendInit init{.cache_dir = cache, .log = [](BackendLogLevel, std::string_view msg) {
                     std::cout << "backend " << msg << std::endl;
                   }};
  auto backend = take(VulkanBackend::create(init, BackendOptions{.autotune = tuning == "autotune"}));
  constexpr std::array<uint8_t, 16> expected_uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                                  0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  auto caps = backend->capabilities();
  need(caps.device_name == "NVIDIA GeForce RTX 4070 Ti" && backend->context().uuid() == expected_uuid &&
           caps.fp16,
       "RTX/UUID/FP16 attendu");
  const auto& p = backend->profile();
  std::cout << "device=" << caps.device_name << " driver=" << caps.driver_version
            << " matrix=" << p.target.matrix_units << " acc16=" << p.target.matrix_f16_acc
            << " profile=" << p.key << '\n';
  Progress progress;
  auto artifact = take(backend->build(
      ModelSpec{.id = std::string(s.id), .onnx_path = model, .sha256 = hash, .precision = TensorType::F16},
      ShapeSet{.min = s.in, .opt = s.in, .max = s.in}, progress));
  auto engine = take(backend->load(artifact));
  auto* real = dynamic_cast<VulkanEngine*>(engine.get());
  need(real != nullptr, "pas de runtime externe");
  graph_contract(real->net().graph(), s);
  program(real->net().program());
  std::cout << "arena_bytes=" << real->net().arena_bytes() << '\n';
  auto in = take(backend->alloc_tensor(TensorType::F16, s.in)),
       out = take(backend->alloc_tensor(TensorType::F16, s.out));
  std::array<Tensor, 1> inputs{in->tensor()}, outputs{out->tensor()};
  const auto src = read(input, bytes(s.in));
  upload(*backend, inputs[0], src);
  Payload poison(bytes(s.out), std::byte{0xff});
  const auto dispatch = [&] {
    ok(backend->enqueue(*engine, inputs, outputs));
    finish(*backend);
  };
  upload(*backend, outputs[0], poison);
  dispatch();
  auto first = download(*backend, outputs[0], bytes(s.out));
  finite(first);
  upload(*backend, outputs[0], poison);
  dispatch();
  auto repeat = download(*backend, outputs[0], bytes(s.out));
  finite(repeat);
  need(first == repeat, "sortie différentielle direct/rejeu");
  if (reps) {
    need(first == read(argv[10], bytes(s.out)), "sortie différente de la qualité précédente ; aucune mesure");
    for (int k = 0; k < 3; ++k) dispatch();
    const fs::path timings = output.string() + ".times.csv";
    need(!fs::exists(timings), "temps existants");
    std::ofstream f(timings);
    f << "sample,service_ms\n";
    for (int k = 0; k < reps; ++k) {
      const auto before = std::chrono::steady_clock::now();
      dispatch();
      f << k << ','
        << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count()
        << '\n';
    }
    need(bool(f), "csv temps");
    repeat = download(*backend, outputs[0], bytes(s.out));
    finite(repeat);
    need(first == repeat, "sortie différente après série");
  }
  need(download(*backend, inputs[0], bytes(s.in)) == src, "entrée modifiée");
  need(real->net().recordings() == 1, "enregistrement pas réutilisé");
  write(output, first);
  finish(*backend);
  std::cout << "PASS finite exact replay; resident shader program, 1 recording, reps=" << reps << std::endl;
  return 0;
} catch (const std::exception& e) {
  std::cerr << "FAIL " << e.what() << '\n';
  return 1;
}
