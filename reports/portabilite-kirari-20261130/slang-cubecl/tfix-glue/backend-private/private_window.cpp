// Fenêtre réelle avec les deux Engine privés et l'ABI cache lecteur : sept RGB/traits indépendants.
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

#include "core/utf8_path.h"
#include "gpu/tfix_vulkan_trials.h"
#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/backend/tfix_fused_contract.h"
#include "gpu/vulkan/backend/vulkan_backend.h"
#include "gpu/vulkan/compute/recording.h"
#include "prepare/sha256.h"

namespace fs = std::filesystem;
using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using Bytes = std::vector<std::byte>;

void need(bool v, std::string_view why) {
  if (!v) throw std::runtime_error(std::string(why));
}
template <class T>
T take(std::expected<T, Refusal> v) {
  if (!v) throw std::runtime_error(v.error().detail);
  return std::move(*v);
}
void ok(std::expected<void, Refusal> v) {
  if (!v) throw std::runtime_error(v.error().detail);
}
void finish(VulkanBackend& b) {
  ok(b.queue().flush());
  ok(b.context().wait_on_host(b.queue().last()));
}
std::size_t bytes(const Tensor& t) {
  return static_cast<std::size_t>(dense_tensor_bytes(t.type, t.shape));
}
BufferView view(const Tensor& t) {
  return {detail::to_buffer(t.handle), t.offset, bytes(t)};
}
void upload(VulkanBackend& b, const Tensor& t, std::span<const std::byte> raw) {
  auto stage = take(Buffer::create(b.context(), b.memory(), raw.size(), MemoryUse::Upload));
  need(raw.size() == bytes(t), "taille upload");
  std::memcpy(stage.mapped(), raw.data(), raw.size());
  ok(b.context().run_once([&](VkCommandBuffer cb) {
    const VkBufferCopy copy{.srcOffset = 0, .dstOffset = t.offset, .size = raw.size()};
    b.context().fn().vkCmdCopyBuffer(cb, stage.handle(), detail::to_buffer(t.handle), 1, &copy);
  }));
}
Bytes download(VulkanBackend& b, const Tensor& t) {
  finish(b);
  auto stage = take(Buffer::create(b.context(), b.memory(), bytes(t), MemoryUse::Readback));
  ok(b.context().run_once([&](VkCommandBuffer cb) {
    const VkBufferCopy copy{.srcOffset = t.offset, .dstOffset = 0, .size = bytes(t)};
    b.context().fn().vkCmdCopyBuffer(cb, detail::to_buffer(t.handle), stage.handle(), 1, &copy);
  }));
  Bytes raw(bytes(t));
  std::memcpy(raw.data(), stage.mapped(), raw.size());
  return raw;
}
void finite(std::span<const std::byte> raw) {
  for (std::size_t i = 0; i < raw.size(); i += 2) {
    std::uint16_t x{};
    std::memcpy(&x, raw.data() + i, 2);
    need((x & 0x7c00u) != 0x7c00u, "NaN/Inf/poison");
  }
}
void fill(VulkanBackend& b, std::span<const Tensor> tensors) {
  auto rec = take(Recorder::begin(b.context(), b.memory()));
  for (auto& t : tensors) ok(rec.fill(view(t), 0x7e007e00u));
  auto r = take(rec.finish());
  ok(b.queue().submit(*r));
  finish(b);
}
std::unique_ptr<Engine> load_piece(VulkanBackend& b, const fs::path& manifest, std::string sha,
                                   size_t inputs) {
  need(take(prepare::sha256_file(manifest)) == sha, "manifest modifié");
  ModelSpec spec{.id = core::to_utf8(manifest.stem()),
                 .onnx_path = manifest,
                 .sha256 = std::move(sha),
                 .precision = TensorType::F16};
  const auto s = tfix_vk_image_shape();
  const ShapeSet shape{.min = s, .opt = s, .max = s};
  Progress p;
  // Refus de forme et de clé vérifiés par les vraies entrées du backend, sans reroll de pièce.
  auto wrong = shape;
  wrong.opt.dims[3] -= 2;
  auto refused = b.build(spec, wrong, p);
  need(!refused && refused.error().code == RefusalCode::ShapeInvalid, "forme invalide acceptée");
  auto a = take(b.build(spec, shape, p));
  need(a.cache_key.starts_with(kTfixVkKeyPrefix) && a.path == manifest, "artifact composite invalide");
  auto bad = a;
  bad.cache_key.back() = bad.cache_key.back() == '0' ? '1' : '0';
  auto invalid = b.load(bad);
  need(!invalid && invalid.error().code == RefusalCode::CacheIo, "clé composite corrompue acceptée");
  auto e = take(b.load(a));
  need(e->input_names().size() == inputs && e->output_names().size() == 1, "ports Engine privés");
  std::cout << "artifact " << manifest << ' ' << a.cache_key << " bad_shape/refused bad_key/refused\n";
  return e;
}
int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << "private_window run CACHE RGB7.f16 OUTPUT.f16 ENCODER_MANIFEST SHA WINDOW_MANIFEST SHA\n";
    return 0;
  }
  need(argc == 9 && std::string_view(argv[1]) == "run", "arguments");
  const fs::path cache = argv[2], source = argv[3], out = argv[4];
  need(!fs::exists(out), "sortie neuve");
  fs::create_directories(cache);
  BackendInit init{.cache_dir = cache,
                   .log = [](BackendLogLevel, std::string_view s) { std::cout << s << std::endl; },
                   .trials = kTrialTfixVulkanPrivate};
  auto b = take(VulkanBackend::create(init, BackendOptions{.autotune = false}));
  constexpr std::array<std::uint8_t, 16> uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                              0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  need(b->context().uuid() == uuid && b->capabilities().device_name == "NVIDIA GeForce RTX 4070 Ti" &&
           b->supports_tfix_private(),
       "RTX exact et capacité privée requises");
  auto encoder = load_piece(*b, argv[5], argv[6], 1);
  auto window = load_piece(*b, argv[7], argv[8], 14);
  need(encoder->input_names()[0] == "input" && encoder->output_names()[0] == "features" &&
           window->output_names()[0] == "output",
       "ports publics historiques");
  for (std::size_t i = 0; i < 7; ++i) {
    need(window->input_names()[i] == "input_" + std::to_string(i), "ordre RGB");
    need(window->input_names()[i + 7] == "features_" + std::to_string(i), "ordre traits");
  }
  const auto im = tfix_vk_image_shape(), ps = tfix_vk_packed_shape();
  std::vector<std::unique_ptr<TensorBuffer>> alloc;
  std::array<Tensor, 14> input;
  std::set<std::uintptr_t> handles;
  for (std::size_t i = 0; i < 14; ++i) {
    alloc.push_back(take(b->alloc_tensor(TensorType::F16, i < 7 ? im : ps)));
    input[i] = alloc.back()->tensor();
    handles.insert(input[i].handle);
  }
  auto o = take(b->alloc_tensor(TensorType::F16, im));
  std::array<Tensor, 1> outputs{o->tensor()};
  handles.insert(outputs[0].handle);
  need(handles.size() == 15, "les sept RGB, sept packs et sortie doivent être distincts");
  std::ifstream f(source, std::ios::binary);
  const auto n = bytes(input[0]);
  need(fs::file_size(source) == 7 * n, "RGB7 complet");
  {
    Bytes frame(n);
    for (std::size_t i = 0; i < 7; ++i) {
      need(bool(f.read(reinterpret_cast<char*>(frame.data()), static_cast<std::streamsize>(n))),
           "RGB tronqué");
      finite(frame);
      upload(*b, input[i], frame);
    }
  }
  std::array<Tensor, 8> poison;
  for (std::size_t i = 0; i < 7; ++i) poison[i] = input[i + 7];
  poison[7] = outputs[0];
  fill(*b, poison);
  b->use_lane(Lane::Upscale);
  for (std::size_t i = 0; i < 7; ++i) {
    std::array in{input[i]}, dest{input[i + 7]};
    ok(b->enqueue(*encoder, in, dest));
  }
  ok(b->enqueue(*window, input, outputs));
  auto first = download(*b, outputs[0]);
  finite(first);
  const auto save = [](const fs::path& path, const Bytes& v) {
    std::ofstream result(path, std::ios::binary);
    need(bool(result.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()))),
         "sortie incomplète");
    result.close();
    need(result.good(), "sortie incomplète");
  };
  save(out, first);
  // Rejeu cache : pas de réencodage des 7 images, la sortie seule est empoisonnée de nouveau.
  fill(*b, outputs);
  ok(b->enqueue(*window, input, outputs));
  auto repeat = download(*b, outputs[0]);
  finite(repeat);
  if (first != repeat) save(out.string() + ".repeat.f16", repeat);
  need(first == repeat, "rejeu avec traits gardés non déterministe");
  std::cout << "PASS 7 encodes, 2 fenetres, 15 vues distinctes, cache repeat exact, aucune mesure\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
