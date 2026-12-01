// Fenêtre réelle avec les deux Engine privés et l'ABI cache lecteur : sept RGB/traits indépendants.
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

#include "core/utf8_path.h"
#include "gpu/tfix_vulkan_trials.h"
#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/backend/stage_clock.h"
#include "gpu/vulkan/backend/tfix_fused_contract.h"
#include "gpu/vulkan/backend/tfix_fused_engine.h"
#include "gpu/vulkan/backend/vulkan_backend.h"
#include "gpu/vulkan/compute/recording.h"
#include "kirari_vk_compute_spirv.h"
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
std::unique_ptr<Engine> load_piece(VulkanBackend& b, const fs::path& manifest, std::string sha, size_t inputs,
                                   Artifact& receipt, bool tuned) {
  auto manifest_raw = take(tfix_vk_read(manifest, 16 * 1024, 0, sha));
  const std::string_view text(reinterpret_cast<const char*>(manifest_raw.data()), manifest_raw.size());
  auto m = take(prepare::parse_tfix_manifest(text));
  need(tfix_vk_stock_identity(m, core::to_utf8(manifest.stem())), "manifest hors stock");
  std::vector<std::string> identities;
  std::vector<std::string> shaders;
  for (std::size_t i = 0; i < m.pieces.size(); ++i) {
    auto path = manifest.parent_path() / core::path_from_utf8(m.pieces[i]);
    auto raw = take(tfix_vk_read(path, kTfixVkSourceCap, m.sizes[i], m.digests[i]));
    const ModelSpec spec{.id = tfix_vk_piece_id(core::to_utf8(path.stem()), tuned),
                         .onnx_path = path,
                         .sha256 = m.digests[i],
                         .precision = TensorType::F16};
    auto piece_shape = tfix_vk_piece_shape(m.role, i).in;
    const ShapeSet shape{.min = piece_shape, .opt = piece_shape, .max = piece_shape};
    auto artifact_path = b.artifact_path(spec, shape);
    auto plan = take(tfix_vk_read(artifact_path, kTfixVkArtifactCap));
    identities.push_back(core::to_utf8(artifact_path.filename()));
    identities.push_back(tfix_vk_sha(plan));
    std::cout << "LOADED_INPUT " << identities[identities.size() - 2] << " " << identities.back() << '\n';
  }
  for (const auto name : kTfixVkShaders) {
    prepare::Sha256 h;
    h.text(name);
    h.update(std::as_bytes(spirv::words(name)));
    shaders.push_back(h.hex());
  }
  const auto a =
      Artifact{.cache_key = tfix_vk_cache_key(sha, b.profile().key, identities, shaders), .path = manifest};
  auto bad = a;
  bad.cache_key.back() = bad.cache_key.back() == '0' ? '1' : '0';
  auto invalid = b.load(bad);
  need(!invalid && invalid.error().code == RefusalCode::CacheIo, "clef corrompue acceptee");
  auto e = take(b.load(a));
  need(e->input_names().size() == inputs && e->output_names().size() == 1, "ports");
  receipt = a;
  return e;
}
void refuse_call(std::expected<void, Refusal> result, RefusalCode code, const char* why) {
  need(!result && result.error().code == code, why);
}
int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << "private_window_loadonly run CACHE RGB7.f16 OUTPUT.f16 ENCODER_MANIFEST SHA WINDOW_MANIFEST "
                 "SHA fixed|tuned quality|bench\n";
    return 0;
  }
  need(argc == 11 && std::string_view(argv[1]) == "run", "arguments");
  const bool tuned = std::string_view(argv[9]) == "tuned";
  const bool benchmark = std::string_view(argv[10]) == "bench";
  need((tuned || std::string_view(argv[9]) == "fixed") &&
           (benchmark || std::string_view(argv[10]) == "quality"),
       "mode");
  const fs::path cache = argv[2], source = argv[3], out = argv[4];
  need(!fs::exists(out), "sortie neuve");
  need(fs::is_directory(cache), "cache existant obligatoire");
  BackendInit init{.cache_dir = cache,
                   .log = [](BackendLogLevel, std::string_view s) { std::cout << s << std::endl; },
                   .trials = kTrialTfixVulkanPrivate};
  auto b = take(VulkanBackend::create(init, BackendOptions{.autotune = tuned, .strict_precision = tuned}));
  constexpr std::array<std::uint8_t, 16> uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                              0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  need(b->context().uuid() == uuid && b->capabilities().device_name == "NVIDIA GeForce RTX 4070 Ti" &&
           b->supports_tfix_private(),
       "RTX exact et capacité privée requises");
  Artifact encoder_artifact, window_artifact;
  auto encoder = load_piece(*b, argv[5], argv[6], 1, encoder_artifact, tuned);
  auto window = load_piece(*b, argv[7], argv[8], 14, window_artifact, tuned);
  need(encoder->input_names()[0] == "input" && encoder->output_names()[0] == "features" &&
           window->output_names()[0] == "output",
       "ports publics historiques");
  for (std::size_t i = 0; i < 7; ++i) {
    need(window->input_names()[i] == "input_" + std::to_string(i), "ordre RGB");
    need(window->input_names()[i + 7] == "features_" + std::to_string(i), "ordre traits");
  }
  const auto im = tfix_vk_image_shape(), ps = tfix_vk_packed_shape();
  auto larger = im;
  larger.dims[3] += 1;
  std::vector<std::unique_ptr<TensorBuffer>> alloc;
  std::array<Tensor, 14> input;
  std::set<std::uintptr_t> handles;
  for (std::size_t i = 0; i < 14; ++i) {
    alloc.push_back(take(b->alloc_tensor(TensorType::F16, i == 0 ? larger : (i < 7 ? im : ps))));
    input[i] = alloc.back()->tensor();
    if (i == 0) {
      input[i].shape = im;
      input[i].offset = 256;
    }  // vraie sous-vue non nulle dans son allocation
    handles.insert(input[i].handle);
  }
  auto o = take(b->alloc_tensor(TensorType::F16, larger));
  std::array<Tensor, 1> outputs{o->tensor()};
  outputs[0].shape = im;
  outputs[0].offset = 256;
  handles.insert(outputs[0].handle);
  need(handles.size() == 15, "les sept RGB, sept packs et sortie doivent être distincts");
  {
    // Toutes ces erreurs doivent être refusées avant tout enregistrement ou soumission.
    auto wrong = input;
    wrong[1].offset = 256;
    refuse_call(b->enqueue(*window, wrong, outputs), RefusalCode::InputMismatch,
                "plage dense hors bornes acceptée");
    wrong = input;
    wrong[0].offset = 1;
    refuse_call(b->enqueue(*window, wrong, outputs), RefusalCode::InputMismatch, "offset non aligné accepté");
    wrong = input;
    wrong[1].handle = std::numeric_limits<std::uintptr_t>::max();
    refuse_call(b->enqueue(*window, wrong, outputs), RefusalCode::InputMismatch, "handle inconnu accepté");
    wrong = input;
    auto wrong_out = outputs;
    wrong_out[0] = wrong[3];
    refuse_call(b->enqueue(*window, wrong, wrong_out), RefusalCode::InputMismatch, "alias sortie accepté");
    auto f32 = take(b->alloc_tensor(TensorType::F32, im));
    wrong = input;
    wrong[1] = f32->tensor();
    wrong[1].type = TensorType::F16;
    refuse_call(b->enqueue(*window, wrong, outputs), RefusalCode::InputMismatch,
                "allocation f32 travestie acceptée");
    auto released = take(b->alloc_tensor(TensorType::F16, im));
    wrong[1] = released->tensor();
    released.reset();
    refuse_call(b->enqueue(*window, wrong, outputs), RefusalCode::InputMismatch, "handle libéré accepté");
    std::cout << "PASS refus avant GPU : range, alignement, inconnu, alias, type allocation, libéré\n";
  }
  {
    BackendInit disabled = init;
    disabled.cache_dir = cache / "disabled";
    disabled.trials = 0;
    auto off = take(VulkanBackend::create(disabled, BackendOptions{.autotune = false}));
    need(!off->supports_tfix_private(), "opt-in désactivé annoncé");
    auto no_load = off->load(encoder_artifact);
    need(!no_load && no_load.error().code == RefusalCode::FeatureUnavailable, "load off accepte");
    refuse_call(off->enqueue(*window, input, outputs), RefusalCode::FeatureUnavailable,
                "enqueue off accepté");
  }
  {
    BackendInit enabled = init;  // même cache : le verdict fixe ne doit pas devenir un artefact tuned
    auto other =
        take(VulkanBackend::create(enabled, BackendOptions{.autotune = !tuned, .strict_precision = tuned}));
    need(other->supports_tfix_private() && other->context().uuid() == uuid,
         "autre propriétaire indisponible");
    refuse_call(other->enqueue(*window, input, outputs), RefusalCode::InputMismatch,
                "moteur autre propriétaire accepté");
    auto wrong_tuning = other->load(encoder_artifact);
    need(!wrong_tuning && wrong_tuning.error().code == RefusalCode::CacheIo,
         "artefact autre namespace charge");
    std::cout << "PASS opt-in disabled load/enqueue, moteur étranger, namespace opposé\n";
  }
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
  auto mirrored = input;
  mirrored[0] = input[1];
  mirrored[7] = input[8];
  fill(*b, outputs);
  ok(b->enqueue(*window, mirrored, outputs));
  auto edge = download(*b, outputs[0]);
  finite(edge);
  fill(*b, outputs);
  ok(b->enqueue(*window, mirrored, outputs));
  auto edge_repeat = download(*b, outputs[0]);
  finite(edge_repeat);
  need(edge == edge_repeat, "rejeu bord à vues répétées non déterministe");
  if (benchmark) {
    using Clock = std::chrono::steady_clock;
    auto timer = StageClock::create(b->context(), b->memory(), b->queue());
    need(bool(timer), "horodatage GPU indisponible");
    const auto measure = [&](std::string_view name, auto&& operation) {
      auto until = Clock::now() + std::chrono::seconds(1);
      do {
        operation();
        finish(*b);
      } while (Clock::now() < until);
      for (int i = 0; i < 32; ++i) {
        const auto start = Clock::now();
        auto pair = timer->open(name);
        need(pair != StageClock::kNone, "estampille debut refusee");
        operation();
        timer->close(pair);
        finish(*b);
        std::cout << "SERVICE " << name << ' ' << i << ' '
                  << std::chrono::duration<double, std::milli>(Clock::now() - start).count() << '\n';
      }
    };
    const auto encode_one = [&] {
      std::array in{input[0]}, dst{input[7]};
      ok(b->enqueue(*encoder, in, dst));
    };
    const auto window_reuse = [&] { ok(b->enqueue(*window, input, outputs)); };
    measure("encode", encode_one);
    measure("window_reuse", window_reuse);
    for (const auto& entry : timer->profile()) {
      need(entry.count == 32 && entry.median_ms > 0.0 && entry.p95_ms > 0.0, "32 timestamps GPU attendus");
      std::cout << "GPU_TIME " << entry.name << ' ' << entry.count << ' ' << entry.median_ms << ' '
                << entry.p95_ms << ' ' << entry.total_ms << '\n';
    }
    auto last = download(*b, outputs[0]);
    finite(last);
    need(last == first, "chrono sortie differente");
  }
  std::cout << "PASS 7 encodes, 2 fenetres, 15 vues distinctes, offsets 256 valides, cache repeat exact, "
               "bord répété exact\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
