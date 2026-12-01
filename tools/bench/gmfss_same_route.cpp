// Banc de qualification du réemploi FeatureNet sur le même moteur GMFSS natif chargé une seule fois.
// Linux, sous verrou GPU uniquement. Aucun constructeur ni changement de route/poids/noyau.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/backend.h"
#include "gpu/cuda_trials.h"
#include "gpu/kernel_ops.h"

namespace {
namespace fs = std::filesystem;
using namespace kirari;
using namespace kirari::gpu;

constexpr int kSourceH = 1080, kSourceW = 1920, kFusionH = 576, kFusionW = 960;
constexpr std::size_t kOutputs = 14, kFirstFeature = 2, kSecondFeature = 5, kFirstMotion = 8;
constexpr std::array<std::string_view, kOutputs> kNames{
    "half0",     "half1",     "feature0_1", "source0_2", "source0_3", "feature1_1", "source1_2",
    "source1_3", "motion0_1", "motion0_2",  "motion0_3", "motion1_1", "motion1_2",  "motion1_3"};
constexpr std::array<std::int64_t, 3> kChannels{64, 128, 192};
using Buffers = std::array<std::unique_ptr<TensorBuffer>, kOutputs>;
using Views = std::array<Tensor, kOutputs>;
using Host = std::array<std::vector<std::uint16_t>, kOutputs>;

void need(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void cuda_ok(cudaError_t status, std::string_view where) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::format("{} : {}", where, cudaGetErrorString(status)));
}

template <class T>
T take(std::expected<T, Refusal> result, std::string_view where) {
  if (!result) throw std::runtime_error(std::format("{} : {}", where, result.error().detail));
  return std::move(*result);
}

void ok(std::expected<void, Refusal> result, std::string_view where) {
  if (!result) throw std::runtime_error(std::format("{} : {}", where, result.error().detail));
}

class Library {
 public:
  explicit Library(const fs::path& path) : handle_(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
    if (handle_ == nullptr) throw std::runtime_error(dlerror());
  }
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  ~Library() { dlclose(handle_); }
  template <class Fn>
  Fn symbol(const char* name) const {
    void* found = dlsym(handle_, name);
    if (found == nullptr) throw std::runtime_error(std::string("symbole absent : ") + name);
    return reinterpret_cast<Fn>(found);
  }

 private:
  void* handle_;
};

struct Receipt {
  std::mutex mutex;
  bool cache_only = false;
  bool builder = false;
  bool native_pair = false;
  bool flow_trt = false;
  std::atomic<bool> bad = false;
  void line(std::string_view message) noexcept {
    try {
      std::scoped_lock lock(mutex);
      std::cout << "backend : " << message << '\n';
      cache_only = cache_only || message.contains("constructeur désactivé");
      builder = builder || message.contains("construction de aji-v3-");
      native_pair = native_pair || message.contains("GMFSS natif retenu pour la paire");
      flow_trt = flow_trt || (message.contains("GMFlow natif") && message.contains("flot TensorRT"));
    } catch (...) {
      // Le rappel de BackendInit ne lève jamais ; l'appelant vérifiera le reçu.
      bad = true;
    }
  }
};

std::size_t elements(const Tensor& tensor) {
  std::size_t count = 1;
  for (const auto d : tensor.shape.dims) count *= static_cast<std::size_t>(d);
  return count;
}

void* address(const Tensor& tensor) {
  return reinterpret_cast<void*>(tensor.handle + tensor.offset);
}

bool finite(std::span<const std::uint16_t> bits) {
  return std::ranges::none_of(bits, [](std::uint16_t h) { return (h & 0x7c00U) == 0x7c00U; });
}

std::vector<std::uint16_t> read_frame(const fs::path& path) {
  std::vector<std::uint16_t> data(static_cast<std::size_t>(3) * kSourceH * kSourceW);
  need(fs::is_regular_file(path) && fs::file_size(path) == data.size() * sizeof(data[0]),
       "entrée RGB FP16 de forme différente");
  std::ifstream in(path, std::ios::binary);
  in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(data[0])));
  need(static_cast<bool>(in) && finite(data), "entrée RGB FP16 non finie ou incomplète");
  return data;
}

std::vector<std::uint16_t> download(const Tensor& tensor) {
  std::vector<std::uint16_t> data(elements(tensor));
  cuda_ok(cudaMemcpy(data.data(), address(tensor), data.size() * sizeof(data[0]), cudaMemcpyDeviceToHost),
          "relecture sortie GMFSS");
  need(finite(data), "sortie GMFSS non finie ou non écrite");
  return data;
}

Shape output_shape(std::size_t semantic) {
  if (semantic < kFirstFeature) return {.dims = {1, 3, kFusionH, kFusionW}};
  const bool features = semantic < kFirstMotion;
  const auto level = (semantic - (features ? kFirstFeature : kFirstMotion)) % 3;
  return {.dims = {1, features ? kChannels[level] : 3, kFusionH >> level, kFusionW >> level}};
}

std::array<std::size_t, kOutputs> name_order(const Engine& engine) {
  need(engine.input_names().size() == 1 && engine.output_names().size() == kOutputs,
       "contrat GMFSS différent");
  std::array<std::size_t, kOutputs> result{};
  const auto names = engine.output_names();
  for (std::size_t i = 0; i < kNames.size(); ++i) {
    const auto match = std::ranges::find(names, kNames[i]);
    need(match != names.end(), std::format("sortie manquante {}", kNames[i]));
    result[i] = static_cast<std::size_t>(match - names.begin());
  }
  return result;
}

Buffers allocate_outputs(Backend& backend, const std::array<std::size_t, kOutputs>& order) {
  Buffers out;
  for (std::size_t i = 0; i < kOutputs; ++i)
    out[order[i]] = take(backend.alloc_tensor(TensorType::F16, output_shape(i)), "allocation sortie GMFSS");
  return out;
}

Views views(const Buffers& buffers) {
  Views out;
  for (std::size_t i = 0; i < kOutputs; ++i) out[i] = buffers[i]->tensor();
  return out;
}

void poison(const Views& out) {
  // Aucun NaN d'une ancienne passe ne doit disparaître de la lecture par une sortie omise.
  for (const Tensor& tensor : out)
    cuda_ok(cudaMemset(address(tensor), 0xff, elements(tensor) * sizeof(std::uint16_t)), "sentinelle sortie");
  cuda_ok(cudaDeviceSynchronize(), "sentinelle avant flux backend");
}

enum class Mode { Fresh, Alias, Copy };

std::string_view mode_text(Mode mode) {
  switch (mode) {
    case Mode::Fresh:
      return "fresh";
    case Mode::Alias:
      return "alias";
    case Mode::Copy:
      return "copy";
  }
  return "?";
}

void submit(Backend& backend, KernelOps& ops, Engine& engine, const Tensor& a, const Tensor& b,
            const Tensor& frames, Views& outputs, bool follows) {
  need(engine.next_gmfss_pair(follows) == follows, "réemploi demandé non accordé ou annonce inattendue");
  ok(ops.gmfss_frames(a, b, frames), "entrée GMFSS rembourrée");
  ok(backend.enqueue(engine, std::span(&frames, 1), outputs), "paire GMFSS");
  // Banc de parité, pas un chrono de recouvrement des voies.
  backend.drain();
  cuda_ok(cudaDeviceSynchronize(), "paire GMFSS terminée");
}

bool run_pair(Backend& backend, KernelOps& ops, Engine& engine, const std::array<Tensor, 3>& images,
              const Tensor& frames, const Buffers& ab_buffers, const Buffers& bc_buffers,
              const std::array<std::size_t, kOutputs>& order, Mode mode, Host& witness, bool initial) {
  Views ab = views(ab_buffers), bc = views(bc_buffers);
  poison(ab);
  submit(backend, ops, engine, images[0], images[1], frames, ab, false);
  poison(bc);
  // Chemin du lecteur : la B précédente reste en lecture et devient la A courante sans copie.
  if (mode == Mode::Alias)
    for (std::size_t level = 0; level < 3; ++level)
      bc[order[kFirstFeature + level]] = ab[order[kSecondFeature + level]];
  submit(backend, ops, engine, images[1], images[2], frames, bc, mode != Mode::Fresh);
  bool exact = true;
  for (std::size_t i = 0; i < kOutputs; ++i) {
    auto result = download(bc[order[i]]);
    std::size_t differences = 0;
    if (initial) {
      witness[i] = result;
    } else {
      need(result.size() == witness[i].size(), "forme de sortie changée");
      for (std::size_t at = 0; at < result.size(); ++at)
        if (result[at] != witness[i][at]) ++differences;
      exact = exact && differences == 0;
    }
    std::cout << std::format("{} {} valeurs {} différences_vs_fresh {}\n", mode_text(mode), kNames[i],
                             result.size(), differences);
    // Même source B calculée en côté droit de AB et gauche de BC : preuve indépendante de l'alias.
    if (mode == Mode::Fresh && i >= kFirstFeature && i < kSecondFeature) {
      const auto prior = download(ab[order[i + 3]]);
      need(prior.size() == result.size(), "forme de caractéristique B différente");
      const bool same = prior == result;
      std::cout << std::format("B droite AB vs gauche BC {} bit-identique {}\n", kNames[i], same);
      exact = exact && same;
    }
  }
  return exact;
}

int main_inner(int argc, char** argv) {
  if (argc != 8)
    throw std::runtime_error("usage : gmfss_same_route MODULE CACHE MANIFEST SHA256 A.f16 B.f16 C.f16");
  const fs::path module = fs::absolute(argv[1]), cache = fs::absolute(argv[2]),
                 manifest = fs::absolute(argv[3]);
  need(fs::is_regular_file(module) && fs::is_directory(cache) && fs::is_regular_file(manifest),
       "module/cache/manifeste manquant");
  const std::string model_sha = argv[4];
  need(model_sha.size() == 64 &&
           std::ranges::all_of(model_sha,
                               [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }),
       "empreinte manifeste attendue");
  Library library(module);
  const auto abi = library.symbol<BackendAbiFn>("kirari_backend_abi");
  const auto layout = library.symbol<BackendLayoutFn>("kirari_backend_layout");
  ok(check_backend_abi(abi(), layout()), "frontière du module");
  constexpr std::uint32_t trials =
      kTrialGmfssNative | kTrialGmfssFeatureReuse | kTrialTrtCacheOnly | kCudaNativeInference;
  const auto capability = library.symbol<std::uint32_t (*)() noexcept>("kirari_backend_cuda_modes");
  need(cuda_backend_supports_trials(trials, capability()), "module sans capacité cache-only/mode demandés");
  Receipt receipt;
  Refusal refusal{};
  const BackendInit init{.cache_dir = cache,
                         .log = [&](BackendLogLevel, std::string_view message) { receipt.line(message); },
                         .trials = trials,
                         .refusal = &refusal};
  const auto create = library.symbol<BackendCreateFn>("kirari_backend_create");
  const auto destroy = library.symbol<BackendDestroyFn>("kirari_backend_destroy");
  std::unique_ptr<Backend, BackendDestroyFn> backend(create(kBackendAbi, &init), destroy);
  need(backend != nullptr, std::format("création backend : {}", refusal.detail));
  need(backend->capabilities().gmfss && backend->kernels() != nullptr, "GMFSS non annoncé");
  backend->use_lane(Lane::Pair);
  const Shape frame_shape{.dims = {1, 6, 2 * kFusionH, 2 * kFusionW}};
  Progress progress;
  const auto artifact = take(
      backend->build(ModelSpec{.id = manifest.stem().string(), .onnx_path = manifest, .sha256 = model_sha},
                     ShapeSet{.min = frame_shape, .opt = frame_shape, .max = frame_shape}, progress),
      "résolution cache seul");
  // La sélection du FeatureNet/MetricNet/GMFlow a lieu UNE SEULE FOIS ici, jamais entre variantes.
  auto engine = take(backend->load(artifact), "chargement paire unique");
  {
    std::scoped_lock lock(receipt.mutex);
    need(!receipt.bad.load() && receipt.cache_only && !receipt.builder && receipt.native_pair &&
             receipt.flow_trt,
         "recette cache seul + paire native avec GMFlow TensorRT non attestée");
  }
  const auto order = name_order(*engine);
  KernelOps& ops = *backend->kernels();
  const Shape source_shape{.dims = {1, 3, kSourceH, kSourceW}};
  std::array<std::unique_ptr<TensorBuffer>, 3> image_buffers;
  std::array<Tensor, 3> images;
  for (std::size_t i = 0; i < image_buffers.size(); ++i) {
    image_buffers[i] = take(backend->alloc_tensor(TensorType::F16, source_shape), "source RGB");
    images[i] = image_buffers[i]->tensor();
    const auto raw = read_frame(argv[5 + i]);
    cuda_ok(cudaMemcpy(address(images[i]), raw.data(), raw.size() * sizeof(raw[0]), cudaMemcpyHostToDevice),
            "source RGB exacte");
  }
  cuda_ok(cudaDeviceSynchronize(), "sources prêtes");
  auto padded = take(backend->alloc_tensor(TensorType::F16, frame_shape), "entrée paire");
  const Buffers ab = allocate_outputs(*backend, order), bc = allocate_outputs(*backend, order);
  Host witness;
  bool identity = true;
  // ABBA avec le même objet, puis chemin D2D de contrôle. A/A vérifie le bruit propre de ce calcul.
  constexpr std::array variants{Mode::Fresh, Mode::Alias, Mode::Alias, Mode::Fresh, Mode::Copy};
  for (std::size_t i = 0; i < variants.size(); ++i) {
    const bool same = run_pair(*backend, ops, *engine, images, padded->tensor(), ab, bc, order, variants[i],
                               witness, i == 0);
    std::cout << std::format("passage {} {} exact {}\n", i, mode_text(variants[i]), same);
    identity = identity && same;
  }
  std::size_t fresh = 0, alias = 0, copied = 0;
  for (const auto& s : ops.gpu_profile()) {
    std::cout << std::format("profil {} : {} appels\n", s.name, s.count);
    if (s.name.starts_with("GMFSS paire native, A reprise sans copie"))
      alias += s.count;
    else if (s.name.starts_with("GMFSS paire native, A reprise"))
      copied += s.count;
    else if (s.name.starts_with("GMFSS paire native "))
      fresh += s.count;
  }
  const bool routes = fresh == 7 && alias == 2 && copied == 1;
  std::cout << std::format("preuves : fresh {} alias {} copie {} (attendu 7/2/1), identité 14 sorties {}\n",
                           fresh, alias, copied, identity);
  backend->drain();
  return identity && routes ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    return main_inner(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "qualification interrompue : " << error.what() << '\n';
    return 2;
  }
}
