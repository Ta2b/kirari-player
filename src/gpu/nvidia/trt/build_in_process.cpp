// La construction d'un moteur TensorRT dans le processus (trt/build_in_process.h).
#include "gpu/nvidia/trt/build_in_process.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <exception>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "prepare/trt_build_args.h"
#include "prepare/utf8.h"

namespace kirari::gpu::cuda {
namespace {

using Clock = std::chrono::steady_clock;

// Les lignes vers on_line, depuis les fils de TensorRT comme depuis le nôtre.
class Lines {
 public:
  explicit Lines(const prepare::LineSink& sink) : sink_(sink) {}
  void put(std::string_view line) {
    const std::scoped_lock guard(lock_);
    if (sink_) sink_(line);
  }

 private:
  const prepare::LineSink& sink_;
  std::mutex lock_;
};

class Logger final : public nvinfer1::ILogger {
 public:
  explicit Logger(Lines& lines) : lines_(lines) {}
  void log(Severity severity, const char* message) noexcept override {
    if (severity == Severity::kVERBOSE) return;
    const char* tag = severity <= Severity::kERROR ? "[E]" : severity == Severity::kWARNING ? "[W]" : "[I]";
    try {
      lines_.put(std::format("{} [TRT] {}", tag, message));
    } catch (...) {  // NOLINT(bugprone-empty-catch) : rien ne doit sortir vers TensorRT
    }
  }

 private:
  Lines& lines_;
};

// Le moniteur de progression : chaque phase avance de ses étapes, la phase en cours d'une phase mère y compte
// pour sa part ; la fraction de la première phase racine s'écrit en « &&&& PROGRESS ». Il abandonne la
// construction à l'arrêt demandé ou au délai.
class Monitor final : public nvinfer1::IProgressMonitor {
 public:
  Monitor(Lines& lines, const std::stop_token& stop, Clock::time_point deadline)
      : lines_(lines), stop_(stop), deadline_(deadline) {}

  void phaseStart(const char* name, const char* parent, int32_t steps) noexcept override {
    const std::scoped_lock guard(lock_);
    try {
      phases_[name] = {.parent = parent != nullptr ? parent : "", .steps = std::max(steps, 1), .done = 0};
      if (parent == nullptr && root_.empty()) root_ = name;
      if (parent != nullptr) active_[parent] = name;
    } catch (...) {  // NOLINT(bugprone-empty-catch) : rien ne doit sortir vers TensorRT
    }
  }

  bool stepComplete(const char* name, int32_t step) noexcept override {
    const std::scoped_lock guard(lock_);
    try {
      if (auto found = phases_.find(name); found != phases_.end()) found->second.done = step + 1;
      report(name);
    } catch (...) {  // NOLINT(bugprone-empty-catch) : rien ne doit sortir vers TensorRT
    }
    stopped_ = stop_.stop_requested() || Clock::now() > deadline_;
    return !stopped_;
  }

  void phaseFinish(const char* name) noexcept override {
    const std::scoped_lock guard(lock_);
    try {
      if (auto found = phases_.find(name); found != phases_.end()) {
        found->second.done = found->second.steps;
        if (!found->second.parent.empty()) active_.erase(found->second.parent);
        // phaseFinish peut venir avant la dernière étape : la mère avance d'une étape à sa place.
      }
      report(name);
    } catch (...) {  // NOLINT(bugprone-empty-catch) : rien ne doit sortir vers TensorRT
    }
  }

  bool stopped() const { return stopped_; }

 private:
  struct Phase {
    std::string parent;
    int32_t steps = 1;
    int32_t done = 0;
  };

  double progress(const std::string& name, int depth = 0) const {
    const auto found = phases_.find(name);
    if (found == phases_.end() || depth > 8) return 0.0;
    double done = std::min(found->second.done, found->second.steps);
    if (const auto child = active_.find(name); child != active_.end() && done < found->second.steps)
      done += progress(child->second, depth + 1);
    return std::min(1.0, done / found->second.steps);
  }

  void report(const std::string& phase) {
    if (root_.empty()) return;
    const double done = progress(root_);
    if (done < reported_ + 0.002 && done < 1.0) return;
    reported_ = done;
    lines_.put(std::format("&&&& PROGRESS {:.4f} {}", done, phase));
  }

  Lines& lines_;
  std::stop_token stop_;
  Clock::time_point deadline_;
  std::mutex lock_;
  std::map<std::string, Phase> phases_;
  std::map<std::string, std::string> active_;  // la phase fille en cours de chaque phase
  std::string root_;
  double reported_ = -1.0;
  bool stopped_ = false;
};

template <typename T>
struct Release {
  void operator()(T* p) const { delete p; }  // NOLINT(cppcoreguidelines-owning-memory) : objets de TensorRT
};
template <typename T>
using Owned = std::unique_ptr<T, Release<T>>;

// L'analyseur ONNX, chargé à la demande : le module n'en dépend pas pour s'ouvrir (le cache seul suffit).
using ParserFactory = void* (*)(void*, void*, int) noexcept;
ParserFactory parser_factory() {
#ifdef _WIN32
  HMODULE library = LoadLibraryW(L"nvonnxparser_11.dll");
  return library == nullptr
             ? nullptr
             : reinterpret_cast<ParserFactory>(  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
                   GetProcAddress(library, "createNvOnnxParser_INTERNAL"));
#else
  void* library = dlopen("libnvonnxparser.so.11", RTLD_NOW | RTLD_LOCAL);
  return library == nullptr
             ? nullptr
             : reinterpret_cast<ParserFactory>(  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
                   dlsym(library, "createNvOnnxParser_INTERNAL"));
#endif
}

nvinfer1::Dims dims_of(const std::vector<std::int64_t>& values) {
  nvinfer1::Dims d{};
  d.nbDims = static_cast<int32_t>(std::min<std::size_t>(values.size(), nvinfer1::Dims::MAX_DIMS));
  for (int32_t i = 0; i < d.nbDims; ++i) d.d[i] = values[static_cast<std::size_t>(i)];
  return d;
}

const prepare::NamedShape* shape_named(const std::vector<prepare::NamedShape>& shapes,
                                       std::string_view name) {
  const auto found = std::ranges::find(shapes, name, &prepare::NamedShape::name);
  return found == shapes.end() ? nullptr : &*found;
}

bool write_file(const std::string& path, const void* data, std::size_t size) {
  std::ofstream out(prepare::path_from_utf8(path), std::ios::binary | std::ios::trunc);
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  return static_cast<bool>(out);
}

bool fail(Lines& lines, std::string_view why) {
  lines.put(std::format("[E] {}", why));
  return false;
}

// --- Appareil et réseau ---

bool select_device(const prepare::TrtBuildArgs& a, Lines& lines) {
  if (a.device >= 0 && cudaSetDevice(a.device) != cudaSuccess) return fail(lines, "cudaSetDevice");
  int device = 0;
  cudaDeviceProp properties{};
  if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&properties, device) != cudaSuccess)
    return fail(lines, "cudaGetDeviceProperties");
  lines.put(std::format("[I] Selected Device: {}", properties.name));
  return true;
}

// L'analyseur reste vivant jusqu'à la fin de la construction : il garde les poids du réseau.
Owned<nvonnxparser::IParser> parse_network(const std::string& onnx, nvinfer1::INetworkDefinition& network,
                                           Logger& logger, Lines& lines) {
  const ParserFactory factory = parser_factory();
  if (factory == nullptr) {
    fail(lines, "libnvonnxparser introuvable");
    return nullptr;
  }
  Owned<nvonnxparser::IParser> parser(
      static_cast<nvonnxparser::IParser*>(factory(&network, &logger, NV_ONNX_PARSER_VERSION)));
  if (!parser) {
    fail(lines, "createNvOnnxParser");
    return nullptr;
  }
  lines.put("[I] Start parsing network model.");
  if (!parser->parseFromFile(onnx.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
    for (int i = 0; i < parser->getNbErrors(); ++i)
      lines.put(std::format("[E] {}", parser->getError(i)->desc()));
    fail(lines, "lecture du modèle ONNX");
    return nullptr;
  }
  lines.put("[I] Finished parsing network model.");
  return parser;
}

// --- Configuration ---

bool add_profile(const prepare::TrtBuildArgs& a, nvinfer1::IBuilder& builder,
                 nvinfer1::INetworkDefinition& network, nvinfer1::IBuilderConfig& config, Lines& lines) {
  if (a.opt.empty()) return true;
  nvinfer1::IOptimizationProfile* profile = builder.createOptimizationProfile();
  for (int32_t i = 0; i < network.getNbInputs(); ++i) {
    const char* name = network.getInput(i)->getName();
    const auto* opt = shape_named(a.opt, name);
    if (opt == nullptr) continue;
    const auto* lo = shape_named(a.min, name);
    const auto* hi = shape_named(a.max, name);
    using nvinfer1::OptProfileSelector;
    if (!profile->setDimensions(name, OptProfileSelector::kMIN, dims_of((lo != nullptr ? lo : opt)->dims)) ||
        !profile->setDimensions(name, OptProfileSelector::kOPT, dims_of(opt->dims)) ||
        !profile->setDimensions(name, OptProfileSelector::kMAX, dims_of((hi != nullptr ? hi : opt)->dims)))
      return fail(lines, std::format("formes de l'entrée {}", name));
  }
  if (config.addOptimizationProfile(profile) < 0) return fail(lines, "profil d'optimisation");
  return true;
}

bool set_options(const prepare::TrtBuildArgs& a, nvinfer1::INetworkDefinition& network,
                 nvinfer1::IBuilderConfig& config, Lines& lines) {
  // Comme trtexec (ses « Build Options ») : entrées et sorties en CHW linéaire, huit mesures par tactique.
  const auto linear = 1U << static_cast<std::uint32_t>(nvinfer1::TensorFormat::kLINEAR);
  for (int32_t i = 0; i < network.getNbInputs(); ++i) network.getInput(i)->setAllowedFormats(linear);
  for (int32_t i = 0; i < network.getNbOutputs(); ++i) network.getOutput(i)->setAllowedFormats(linear);
  config.setAvgTimingIterations(8);
  if (a.optimization_level >= 0) config.setBuilderOptimizationLevel(a.optimization_level);
  if (a.tiling_level >= 0 &&
      !config.setTilingOptimizationLevel(static_cast<nvinfer1::TilingOptimizationLevel>(a.tiling_level)))
    return fail(lines, "niveau de pavage");
  if (a.workspace_mib > 0)
    config.setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, static_cast<std::size_t>(a.workspace_mib)
                                                                        << 20U);
  if (a.detailed) config.setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);
  return true;
}

Owned<nvinfer1::ITimingCache> attach_timing_cache(const prepare::TrtBuildArgs& a,
                                                  nvinfer1::IBuilderConfig& config, Lines& lines) {
  std::string cache_blob;
  if (!a.timing_cache.empty()) {
    std::ifstream in(prepare::path_from_utf8(a.timing_cache), std::ios::binary);
    cache_blob.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  Owned<nvinfer1::ITimingCache> cache(config.createTimingCache(cache_blob.data(), cache_blob.size()));
  if (!cache || !config.setTimingCache(*cache, false)) {
    fail(lines, "timing cache");
    return nullptr;
  }
  return cache;
}

// --- Écritures ---

bool write_layer_info(const std::string& path, const nvinfer1::IHostMemory& plan, Logger& logger) {
  Owned<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
  Owned<nvinfer1::ICudaEngine> engine(runtime ? runtime->deserializeCudaEngine(plan.data(), plan.size())
                                              : nullptr);
  Owned<nvinfer1::IEngineInspector> inspector(engine ? engine->createEngineInspector() : nullptr);
  const char* info =
      inspector ? inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON) : nullptr;
  return info != nullptr && write_file(path, info, std::string_view(info).size());
}

bool write_outputs(const prepare::TrtBuildArgs& a, const nvinfer1::IHostMemory& plan,
                   nvinfer1::ITimingCache& cache, Logger& logger, Lines& lines) {
  if (!a.timing_cache.empty()) {
    Owned<nvinfer1::IHostMemory> blob(cache.serialize());
    if (!blob || !write_file(a.timing_cache, blob->data(), blob->size()))
      return fail(lines, "écriture du timing cache");
  }
  if (!a.engine.empty() && !write_file(a.engine, plan.data(), plan.size()))
    return fail(lines, "écriture du moteur");
  if (!a.layer_info.empty() && !write_layer_info(a.layer_info, plan, logger))
    return fail(lines, "rapport des couches");
  return true;
}

// --- Le travail ---

// Ses lignes dites ; faux sur un échec (une ligne « [E] » l'a dit).
bool build(const prepare::TrtBuildArgs& a, Lines& lines, Monitor& monitor) {
  if (!select_device(a, lines)) return false;
  Logger logger(lines);
  Owned<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
  if (!builder) return fail(lines, "createInferBuilder");
  Owned<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
  if (!network) return fail(lines, "createNetworkV2");
  const Owned<nvonnxparser::IParser> parser = parse_network(a.onnx, *network, logger, lines);
  if (!parser) return false;
  Owned<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
  if (!config) return fail(lines, "createBuilderConfig");
  if (!set_options(a, *network, *config, lines) || !add_profile(a, *builder, *network, *config, lines))
    return false;
  Owned<nvinfer1::ITimingCache> cache = attach_timing_cache(a, *config, lines);
  if (!cache) return false;
  config->setProgressMonitor(&monitor);
  const auto started = Clock::now();
  Owned<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
  if (!plan || plan->size() == 0)
    return fail(lines, monitor.stopped() ? "construction interrompue" : "construction refusée");
  lines.put("[I] Engine generation completed.");
  if (!write_outputs(a, *plan, *cache, logger, lines)) return false;
  lines.put(std::format("[I] Engine built in {:.3f} sec.",
                        std::chrono::duration<double>(Clock::now() - started).count()));
  return true;
}

}  // namespace

std::expected<prepare::ProcessExit, Refusal> build_in_process(const prepare::ProcessSpec& spec,
                                                              const prepare::LineSink& on_line,
                                                              const std::stop_token& stop) {
  if (spec.timeout <= std::chrono::milliseconds::zero())
    return refuse(RefusalCode::FieldOutOfRange, "constructeur dans le processus : délai non positif");
  auto args = prepare::parse_trt_build_args(spec.args);
  if (!args) return std::unexpected(std::move(args.error()));
  const auto started = Clock::now();
  Lines lines(on_line);
  lines.put(std::format("&&&& RUNNING TensorRT.trtexec [TensorRT v{}] # kirari (dans le processus)",
                        getInferLibVersion()));
  int previous = -1;
  static_cast<void>(cudaGetDevice(&previous));
  Monitor monitor(lines, stop, started + spec.timeout);
  bool ok = false;
  try {
    ok = build(*args, lines, monitor);
  } catch (const std::exception& error) {
    lines.put(std::format("[E] {}", error.what()));
  }
  if (previous >= 0) static_cast<void>(cudaSetDevice(previous));
  lines.put(ok ? "&&&& PASSED TensorRT.trtexec" : "&&&& FAILED TensorRT.trtexec");
  const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started);
  if (!ok && monitor.stopped())
    return prepare::ProcessExit{
        .kind = stop.stop_requested() ? prepare::ExitKind::Cancelled : prepare::ExitKind::TimedOut,
        .code = 1,
        .elapsed = elapsed};
  return prepare::ProcessExit{.kind = prepare::ExitKind::Exited, .code = ok ? 0 : 1, .elapsed = elapsed};
}

}  // namespace kirari::gpu::cuda
