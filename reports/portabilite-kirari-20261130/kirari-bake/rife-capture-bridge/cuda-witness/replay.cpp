#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cuda.h>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/backend.h"

namespace {

namespace fs = std::filesystem;
using namespace kirari::gpu;
using kirari::Refusal;
constexpr std::size_t kPlane = 1920U * 1088U;
constexpr std::string_view kGuard = "RIFE natif repris du verdict gardé";
constexpr std::string_view kRoles =
    "encodeur f32, bloc 0 TensorRT, bloc 1 TensorRT, bloc 2 TensorRT, bloc 3 mixtes et tête f32, bloc 4 f16, "
    "fin fondue";

void require(bool ok, std::string_view why) {
  if (!ok) throw std::runtime_error(std::string(why));
}

template <typename V>
V checked(std::expected<V, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  return std::move(*value);
}

void checked(std::expected<void, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
}

class Library {
 public:
  explicit Library(const char* path) : handle_(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
    if (!handle_) throw std::runtime_error(dlerror());
  }
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  ~Library() { dlclose(handle_); }

  template <typename Fn>
  Fn function(const char* name) const {
    auto address = dlsym(handle_, name);
    require(address, name);
    return reinterpret_cast<Fn>(address);
  }

 private:
  void* handle_;
};

void check_cuda(CUresult result, std::string_view operation) {
  if (result != CUDA_SUCCESS)
    throw std::runtime_error(std::string(operation) + " CUDA=" + std::to_string(static_cast<int>(result)));
}

DeviceUuid parse_uuid(std::string_view value) {
  DeviceUuid uuid{};
  require(value.size() == 2 * uuid.size(), "UUID CUDA invalide");
  for (std::size_t i = 0; i < uuid.size(); ++i) {
    const auto* begin = value.data() + 2 * i;
    unsigned x = 0;
    const auto [end, error] = std::from_chars(begin, begin + 2, x, 16);
    require(end == begin + 2 && error == std::errc{}, "UUID CUDA invalide");
    uuid[i] = static_cast<std::uint8_t>(x);
  }
  return uuid;
}

std::vector<std::uint16_t> read_fixture(const char* path) {
  std::vector<std::uint16_t> words(11 * kPlane);
  std::ifstream in(path, std::ios::binary);
  const auto bytes = static_cast<std::streamsize>(words.size() * sizeof(words[0]));
  require(in.read(reinterpret_cast<char*>(words.data()), bytes) && in.peek() == std::char_traits<char>::eof(),
          "paire FP16 incorrecte");
  require(words[6 * kPlane] == 0x3800, "instant de la fixture différent de 0,5");
  return words;
}

void write_tensor(const fs::path& path, const void* data, std::size_t bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  out.close();
  require(out.good(), "écriture du tenseur impossible");
}

CUdeviceptr device_ptr(const Tensor& tensor) {
  require(tensor.handle != 0 && tensor.offset == 0, "tenseur CUDA dense attendu");
  return static_cast<CUdeviceptr>(tensor.handle);
}

class B4Snapshot {
 public:
  B4Snapshot(const Library& module, CUdeviceptr input, CUdeviceptr flow, CUdeviceptr mask)
      : read_(module.function<Read>("kirari_probe_b4_read")),
        disarm_(module.function<Disarm>("kirari_probe_b4_disarm")) {
    const auto arm = module.function<Arm>("kirari_probe_b4_arm");
    require(arm(reinterpret_cast<const void*>(input), reinterpret_cast<const void*>(flow),
                reinterpret_cast<const void*>(mask)) == 0,
            "armement de la capture B4 impossible");
  }
  B4Snapshot(const B4Snapshot&) = delete;
  B4Snapshot& operator=(const B4Snapshot&) = delete;
  ~B4Snapshot() { disarm_(); }

  void write(const fs::path& folder) const {
    constexpr std::array names{"activation.f16", "accumulated.f16", "cuda_weights.u32", "bias.f32"};
    for (unsigned i = 0; i < names.size(); ++i) {
      const void* data = nullptr;
      std::size_t bytes = 0;
      require(read_(i, &data, &bytes) == 0 && data && bytes != 0,
              "instantané de l'entrée native B4 absent ou non fini");
      write_tensor(folder / names[i], data, bytes);
    }
  }

 private:
  using Arm = int (*)(const void*, const void*, const void*);
  using Read = int (*)(unsigned, const void**, std::size_t*);
  using Disarm = void (*)();
  Read read_;
  Disarm disarm_;
};

void execute(const char* module, const char* cache, const char* manifest, const char* artifact_key,
             const char* input, const char* output, const char* uuid, bool capture_b4) {
  const auto pair = read_fixture(input);
  const Library cuda("libcuda.so.1");
  const Library backend_module(module);
  const auto abi = backend_module.function<decltype(&kirari_backend_abi)>("kirari_backend_abi");
  const auto layout = backend_module.function<BackendLayoutFn>("kirari_backend_layout");
  const auto create = backend_module.function<BackendCreateFn>("kirari_backend_create");
  const auto destroy = backend_module.function<BackendDestroyFn>("kirari_backend_destroy");
  require(abi() == kBackendAbi && layout() == kBackendLayout, "ABI différente de la capture CUDA");

  kirari::GpuDevice render;
  render.uuid = parse_uuid(uuid);
  Refusal refusal;
  std::atomic<bool> native_guard{false};
  const auto log = [&native_guard](BackendLogLevel, std::string_view text) {
    if (text.contains(kGuard) && text.contains(kRoles)) native_guard.store(true, std::memory_order_relaxed);
    std::cerr << text << '\n';
  };
  const BackendInit init{.render = &render,
                         .cache_dir = cache,
                         .log = log,
                         .trials = kTrialRifeNative | kTrialTrtCacheOnly,
                         .refusal = &refusal};
  std::unique_ptr<Backend, BackendDestroyFn> backend(create(kBackendAbi, &init), destroy);
  if (!backend) throw std::runtime_error(refusal.detail);
  const auto caps = backend->capabilities();
  require(caps.rife_fused && caps.name == "tensorrt" && caps.device_name == "NVIDIA GeForce RTX 4070 Ti",
          "moteur ou GPU différent de la capture");
  const Artifact artifact{.cache_key = artifact_key, .path = manifest, .reused = true, .reduced = {}};
  const auto engine = checked(backend->load(artifact));
  require(native_guard.load(std::memory_order_relaxed), "verdict natif gardé différent de la capture");
  const auto ins = engine->input_names();
  const auto outs = engine->output_names();
  require(ins.size() == 1 && ins[0] == "input" && outs.size() == 2 && outs[0] == "flow" && outs[1] == "mask",
          "rôles des tenseurs RIFE différents de la capture");

  const auto in_gpu = checked(backend->alloc_tensor(TensorType::F16, {.dims = {1, 11, 1088, 1920}}));
  const auto flow_gpu = checked(backend->alloc_tensor(TensorType::F16, {.dims = {1, 4, 1088, 1920}}));
  const auto mask_gpu = checked(backend->alloc_tensor(TensorType::F16, {.dims = {1, 1, 1088, 1920}}));
  const auto upload = cuda.function<decltype(&cuMemcpyHtoD)>("cuMemcpyHtoD_v2");
  const auto download = cuda.function<decltype(&cuMemcpyDtoH)>("cuMemcpyDtoH_v2");
  const auto synchronize = cuda.function<decltype(&cuCtxSynchronize)>("cuCtxSynchronize");
  const auto get_context = cuda.function<decltype(&cuCtxGetCurrent)>("cuCtxGetCurrent");
  CUcontext active = nullptr;
  check_cuda(get_context(&active), "cuCtxGetCurrent");
  require(active != nullptr, "le backend n'a pas laissé de contexte CUDA actif");

  std::vector<std::uint16_t> flow(4 * kPlane, 0x7e00), mask(kPlane, 0x7e00);
  check_cuda(upload(device_ptr(in_gpu->tensor()), pair.data(), pair.size() * 2), "upload pair");
  check_cuda(upload(device_ptr(flow_gpu->tensor()), flow.data(), flow.size() * 2), "poison flow");
  check_cuda(upload(device_ptr(mask_gpu->tensor()), mask.data(), mask.size() * 2), "poison mask");
  // Les trois copies de préparation doivent précéder tous les streams explicites du lecteur.
  check_cuda(synchronize(), "cuCtxSynchronize upload");
  const std::array inputs{in_gpu->tensor()};
  std::array outputs{flow_gpu->tensor(), mask_gpu->tensor()};
  std::optional<B4Snapshot> snapshot;
  if (capture_b4)
    snapshot.emplace(backend_module, device_ptr(inputs[0]), device_ptr(outputs[0]), device_ptr(outputs[1]));
  checked(backend->enqueue(*engine, inputs, outputs));
  backend->drain();
  check_cuda(synchronize(), "cuCtxSynchronize inference");

  check_cuda(download(flow.data(), device_ptr(outputs[0]), flow.size() * 2), "download flow");
  check_cuda(download(mask.data(), device_ptr(outputs[1]), mask.size() * 2), "download mask");
  require(std::none_of(flow.begin(), flow.end(), [](auto bits) { return (bits & 0x7c00U) == 0x7c00U; }),
          "flot CUDA non fini ou incomplet");
  require(std::all_of(mask.begin(), mask.end(), [](auto bits) { return bits <= 0x3c00U || bits == 0x8000U; }),
          "masque CUDA hors [0,1] ou incomplet");
  require(fs::create_directory(output), "dossier de sortie déjà présent ou inaccessible");
  if (snapshot) snapshot->write(output);
  write_tensor(fs::path(output) / (snapshot ? "expected-flow.f16" : "flow.f16"), flow.data(),
               flow.size() * sizeof(flow[0]));
  write_tensor(fs::path(output) / (snapshot ? "expected-mask.f16" : "mask.f16"), mask.data(),
               mask.size() * sizeof(mask[0]));
  std::cout << "backend=tensorrt native_verdict=reused first_block=0 encode=Both input=f16_11x1088x1920 "
            << "flow_elements=" << flow.size() << " mask_elements=" << mask.size() << " abi=" << abi()
            << " native_b4_snapshot=" << capture_b4 << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--cpu-abi") {
      std::cout << "abi=" << kBackendAbi << " layout=" << kBackendLayout << '\n';
      return 0;
    }
    const bool capture_b4 = argc == 9 && std::string_view(argv[8]) == "--capture-b4";
    require(argc == 8 || capture_b4,
            "usage : replay MODULE CACHE MANIFEST KEY INPUT OUTPUT UUID [--capture-b4]");
    execute(argv[1], argv[2], argv[3], argv[4], argv[5], argv[6], argv[7], capture_b4);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
