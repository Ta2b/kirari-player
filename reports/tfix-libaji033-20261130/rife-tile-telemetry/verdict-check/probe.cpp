// Rejeu du vrai backend RC11 ; mode --abi sans initialiser CUDA.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <expected>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/backend.h"

namespace {
using namespace kirari;
using namespace kirari::gpu;
constexpr int kHeight = 1088;
constexpr int kWidth = 1920;
constexpr std::size_t kPlane = static_cast<std::size_t>(kHeight) * kWidth;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
T take(std::expected<T, Refusal> result) {
  if (!result) throw std::runtime_error(result.error().detail);
  return std::move(result).value();
}

template <class T>
T symbol(void* module, const char* name) {
  const auto addr = dlsym(module, name);
  require(addr != nullptr, name);
  return reinterpret_cast<T>(addr);
}

void* address(const Tensor& tensor) {
  return reinterpret_cast<void*>(tensor.handle + tensor.offset);
}

void replay(void* module, char** argv, bool native) {
  const auto make = symbol<BackendCreateFn>(module, "kirari_backend_create");
  const auto destroy = symbol<BackendDestroyFn>(module, "kirari_backend_destroy");
  Refusal refusal;
  const BackendInit init{.cache_dir = argv[3],
                         .log =
                             [](BackendLogLevel, std::string_view message) {
                               std::fprintf(stderr, "%.*s\n", static_cast<int>(message.size()),
                                            message.data());
                             },
                         .trials = kTrialTrtCacheOnly | kTrialRifeHwc8 | (native ? kTrialRifeNative : 0U),
                         .refusal = &refusal};
  std::unique_ptr<Backend, BackendDestroyFn> backend(make(kBackendAbi, &init), destroy);
  if (!backend) throw std::runtime_error(refusal.detail);
  const std::filesystem::path manifest = argv[4];
  const ModelSpec spec{.id = manifest.stem().string(), .onnx_path = manifest, .sha256 = argv[5]};
  const Shape input_shape{.dims = {1, 11, kHeight, kWidth}};
  Progress progress;
  const Artifact artifact = take(backend->build(spec, {input_shape, input_shape, input_shape}, progress));
  auto engine = take(backend->load(artifact));
  const auto names = engine->output_names();
  require(names.size() == 2 && names[0] == "flow" && names[1] == "mask", "sorties inattendues");
  auto input = take(backend->alloc_tensor(TensorType::F16, input_shape));
  auto flow = take(backend->alloc_tensor(TensorType::F16, Shape{.dims = {1, 4, kHeight, kWidth}}));
  auto mask = take(backend->alloc_tensor(TensorType::F16, Shape{.dims = {1, 1, kHeight, kWidth}}));
  std::ifstream fixture(argv[6], std::ios::binary);
  std::vector<std::uint16_t> bytes(11 * kPlane);
  fixture.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size() * 2));
  require(fixture && fixture.peek() == EOF, "entrée FP16 de taille inattendue");
  const auto inputs = std::array{input->tensor()};
  auto outputs = std::array{flow->tensor(), mask->tensor()};
  check(cudaMemcpy(address(inputs[0]), bytes.data(), bytes.size() * 2, cudaMemcpyHostToDevice));
  check(cudaMemset(address(outputs[0]), 0xff, 4 * kPlane * 2));
  check(cudaMemset(address(outputs[1]), 0xff, kPlane * 2));
  check(cudaDeviceSynchronize());
  take(backend->enqueue(*engine, inputs, outputs));
  backend->drain();
  check(cudaDeviceSynchronize());
  std::ofstream result(argv[7], std::ios::binary | std::ios::trunc);
  bytes.resize(4 * kPlane);
  check(cudaMemcpy(bytes.data(), address(outputs[0]), bytes.size() * 2, cudaMemcpyDeviceToHost));
  result.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size() * 2));
  bytes.resize(kPlane);
  check(cudaMemcpy(bytes.data(), address(outputs[1]), bytes.size() * 2, cudaMemcpyDeviceToHost));
  result.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size() * 2));
  result.close();
  require(static_cast<bool>(result), "écriture incomplète du flot et du masque");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 3, "Usage : probe MODULE --abi|native|trt [CACHE MANIFEST SHA FIXTURE OUTPUT]");
    void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) throw std::runtime_error(dlerror());
    const auto close = [](void* module) { dlclose(module); };
    const std::unique_ptr<void, decltype(close)> module(handle, close);
    const int abi = symbol<BackendAbiFn>(handle, "kirari_backend_abi")();
    const std::uint64_t layout = symbol<BackendLayoutFn>(handle, "kirari_backend_layout")();
    take(check_backend_abi(abi, layout));
    std::printf("ABI %d, layout %016llx\n", abi, static_cast<unsigned long long>(layout));
    const std::string_view mode = argv[2];
    if (mode == "--abi" && argc == 3) return 0;
    require(argc == 8 && (mode == "native" || mode == "trt"), "commande incomplète");
    replay(handle, argv, mode == "native");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
