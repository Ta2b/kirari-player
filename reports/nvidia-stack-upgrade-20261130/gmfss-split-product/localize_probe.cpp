// Sonde hors produit : aucun moteur monolithique, même comme référence de réglage.
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>

#include "prepare/gmfss_fused.h"
#include "prepare/gmfss_native.h"
#include "prepare/onnx_split.h"
#include "prepare/sha256.h"

#ifndef GMFSS_CPU_EXTRACT_ONLY
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include "gpu/cuda/backend/gmfss_native_net.h"
#endif

namespace fs = std::filesystem;
namespace prep = kirari::prepare;
namespace {
constexpr int kH = 576, kW = 960;
constexpr char kMid[] = "/ifnet/Add_16_output_0";

void require(bool ok, const std::string& detail) {
  if (!ok) throw std::runtime_error(detail);
}

std::vector<std::byte> read(const fs::path& path, std::size_t size) {
  require(fs::is_regular_file(path) && fs::file_size(path) == size, "taille incorrecte : " + path.string());
  std::ifstream src(path, std::ios::binary);
  std::vector<std::byte> bytes(size);
  require(bool(src.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size))) &&
              src.peek() == std::ifstream::traits_type::eof(),
          "lecture incorrecte : " + path.string());
  return bytes;
}

std::vector<std::byte> fusion(const fs::path& path) {
  auto bytes = read(path, 26504467);
  prep::Sha256 sha;
  sha.update(bytes);
  require(sha.hex() == prep::kGmfssFusion1080T2Sha, "SHA t2 différent");
  auto name = prep::gmfss_ifnet_tensor(bytes);
  require(name && *name == kMid, "frontière structurelle différente");
  return bytes;
}

void save(const fs::path& path, const char* data, std::size_t bytes) {
  std::ofstream dst(path, std::ios::binary | std::ios::noreplace);
  require(bool(dst.write(data, static_cast<std::streamsize>(bytes))),
          "écriture exclusive : " + path.string());
}

void extract(const fs::path& model, const fs::path& out) {
  auto bytes = fusion(model);
  auto grid = prep::gmfss_grid(bytes);
  require(grid && grid->steps.size() == 45, "GridNet : structure inattendue");
  const std::array<prep::SplitTensor, 3> inputs{{
      {.name = "half0", .dims = {1, 3, kH, kW}},
      {.name = "half1", .dims = {1, 3, kH, kW}},
      {.name = "time", .dims = {1, 1, 1, 1}},
  }};
  const std::array<prep::SplitTensor, 1> outputs{{{.name = kMid, .dims = {1, 3, kH, kW}}}};
  // Même coupe que gmfss_ifnet ; seule la forme de ValueInfo de sortie devient explicite.
  auto part = prep::extract_subgraph(bytes, inputs, outputs, "gmfss_ifnet");
  if (!part) throw std::runtime_error(part.error().detail);
  save(out, reinterpret_cast<const char*>(part->data()), part->size());
  std::cout << "gridnet_steps=" << grid->steps.size() << '\n';
}

#ifndef GMFSS_CPU_EXTRACT_ONLY
namespace trt = nvinfer1;
namespace cuda = kirari::gpu::cuda;
void ck(cudaError_t code) {
  require(code == cudaSuccess, cudaGetErrorString(code));
}

struct Device {
  void* ptr = nullptr;
  ~Device() {
    if (ptr) cudaFree(ptr);
  }
  Device() = default;
  Device(const Device&) = delete;
  void allocate(std::size_t size) { ck(cudaMalloc(&ptr, size)); }
  void upload(const fs::path& path, std::size_t size) {
    auto bytes = read(path, size);
    allocate(size);
    ck(cudaMemcpy(ptr, bytes.data(), size, cudaMemcpyHostToDevice));
  }
};
struct Stream {
  cudaStream_t value{};
  Stream() { ck(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
};
struct Logger : trt::ILogger {
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << message << '\n';
  }
};

constexpr std::size_t fp16_bytes(int c, int h, int w) {
  return 2ULL * c * h * w;
}

void bind(trt::ICudaEngine& engine, trt::IExecutionContext& ctx, const char* name, int c, int h, int w,
          trt::TensorIOMode mode, void* address) {
  auto s = engine.getTensorShape(name);
  require(s.nbDims == 4 && s.d[0] == 1 && s.d[1] == c && s.d[2] == h && s.d[3] == w &&
              engine.getTensorIOMode(name) == mode &&
              engine.getTensorDataType(name) == trt::DataType::kHALF &&
              engine.getTensorFormat(name) == trt::TensorFormat::kLINEAR &&
              engine.getTensorLocation(name) == trt::TensorLocation::kDEVICE &&
              ctx.setTensorAddress(name, address),
          std::string("contrat IFNet invalide : ") + name);
}

void infer(const fs::path& model, const fs::path& plan, const fs::path& dir, const fs::path& out,
           const fs::path& report, const fs::path& mid_out) {
  require(!fs::exists(out) && !fs::exists(report) && !fs::exists(mid_out), "sortie déjà présente");
  auto grid = prep::gmfss_grid(fusion(model));
  if (!grid) throw std::runtime_error(grid.error().detail);
  const auto size = fs::file_size(plan);
#if defined(GMFSS_FP32_PLAN_DIAGNOSTIC)
  constexpr auto plan_limit = 384ULL * 1024 * 1024;
#elif defined(GMFSS_EXPANDED_PLAN_DIAGNOSTIC)
  constexpr auto plan_limit = 192ULL * 1024 * 1024;
#else
  constexpr auto plan_limit = 64ULL * 1024 * 1024;
#endif
  require(size > 0 && size <= plan_limit, "plan hors budget");
  const auto blob = read(plan, size);

  ck(cudaSetDevice(0));
  int version = 0;
  ck(cudaRuntimeGetVersion(&version));
  require(version == 13050 && getInferLibVersion() == NV_TENSORRT_VERSION && getInferLibBuildVersion() == 63,
          "versions exécutées inattendues");
  cudaDeviceProp device{};
  ck(cudaGetDeviceProperties(&device, 0));
  require(device.major == 8 && device.minor == 9 && std::string(device.name) == "NVIDIA GeForce RTX 4070 Ti",
          "GPU hors périmètre");
  Stream stream;
  Logger log;
  std::unique_ptr<trt::IRuntime> trt_runtime(trt::createInferRuntime(log));
  require(bool(trt_runtime), "runtime TensorRT absent");
  std::unique_ptr<trt::ICudaEngine> engine(trt_runtime->deserializeCudaEngine(blob.data(), blob.size()));
  require(engine && engine->getNbIOTensors() == 4 && engine->getNbOptimizationProfiles() == 1,
          "le plan doit être le seul IFNet statique");
  std::unique_ptr<trt::IExecutionContext> ctx(engine->createExecutionContext());
  require(bool(ctx), "contexte IFNet absent");

  std::array<Device, 3> raw;
  constexpr std::array names{"half0", "half1", "time"};
  for (std::size_t i = 0; i < raw.size(); ++i) {
    const int c = i < 2 ? 3 : 1, h = i < 2 ? kH : 1, w = i < 2 ? kW : 1;
    raw[i].upload(dir / (std::string(names[i]) + ".f16"), fp16_bytes(c, h, w));
    bind(*engine, *ctx, names[i], c, h, w, trt::TensorIOMode::kINPUT, raw[i].ptr);
  }
  Device mid, output;
  mid.allocate(fp16_bytes(3, kH, kW));
  bind(*engine, *ctx, kMid, 3, kH, kW, trt::TensorIOMode::kOUTPUT, mid.ptr);
  std::array<Device, 6> warped;
  cuda::GmfssNativeInputs inputs{.rife = mid.ptr};
  constexpr std::array channels{67, 128, 192};
  for (std::size_t side = 0; side < 2; ++side) {
    auto& offsets = side == 0 ? inputs.warped0 : inputs.warped1;
    for (std::size_t level = 0; level < 3; ++level) {
      const std::string name = "warped" + std::to_string(side) + '_' + std::to_string(level + 1) + ".f16";
      auto& target = warped[side * 3 + level];
      target.upload(dir / name, fp16_bytes(channels[level], kH >> level, kW >> level));
      offsets[level] = target.ptr;
    }
  }
  std::string error;
  auto native = cuda::GmfssNativeNet::create(*grid, kH, kW, stream.value, error, false, false);
  require(native && native->pieces() == 4 && native->tuning().measured == 0, "GridNet statique : " + error);
  using Sum = cuda::RifeNativeSums;
  std::array<cuda::RifeNativePrecision, 4> f32;
  f32.fill({Sum::kF32, Sum::kF32});
  native->use(f32);
  native->use_join(false);
  native->use_tail(false);
  native->use_folded_tail(false);
  native->use_planar_head(false);
  native->use_planar_ring(false);

  std::unique_ptr<trt::IEngineInspector> inspector(engine->createEngineInspector());
  require(inspector && inspector->setExecutionContext(ctx.get()), "Inspector contextualisé indisponible");
  const std::string info = inspector->getEngineInformation(trt::LayerInformationFormat::kJSON);
  require(!info.empty(), "Inspector vide");
  save(report, info.data(), info.size());
  const auto bytes = fp16_bytes(3, 2 * kH, 2 * kW);
  output.allocate(bytes);
  std::vector<char> rgb(bytes);
  std::vector<std::uint16_t> intermediate(3 * kH * kW);
  struct Drain {
    cudaStream_t s;
    ~Drain() { cudaStreamSynchronize(s); }
  } drain{stream.value};
  ck(cudaMemsetAsync(mid.ptr, 0xff, fp16_bytes(3, kH, kW), stream.value));
  ck(cudaMemsetAsync(output.ptr, 0xff, bytes, stream.value));
  require(ctx->enqueueV3(stream.value), "enqueue IFNet seul refusé");
  ck(native->run(stream.value, inputs, output.ptr));
  ck(cudaMemcpyAsync(rgb.data(), output.ptr, bytes, cudaMemcpyDeviceToHost, stream.value));
  ck(cudaMemcpyAsync(intermediate.data(), mid.ptr, fp16_bytes(3, kH, kW), cudaMemcpyDeviceToHost,
                     stream.value));
  ck(cudaStreamSynchronize(stream.value));
  for (auto v : intermediate) require((v & 0x7c00U) != 0x7c00U, "IFNet non fini ou incomplet");
  prep::Sha256 mid_sha;
  mid_sha.update(std::as_bytes(std::span(intermediate)));
  save(out, rgb.data(), rgb.size());
  save(mid_out, reinterpret_cast<const char*>(intermediate.data()), fp16_bytes(3, kH, kW));
  std::cout << "ifnet_output_sha256=" << mid_sha.hex()
            << "\ngridnet_workspace_bytes=" << native->workspace_bytes() << '\n';
}

void grid_only(const fs::path& model, const fs::path& dir, const fs::path& mid, const fs::path& out) {
  require(!fs::exists(out), "sortie déjà présente");
  auto grid = prep::gmfss_grid(fusion(model));
  require(bool(grid), "GridNet source inattendu");
  ck(cudaSetDevice(0));
  int version = 0;
  ck(cudaRuntimeGetVersion(&version));
  require(version == 13050, "runtime CUDA différent");
  cudaDeviceProp device{};
  ck(cudaGetDeviceProperties(&device, 0));
  require(device.major == 8 && device.minor == 9 && std::string(device.name) == "NVIDIA GeForce RTX 4070 Ti",
          "GPU hors périmètre");
  Stream stream;
  Device middle, output;
  middle.upload(mid, fp16_bytes(3, kH, kW));
  std::array<Device, 6> warped;
  cuda::GmfssNativeInputs inputs{.rife = middle.ptr};
  constexpr std::array channels{67, 128, 192};
  for (std::size_t side = 0; side < 2; ++side) {
    auto& offsets = side == 0 ? inputs.warped0 : inputs.warped1;
    for (std::size_t l = 0; l < 3; ++l) {
      const auto name = "warped" + std::to_string(side) + '_' + std::to_string(l + 1) + ".f16";
      auto& buf = warped[side * 3 + l];
      buf.upload(dir / name, fp16_bytes(channels[l], kH >> l, kW >> l));
      offsets[l] = buf.ptr;
    }
  }
  std::string error;
  auto native = cuda::GmfssNativeNet::create(*grid, kH, kW, stream.value, error, false, false);
  require(native && native->pieces() == 4 && native->tuning().measured == 0, "GridNet statique : " + error);
  using Sum = cuda::RifeNativeSums;
  std::array<cuda::RifeNativePrecision, 4> f32;
  f32.fill({Sum::kF32, Sum::kF32});
  native->use(f32);
  native->use_join(false);
  native->use_tail(false);
  native->use_folded_tail(false);
  native->use_planar_head(false);
  native->use_planar_ring(false);
  const auto bytes = fp16_bytes(3, 2 * kH, 2 * kW);
  output.allocate(bytes);
  std::vector<char> rgb(bytes);
  struct Drain { cudaStream_t s; ~Drain() { cudaStreamSynchronize(s); } } drain{stream.value};
  ck(cudaMemsetAsync(output.ptr, 0xff, bytes, stream.value));
  ck(native->run(stream.value, inputs, output.ptr));
  ck(cudaMemcpyAsync(rgb.data(), output.ptr, bytes, cudaMemcpyDeviceToHost, stream.value));
  ck(cudaStreamSynchronize(stream.value));
  save(out, rgb.data(), rgb.size());
}
#endif
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 4 && std::string_view(argv[1]) == "extract") {
    extract(argv[2], argv[3]);
    return 0;
  }
#ifndef GMFSS_CPU_EXTRACT_ONLY
  if (argc == 8 && std::string_view(argv[1]) == "infer") {
    infer(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]);
    return 0;
  }
  if (argc == 6 && std::string_view(argv[1]) == "grid") {
    grid_only(argv[2], argv[3], argv[4], argv[5]);
    return 0;
  }
#endif
  throw std::runtime_error(
      "extract FUSION_T2.onnx IFNET.onnx | infer FUSION_T2.onnx IFNET.engine INPUTS OUTPUT.f16 "
      "INSPECTOR.json MID.f16 | grid FUSION_T2.onnx INPUTS MID.f16 OUTPUT.f16");
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
