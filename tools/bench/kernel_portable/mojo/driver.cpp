// Hôte de mesure pour les CUBIN de Mojo et Slang. Aucun calcul de la convolution côté hôte.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#ifndef KIRARI_C64_TILE_WIDTH
#define KIRARI_C64_TILE_WIDTH 16
#endif

namespace fs = std::filesystem;

static void check(CUresult status) {
  if (status == CUDA_SUCCESS) return;
  const char* cause = nullptr;
  cuGetErrorString(status, &cause);
  throw std::runtime_error(cause ? cause : "erreur du pilote CUDA");
}

template <class T>
static std::vector<T> read_file(const fs::path& path, size_t count) {
  if (fs::file_size(path) != count * sizeof(T))
    throw std::runtime_error("taille incorrecte : " + path.string());
  std::vector<T> data(count);
  std::ifstream input(path, std::ios::binary);
  input.exceptions(std::ios::badbit | std::ios::failbit);
  input.read(reinterpret_cast<char*>(data.data()), count * sizeof(T));
  return data;
}

static CUdeviceptr allocated(const void* data, size_t bytes) {
  CUdeviceptr ptr{};
  check(cuMemAlloc(&ptr, bytes));
  if (data) check(cuMemcpyHtoD(ptr, data, bytes));
  return ptr;
}

struct SlangBuffer {
  CUdeviceptr data;
  std::uint64_t count;
};
struct SlangGlobals {
  SlangBuffer image, weights, bias, output;
  CUdeviceptr dimensions;
};
static_assert(sizeof(SlangGlobals) == 72);

static void run(char** a, bool slang) {
  const int w = std::stoi(a[6]), h = std::stoi(a[7]), samples = std::stoi(a[8]);
  if (w < 1 || w > 960 || h < 1 || h > 540 || samples < 1) throw std::runtime_error("géométrie incorrecte");
  auto source = read_file<std::uint16_t>(a[3], 960 * 540 * 64);
  auto raw = read_file<std::uint16_t>(a[4], (73728 + 256) / 2);
  std::vector<std::uint16_t> cropped(w * h * 64), weights(9 * 64 * 64);
  for (int y = 0; y < h; ++y) std::copy_n(source.data() + y * 960 * 64, w * 64, cropped.data() + y * w * 64);
  for (int o = 0; o < 64; ++o)
    for (int k = 0; k < 9 * 64; ++k) weights[k * 64 + o] = raw[o * 9 * 64 + k];
  CUdevice device;
  CUcontext ctx;
  check(cuInit(0));
  check(cuDeviceGet(&device, 0));
  check(cuDevicePrimaryCtxRetain(&ctx, device));
  check(cuCtxSetCurrent(ctx));
  char name[256]{};
  check(cuDeviceGetName(name, sizeof(name), device));
  std::cout << "device\t" << name << '\n';
  CUmodule module;
  CUfunction kernel;
  CUstream stream;
  check(cuModuleLoad(&module, a[1]));
  check(cuModuleGetFunction(&kernel, module, a[2]));
  check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  const auto size = cropped.size() * sizeof(std::uint16_t);
  auto image = allocated(cropped.data(), size),
       filt = allocated(slang ? raw.data() : weights.data(), weights.size() * 2);
  auto bias = allocated(raw.data() + weights.size(), 256), result = allocated(nullptr, size);
  int width = w, height = h;
  void* args[] = {&image, &filt, &bias, &result, &width, &height};
  CUdeviceptr dimensions{};
  if (slang) {
    const std::array<std::uint32_t, 2> wh{std::uint32_t(w), std::uint32_t(h)};
    dimensions = allocated(wh.data(), sizeof(wh));
    const SlangGlobals globals{{image, cropped.size() / 4},
                               {filt, weights.size()},
                               {bias, 64},
                               {result, cropped.size() / 4},
                               dimensions};
    CUdeviceptr device_globals{};
    size_t bytes{};
    check(cuModuleGetGlobal(&device_globals, &bytes, module, "SLANG_globalParams"));
    if (bytes != sizeof(globals)) throw std::runtime_error("Disposition ABI Slang inconnue");
    check(cuMemcpyHtoD(device_globals, &globals, bytes));
  }
  auto launch = [&] {
    check(cuLaunchKernel(kernel, (w + KIRARI_C64_TILE_WIDTH - 1) / KIRARI_C64_TILE_WIDTH, (h + 3) / 4, 1, 128,
                         1, 1, 0, stream, slang ? nullptr : args, nullptr));
  };
  // Huit lancements d'un seul noyau sur les mêmes tampons. Le pilote enregistre les temps GPU.
  CUgraph graph;
  CUgraphExec instance;
  check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  for (int i = 0; i < 8; ++i) launch();
  check(cuStreamEndCapture(stream, &graph));
  check(cuGraphInstantiate(&instance, graph, 0));
  for (int i = 0; i < 8; ++i) check(cuGraphLaunch(instance, stream));
  check(cuStreamSynchronize(stream));
  for (int batch : {1, 8}) {
    std::vector<CUevent> start(samples), end(samples);
    for (int i = 0; i < samples; ++i) {
      check(cuEventCreate(&start[i], 0));
      check(cuEventCreate(&end[i], 0));
    }
    for (int i = 0; i < samples; ++i) {
      check(cuEventRecord(start[i], stream));
      if (batch == 1)
        launch();
      else
        check(cuGraphLaunch(instance, stream));
      check(cuEventRecord(end[i], stream));
    }
    check(cuStreamSynchronize(stream));
    for (int i = 0; i < samples; ++i) {
      float ms{};
      check(cuEventElapsedTime(&ms, start[i], end[i]));
      std::cout << "gpu_us_" << batch << '\t' << ms * 1000 / batch << '\n';
      check(cuEventDestroy(start[i]));
      check(cuEventDestroy(end[i]));
    }
  }
  check(cuMemcpyDtoH(cropped.data(), result, size));
  std::ofstream output(a[5], std::ios::binary);
  output.exceptions(std::ios::badbit | std::ios::failbit);
  output.write(reinterpret_cast<char*>(cropped.data()), size);
  check(cuGraphExecDestroy(instance));
  check(cuGraphDestroy(graph));
  check(cuStreamDestroy(stream));
  for (auto ptr : {result, bias, filt, image}) check(cuMemFree(ptr));
  if (dimensions) check(cuMemFree(dimensions));
  check(cuModuleUnload(module));
  check(cuDevicePrimaryCtxRelease(device));
}

int main(int argc, char** argv) {
  const bool slang = argc == 10 && std::string_view(argv[9]) == "--slang-globals";
  if (argc != 9 && !slang) return 2;
  try {
    run(argv, slang);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
