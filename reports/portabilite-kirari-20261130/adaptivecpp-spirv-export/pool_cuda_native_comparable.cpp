// Banc hôte uniquement : le vrai cubin CUDA RC11 est chargé sans recompilation.
// Même garde, même fixture, même ordre de mesures résidentes que les bras Vulkan.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <cuda.h>

using Bytes = std::vector<std::byte>;
using Clock = std::chrono::steady_clock;
void need(bool x, const char* message) { if (!x) throw std::runtime_error(message); }
void ck(CUresult rc) {
  if (rc != CUDA_SUCCESS) { const char* name = nullptr; cuGetErrorName(rc, &name); throw std::runtime_error(name ? name : "CUDA"); }
}
Bytes read(const std::filesystem::path& path) {
  Bytes data(std::filesystem::file_size(path));
  std::ifstream file(path, std::ios::binary);
  need(bool(file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()))), "lecture");
  return data;
}
struct Context {
  CUdevice device; CUcontext context{};
  explicit Context(CUdevice dev) : device(dev) { ck(cuDevicePrimaryCtxRetain(&context, device)); ck(cuCtxSetCurrent(context)); }
  ~Context() { cuCtxSetCurrent(nullptr); cuDevicePrimaryCtxRelease(device); }
};
struct Module { CUmodule handle{}; explicit Module(const char* path) { ck(cuModuleLoad(&handle, path)); } ~Module() { cuModuleUnload(handle); } };
struct Stream { CUstream handle{}; Stream() { ck(cuStreamCreate(&handle, CU_STREAM_NON_BLOCKING)); } ~Stream() { cuStreamDestroy(handle); } };
struct Buffer { CUdeviceptr ptr{}; explicit Buffer(std::size_t n) { ck(cuMemAlloc(&ptr, n)); } ~Buffer() { cuMemFree(ptr); } };
struct Event { CUevent handle{}; Event() { ck(cuEventCreate(&handle, CU_EVENT_DEFAULT)); } ~Event() { cuEventDestroy(handle); } };

int main(int argc, char** argv) try {
  need(argc == 7 && std::string_view(argv[1]) == "--authorized-owner" && std::string_view(argv[2]) == "cuda",
       "pool_cuda_native --authorized-owner cuda CUBIN FIXTURE RuntimeRef quality|bench");
  const bool bench = std::string_view(argv[6]) == "bench";
  need(bench || std::string_view(argv[6]) == "quality", "phase");
  const std::filesystem::path folder = argv[4];
  const auto shape = read(folder / "shape.u32");
  const auto source = read(folder / "input.f16");
  const auto oracle = read(folder / "pool.ref.f16");
  const auto sycl = read(argv[5]);
  need(shape.size() == 32 && oracle == sycl, "shape/oracle identity");
  std::array<std::uint32_t, 8> dims{}; std::memcpy(dims.data(), shape.data(), 32);
  int width = static_cast<int>(dims[0]), height = static_cast<int>(dims[1]);
  const auto elements = 3U * static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  need(width == 960 && height == 540 && source.size() == 8 * elements && oracle.size() == 2 * elements, "fixture commune exacte");
  ck(cuInit(0)); int count = 0; ck(cuDeviceGetCount(&count));
  need(count == 1, "un GPU exact"); CUdevice device; ck(cuDeviceGet(&device, 0));
  CUuuid uuid{}; ck(cuDeviceGetUuid(&uuid, device));
  constexpr std::array<unsigned char,16> expected{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  need(std::memcmp(uuid.bytes, expected.data(), expected.size()) == 0, "UUID RTX");
  char name[256]{}; ck(cuDeviceGetName(name, sizeof(name), device));
  need(std::string_view(name) == "NVIDIA GeForce RTX 4070 Ti", "GPU name");
  Context context(device); Module module(argv[3]); Stream stream;
  CUfunction function{}; ck(cuModuleGetFunction(&function, module.handle, "_Z11pool_kernelPK6__halfPS_ii"));
  int regs=0,local=0,shared=0,binary=0;
  ck(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, function));
  ck(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function));
  ck(cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function));
  ck(cuFuncGetAttribute(&binary, CU_FUNC_ATTRIBUTE_BINARY_VERSION, function));
  need(regs==20 && local==0 && shared==0 && binary==89, "ressources cubin RC11");
  std::cout << "DEVICE " << name << " UUID exact CUDA native SM89 regs20 local0 shared0\n";
  constexpr std::size_t guard = 64;
  Bytes source_guarded(source.size()+2*guard, std::byte{0xa5});
  std::copy(source.begin(), source.end(), source_guarded.begin()+guard);
  const auto output_bytes = oracle.size()+2*guard;
  Buffer x(source_guarded.size()), y(output_bytes);
  ck(cuMemcpyHtoD(x.ptr, source_guarded.data(), source_guarded.size()));
  ck(cuCtxSynchronize());
  CUdeviceptr sx=x.ptr+guard, sy=y.ptr+guard;
  std::array<void*,4> params{&sx,&sy,&height,&width};
  const auto launch = [&] { ck(cuLaunchKernel(function, static_cast<unsigned>((width+15)/16),
      static_cast<unsigned>((height+15)/16),1,16,16,1,0,stream.handle,params.data(),nullptr)); };
  const auto submit = [&] { launch(); ck(cuStreamSynchronize(stream.handle)); };
  const auto verify = [&] {
    Bytes actual(output_bytes), saved(source_guarded.size());
    ck(cuMemcpyDtoH(actual.data(), y.ptr, output_bytes));
    ck(cuMemcpyDtoH(saved.data(), x.ptr, saved.size()));
    need(saved == source_guarded, "source et canaris");
    need(std::equal(oracle.begin(), oracle.end(), actual.begin()+guard) &&
        std::all_of(actual.begin(), actual.begin()+guard, [](auto a){return a==std::byte{0x7e};}) &&
        std::all_of(actual.end()-guard, actual.end(), [](auto a){return a==std::byte{0x7e};}), "oracle et canaris");
  };
  for (int i=0;i<2;++i) { ck(cuMemsetD8Async(y.ptr,0x7e,output_bytes,stream.handle)); submit(); verify(); }
  std::cout << "PASS quality " << elements << " codes exact x2, both boundaries + source unchanged, UUID RTX\n";
  if (bench) {
    constexpr unsigned reps=32;
    for (int i=0;i<5;++i) submit();
    for (unsigned i=0;i<reps;++i) { const auto start=Clock::now(); submit();
      std::cout << "SERVICE_US " << std::chrono::duration<double,std::micro>(Clock::now()-start).count() << '\n'; }
    std::array<Event,reps> begin,end;
    for (unsigned i=0;i<reps;++i) { ck(cuEventRecord(begin[i].handle,stream.handle)); launch(); ck(cuEventRecord(end[i].handle,stream.handle)); }
    ck(cuStreamSynchronize(stream.handle));
    for (unsigned i=0;i<reps;++i) { float ms=0; ck(cuEventElapsedTime(&ms,begin[i].handle,end[i].handle));
      need(ms>0,"GPU timestamp"); std::cout << "GPU_US " << double(ms)*1000.0 << '\n'; }
    verify(); std::cout << "PASS post-service CPU/SYCL exact and guards\n";
  }
  return 0;
} catch (const std::exception& e) { std::cerr << "REFUS " << e.what() << '\n'; return 1; }
