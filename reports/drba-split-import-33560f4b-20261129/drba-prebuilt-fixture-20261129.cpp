// Identités du planner réel, pour fixtures signées de test uniquement.
#include <NvInferRuntime.h>
#include <NvInferVersion.h>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include "prepare/builder.h"
#include "prepare/drba_split.h"
#include "prepare/model_source.h"
#include "prepare/sha256.h"
#include "kernels/spec/drba_fused.h"

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  namespace fs = std::filesystem;
  using namespace kirari;
  const fs::path path(argv[1]);
  std::ifstream file(path);
  const std::string contents{std::istreambuf_iterator<char>(file), {}};
  const auto m = prepare::parse_drba_manifest(contents);
  if (!m) return 3;
  int runtime = 0, driver = 0;
  cudaDeviceProp props{};
  if (cudaRuntimeGetVersion(&runtime) != cudaSuccess || cudaDriverGetVersion(&driver) != cudaSuccess ||
      cudaGetDeviceProperties(&props, 0) != cudaSuccess) return 4;
  auto trt = prepare::decode_infer_lib_version(getInferLibVersion());
  trt.headers_build = NV_TENSORRT_BUILD;
  trt.cuda_runtime = runtime;
  trt.cuda_driver = driver;
  gpu::DeviceUuid uuid{};
  for (std::size_t i = 0; i < uuid.size(); ++i) uuid[i] = static_cast<std::uint8_t>(props.uuid.bytes[i]);
  const auto hash = prepare::sha256_file_known(argv[3]);
  if (!hash) return 5;
  prepare::TrtexecConfig config{.trtexec = argv[3], .cache_dir = argv[2], .runtime = trt,
      .device = {.name = props.name, .sm_major = props.major, .sm_minor = props.minor, .uuid = uuid},
      .cuda_device = 0, .trtexec_sha256 = *hash, .prebuilt_builder_sha256 = *hash,
      .prebuilt_runtime_build = getInferLibBuildVersion()};
  for (std::size_t i = 0; i < m->pieces.size(); ++i) {
    config.hwc8_io = i + 1 == m->pieces.size() && std::string_view(argv[4]) == "hwc8";
    const auto onnx = path.parent_path() / m->pieces[i];
    const auto digest = prepare::sha256_file_known(onnx);
    if (!digest) return 6;
    const gpu::ModelSpec piece{.id = onnx.stem().string(), .onnx_path = onnx, .sha256 = *digest,
                              .precision = gpu::TensorType::F16};
    const auto source = prepare::read_model(piece, config.input_name);
    if (!source) { std::cerr << source.error().detail; return 7; }
    gpu::Shape input{.dims = {3, 3, m->height / m->plan.tail, m->width / m->plan.tail}};
    if (i) {
      const auto x = kernels::drba_fused_x(m->plan, static_cast<int>(i) - 1, m->height, m->width);
      input = {.dims = {1, x.channels, x.height, x.width}};
    }
    const auto plan = prepare::plan_build(config, piece, *source, {input, input, input});
    if (!plan) { std::cerr << plan.error().detail; return 8; }
    std::cout << piece.id << '\t' << plan->engine_file << '\t' << plan->prebuilt_file << '\t'
              << fs::is_regular_file(plan->engine) << '\n';
  }
}
