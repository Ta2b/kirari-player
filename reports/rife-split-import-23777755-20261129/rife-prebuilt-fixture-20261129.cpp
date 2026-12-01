// Test local uniquement : calcul des identités par le planner réel, pas une preuve de provenance historique.
#include <NvInferRuntime.h>
#include <NvInferVersion.h>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include "prepare/builder.h"
#include "prepare/model_source.h"
#include "prepare/rife_split.h"
#include "prepare/sha256.h"

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  namespace fs = std::filesystem;
  using namespace kirari;
  const auto derived = prepare::derive_rife_fused(argv[1], "/tmp/rife-fixture-derived-20261129", 384, 640,
                                                 prepare::RifeFusedOutput::Motion);
  if (!derived) { std::cerr << derived.error().detail; return 3; }
  const fs::path manifest_path = *derived;
  std::ifstream file(manifest_path);
  const std::string contents{std::istreambuf_iterator<char>(file), {}};
  const auto manifest = prepare::parse_manifest(contents);
  if (!manifest) { std::cerr << manifest.error().detail; return 3; }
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
  const auto builder_sha = prepare::sha256_file_known(argv[3]);
  if (!builder_sha) return 5;
  prepare::TrtexecConfig config{.trtexec = argv[3], .cache_dir = argv[2], .runtime = trt,
      .device = {.name = props.name, .sm_major = props.major, .sm_minor = props.minor, .uuid = uuid},
      .cuda_device = 0, .trtexec_sha256 = *builder_sha, .prebuilt_builder_sha256 = *builder_sha,
      .prebuilt_runtime_build = getInferLibBuildVersion()};
  const auto h = manifest->height, w = manifest->width;
  for (std::size_t i = 0; i < manifest->pieces.size(); ++i) {
    const auto onnx = manifest_path.parent_path() / manifest->pieces[i];
    const auto digest = prepare::sha256_file_known(onnx);
    if (!digest) return 6;
    const gpu::ModelSpec piece{.id = onnx.stem().string(), .onnx_path = onnx, .sha256 = *digest};
    const auto source = prepare::read_model(piece, config.input_name);
    if (!source) { std::cerr << source.error().detail; return 7; }
    gpu::Shape input{.dims = {1, 3, h, w}};
    if (i > 0) {
      const auto x = kernels::rife_fused_x(manifest->plan, static_cast<int>(i) - 1, h, w);
      input = {.dims = {1, x.channels, x.height, x.width}};
    }
    config.hwc8_io = i > 0 && std::string_view(argv[4]) == "hwc8";
    const auto plan = prepare::plan_build(config, piece, *source, {input, input, input});
    if (!plan) { std::cerr << plan.error().detail; return 8; }
    std::cout << piece.id << '\t' << plan->engine_file << '\t' << plan->prebuilt_file << '\t'
              << fs::is_regular_file(plan->engine) << '\n';
  }
}
