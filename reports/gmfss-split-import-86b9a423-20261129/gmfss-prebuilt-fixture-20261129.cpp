// Local test identities calculated by the actual Kirari planner; no production provenance claim.
#include <NvInferRuntime.h>
#include <NvInferVersion.h>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include "prepare/builder.h"
#include "prepare/gmfss_fused.h"
#include "prepare/gmfss_pair_split.h"
#include "prepare/model_source.h"
#include "prepare/sha256.h"

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  namespace fs = std::filesystem;
  using namespace kirari;
  const fs::path manifest_path(argv[1]);
  std::ifstream file(manifest_path);
  const std::string contents{std::istreambuf_iterator<char>(file), {}};
  const bool pair = std::string_view(argv[4]) == "pair";
  int h = 0, w = 0;
  std::vector<std::string> pieces, digests;
  if (pair) {
    auto m = prepare::parse_gmfss_pair_manifest(contents);
    if (!m) { std::cerr << m.error().detail; return 3; }
    h = m->height; w = m->width; pieces = m->pieces; digests = m->digests;
  } else {
    auto m = prepare::parse_gmfss_manifest(contents);
    if (!m) { std::cerr << m.error().detail; return 3; }
    h = m->height; w = m->width; pieces = m->pieces; digests = m->digests;
  }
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
  const gpu::Shape input = pair ? gpu::Shape{.dims = {1, 6, 2*h, 2*w}} : gpu::Shape{.dims = {1, 3, h, w}};
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const auto onnx = manifest_path.parent_path() / pieces[i];
    const auto digest = prepare::sha256_file_known(onnx);
    if (!digest || *digest != digests[i]) return 6;
    const gpu::ModelSpec piece{.id = onnx.stem().string(), .onnx_path = onnx, .sha256 = *digest,
                              .precision = gpu::TensorType::F16, .tuned = !pair && i != 0};
    const auto source = prepare::read_model(piece, config.input_name);
    if (!source) { std::cerr << source.error().detail; return 7; }
    const auto plan = prepare::plan_build(config, piece, *source, {input, input, input});
    if (!plan) { std::cerr << plan.error().detail; return 8; }
    std::cout << piece.id << '\t' << plan->engine_file << '\t' << plan->prebuilt_file << '\t'
              << fs::is_regular_file(plan->engine) << '\n';
  }
}
