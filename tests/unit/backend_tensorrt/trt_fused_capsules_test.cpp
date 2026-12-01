// Qualification de l'infrastructure B1, avant sa migration dans FusedGraphs : deux occurrences
// capturées du MÊME plan, un contexte direct et une vraie copie CUDA dans le graphe.
#include <NvInferRuntime.h>
#include <algorithm>
#include <array>
#include <filesystem>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_fixture.h"
#include "core/utf8_path.h"
#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/trt_engine.h"
#include "prepare/sha256.h"

namespace kirari::test {
namespace {

using gpu::cuda::CapturedCalls;
using gpu::cuda::CaptureMode;
using gpu::cuda::TrtCapturedCall;
using Calls = CapturedCalls<TrtCapturedCall>;
using Result = std::expected<void, Refusal>;

struct Logger final : nvinfer1::ILogger {
  void log(Severity /*level*/, const char* /*message*/) noexcept override {}
};

struct Stream {
  cudaStream_t value = nullptr;
  Stream() { REQUIRE(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking) == cudaSuccess); }
  ~Stream() {
    if (value) {
      static_cast<void>(cudaStreamSynchronize(value));
      static_cast<void>(cudaStreamDestroy(value));
    }
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
};

// Le test ne laisse jamais l'exec survivre à ses occurrences ni celles-ci au flux d'essai.
struct Lease {
  cudaStream_t stream;
  cudaGraphExec_t exec = nullptr;
  Calls calls;
  explicit Lease(cudaStream_t owner) : stream(owner) {}
  ~Lease() { static_cast<void>(release()); }
  cudaError_t release() noexcept {
    const auto done = cudaStreamSynchronize(stream);
    const auto destroyed = exec ? cudaGraphExecDestroy(exec) : cudaSuccess;
    exec = nullptr;
    if (done == cudaSuccess) calls.release_after_completion();
    return done == cudaSuccess ? destroyed : done;
  }
};

struct Device {
  void* data = nullptr;
  Device() = default;
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() {
    if (data) static_cast<void>(cudaFree(data));
  }
  void allocate(std::size_t bytes) { REQUIRE(cudaMalloc(&data, bytes) == cudaSuccess); }
  gpu::Tensor tensor(const gpu::Shape& shape) const {
    return {.type = gpu::TensorType::F16, .shape = shape, .handle = reinterpret_cast<std::uintptr_t>(data)};
  }
};

struct Sample {
  Device in, out;
  std::vector<std::uint16_t> host, expected;
};

std::vector<std::uint16_t> read(const Device& device, std::size_t bytes, cudaStream_t stream) {
  std::vector<std::uint16_t> result(bytes / sizeof(std::uint16_t));
  REQUIRE(cudaMemcpyAsync(result.data(), device.data, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  return result;
}

}  // namespace

TEST_CASE("TensorRT B1 : deux occurrences capturées, direct indépendant et huit résidents partagés",
          "[.trt_fused_capsules][backend_tensorrt][cuda]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  const std::filesystem::path model(KIRARI_SPAN_MODEL);
  if (!std::filesystem::is_regular_file(model)) SKIP("modèle SPAN de référence absent");
  const bool dynamic = GENERATE(false, true);
  CAPTURE(dynamic);
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  const gpu::Shape shape{.dims = {1, 3, 64, 96}};
  const gpu::ShapeSet profile{.min = dynamic ? gpu::Shape{.dims = {1, 3, 48, 64}} : shape,
                              .opt = shape,
                              .max = dynamic ? gpu::Shape{.dims = {1, 3, 96, 128}} : shape};
  const auto sha = prepare::sha256_file(model);
  REQUIRE(sha);
  gpu::Progress progress;
  const auto artifact = loaded.backend->build(
      {.id = core::to_utf8(model.stem()), .onnx_path = model, .sha256 = *sha}, profile, progress);
  REQUIRE(artifact);
  Logger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
  REQUIRE(runtime);
  Stream stream;
  const auto arena = std::make_shared<gpu::cuda::SharedActivations>();
  std::array<Sample, 7> samples;
  Device copy_a;
  // L'ordre des propriétaires est aussi valable en cas de REQUIRE en échec : lease → plans → buffers → flux.
  auto motor = gpu::cuda::TrtEngine::load(*runtime, artifact->path, arena);
  auto oracle = gpu::cuda::TrtEngine::load(*runtime, artifact->path);
  REQUIRE(motor);
  REQUIRE(oracle);
  REQUIRE((*motor)->input_pitch(0) == 0);
  REQUIRE((*motor)->output_pitch(0) == 0);
  REQUIRE((*motor)->input_shape(0) == shape);
  const auto out_shape = (*motor)->output_shape(0);
  const auto in_bytes = static_cast<std::size_t>(gpu::dense_tensor_bytes(gpu::TensorType::F16, shape));
  const auto out_bytes = static_cast<std::size_t>(gpu::dense_tensor_bytes(gpu::TensorType::F16, out_shape));
  REQUIRE(in_bytes > 0);
  REQUIRE(out_bytes > 0);
  copy_a.allocate(out_bytes);
  const auto upload = [&](std::size_t index, std::size_t phase) {
    auto& sample = samples[index];
    for (std::size_t j = 0; j < sample.host.size(); ++j) {
      const float value = 0.1F + 0.7F * static_cast<float>((j * 7 + index * 37 + phase * 41) % 257) / 257.F;
      sample.host[j] = kernels::ref::float_to_half(value);
    }
    REQUIRE(cudaMemcpyAsync(sample.in.data, sample.host.data(), in_bytes, cudaMemcpyHostToDevice,
                            stream.value) == cudaSuccess);
    const std::array input{sample.in.tensor(shape)}, output{sample.out.tensor(out_shape)};
    REQUIRE((*oracle)->enqueue(stream.value, {}, input, output));
    sample.expected = read(sample.out, out_bytes, stream.value);
  };
  for (std::size_t i = 0; i < samples.size(); ++i) {
    samples[i].in.allocate(in_bytes);
    samples[i].out.allocate(out_bytes);
    samples[i].host.resize(in_bytes / sizeof(std::uint16_t));
    upload(i, 0);
  }
  REQUIRE(samples[0].expected != samples[1].expected);

  const auto call = [&](Calls::Dispatch& dispatch, std::size_t index) {
    const std::array input{samples[index].in.tensor(shape)}, output{samples[index].out.tensor(out_shape)};
    return (*motor)->dispatch_call(dispatch, stream.value, arena, input, output);
  };
  const auto chain = [&](Calls::Dispatch& dispatch) -> Result {
    if (auto ok = call(dispatch, 0); !ok) return ok;
    const auto copied =
        cudaMemcpyAsync(copy_a.data, samples[0].out.data, out_bytes, cudaMemcpyDeviceToDevice, stream.value);
    if (copied != cudaSuccess) return dispatch.fail(gpu::cuda::cuda_refusal(copied, "copie A capturée"));
    if (auto ok = call(dispatch, 1); !ok) return ok;
    return dispatch.finish();
  };
  const auto poison = [&] {
    for (std::size_t i = 0; i < 3; ++i)
      REQUIRE(cudaMemsetAsync(samples[i].out.data, 0xa5, out_bytes, stream.value) == cudaSuccess);
    REQUIRE(cudaMemsetAsync(copy_a.data, 0xa5, out_bytes, stream.value) == cudaSuccess);
  };
  const auto compare = [&] {
    CHECK(read(samples[0].out, out_bytes, stream.value) == samples[0].expected);
    CHECK(read(samples[1].out, out_bytes, stream.value) == samples[1].expected);
    CHECK(read(copy_a, out_bytes, stream.value) == samples[0].expected);
  };

  Lease lease(stream.value);
  poison();
  auto first = lease.calls.dispatch(CaptureMode::Warm);
  REQUIRE(chain(first));
  REQUIRE(first.denied());
  CHECK(first.denied()->kind == gpu::cuda::CaptureDeny::ColdDirect);
  CHECK((*motor)->captured_resident() == 0);
  compare();  // premier vrai calcul direct, aucune occurrence exécutée deux fois
  REQUIRE(lease.release() == cudaSuccess);

  auto warm = lease.calls.dispatch(CaptureMode::Warm);
  poison();
  REQUIRE(chain(warm));
  REQUIRE_FALSE(warm.denied());
  CHECK((*motor)->captured_resident() == 2);
  CHECK(lease.calls.size() == 2);
  compare();  // preuve de fin du warm (la dernière lecture a synchronisé le flux)
  REQUIRE(lease.calls.arm_after_warm());
  auto capture = lease.calls.dispatch(CaptureMode::Capture);
  cudaGraph_t graph = nullptr;
  REQUIRE(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
  const auto queued = chain(capture);
  const auto ended = cudaStreamEndCapture(stream.value, &graph);  // ne pas REQUIRE avant EndCapture
  const auto instantiated = ended == cudaSuccess && queued && graph
                                ? cudaGraphInstantiate(&lease.exec, graph, 0)
                                : cudaErrorInvalidValue;
  if (graph) CHECK(cudaGraphDestroy(graph) == cudaSuccess);
  REQUIRE(queued);
  REQUIRE(ended == cudaSuccess);
  REQUIRE(instantiated == cudaSuccess);
  REQUIRE(lease.exec != nullptr);

  for (std::size_t phase = 1; phase <= 3; ++phase) {
    for (std::size_t i = 0; i < 3; ++i) upload(i, phase);
    poison();
    auto direct = lease.calls.dispatch(CaptureMode::Direct);
    REQUIRE(call(direct, 2));  // même ICudaEngine, autre contexte, E/S C
    REQUIRE(direct.finish());
    REQUIRE(cudaGraphLaunch(lease.exec, stream.value) == cudaSuccess);
    compare();
    CHECK(read(samples[2].out, out_bytes, stream.value) == samples[2].expected);
  }

  // Les deux occurrences capturées prennent vraiment deux places ; six graphes ordinaires peuvent
  // encore chauffer. Un septième est refusé AVANT création : pas de neuvième contexte physique.
  for (std::size_t i = 0; i < samples.size(); ++i) {
    const std::array input{samples[i].in.tensor(shape)}, output{samples[i].out.tensor(out_shape)};
    REQUIRE((*motor)->enqueue(stream.value, arena, input, output));
    CHECK(read(samples[i].out, out_bytes, stream.value) == samples[i].expected);
    CHECK((*motor)->captured_resident() == std::min<std::size_t>(i + 3, 8));
  }
  CHECK((*motor)->graph_counters().preparation_failures == 1);
  poison();
  REQUIRE(cudaGraphLaunch(lease.exec, stream.value) ==
          cudaSuccess);  // refus ailleurs, exec B toujours valable
  compare();
  REQUIRE(lease.release() == cudaSuccess);
  CHECK((*motor)->captured_resident() == 6);
  REQUIRE((*motor)->finish_trial(stream.value).clean());
  CHECK((*motor)->captured_resident() == 0);

  // Le même objet arène peut changer d'adresse/génération malgré ses refs. Un warm ancien ne peut
  // plus devenir un graphe. Le flux est terminé avant le reserve (frontière d'un essai).
  auto direct_again = lease.calls.dispatch(CaptureMode::Direct);
  REQUIRE(chain(direct_again));
  auto old = lease.calls.dispatch(CaptureMode::Warm);
  REQUIRE(chain(old));
  REQUIRE_FALSE(old.denied());
  REQUIRE(cudaStreamSynchronize(stream.value) == cudaSuccess);
  const auto before = arena->generation();
  REQUIRE(arena->reserve(arena->bytes() + 256));
  REQUIRE(arena->generation() != before);
  CHECK_FALSE(lease.calls.arm_after_warm());
  REQUIRE(lease.release() == cudaSuccess);
  CHECK((*motor)->captured_resident() == 0);
  REQUIRE((*motor)->finish_trial(stream.value).clean());
}

}  // namespace kirari::test
