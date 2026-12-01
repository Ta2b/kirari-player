// Qualification du registre réel B2, indépendant des heuristiques de RIFE/DRBA/TFix.
#include <NvInferRuntime.h>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "core/utf8_path.h"
#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/fused_captured_graphs.h"
#include "gpu/cuda/backend/trt_engine.h"
#include "prepare/sha256.h"

namespace kirari::test {
namespace {

using Graphs = gpu::cuda::FusedCapturedGraphs;
using Motor = gpu::cuda::TrtEngine;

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
};

struct Device {
  void* data = nullptr;
  ~Device() {
    if (data) static_cast<void>(cudaFree(data));
  }
  void allocate(std::size_t bytes) { REQUIRE(cudaMalloc(&data, bytes) == cudaSuccess); }
  gpu::Tensor tensor(const gpu::Shape& shape) const {
    return {.shape = shape, .handle = reinterpret_cast<std::uintptr_t>(data)};
  }
};

struct Sample {
  Device in, out;
  std::vector<std::uint16_t> expected;
};

std::vector<std::uint16_t> read(const Device& from, std::size_t bytes, cudaStream_t stream) {
  std::vector<std::uint16_t> result(bytes / 2);
  REQUIRE(cudaMemcpyAsync(result.data(), from.data, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  return result;
}

// Retenir réellement le flux avant une marque, sans appel CUDA du callback. Le délai autonome évite
// un blocage du test si une API de pilote attendait le callback côté hôte. Le destructeur n'abandonne
// jamais l'objet du callback avant que le flux ait fini.
struct Gate {
  cudaStream_t stream;
  std::atomic<bool> open = false, timed_out = false;
  bool armed = false;
  explicit Gate(cudaStream_t s, bool immediately = true) : stream(s) {
    if (immediately) arm();
  }
  void arm() {
    REQUIRE(cudaLaunchHostFunc(stream, &wait, this) == cudaSuccess);
    armed = true;
  }
  ~Gate() {
    open = true;
    if (armed) static_cast<void>(cudaStreamSynchronize(stream));
  }
  static void CUDART_CB wait(void* userdata) {
    auto& gate = *static_cast<Gate*>(userdata);
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!gate.open && std::chrono::steady_clock::now() < limit)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!gate.open) gate.timed_out = true;
  }
};

}  // namespace

TEST_CASE("Graphes composés : warm différé, retrait physique, saturation ciblée, natif et divergence",
          "[.fused_capture_registry][backend_tensorrt][cuda]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  const std::filesystem::path model(KIRARI_SPAN_MODEL);
  if (!std::filesystem::is_regular_file(model)) SKIP("modèle SPAN de référence absent");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  const gpu::Shape shape{.dims = {1, 3, 64, 96}};
  const auto sha = prepare::sha256_file(model);
  REQUIRE(sha);
  gpu::Progress progress;
  const auto artifact =
      loaded.backend->build({.id = core::to_utf8(model.stem()), .onnx_path = model, .sha256 = *sha},
                            {.min = shape, .opt = shape, .max = shape}, progress);
  REQUIRE(artifact);
  Logger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
  REQUIRE(runtime);
  Stream stream;
  const auto arena = std::make_shared<gpu::cuda::SharedActivations>();
  std::array<Sample, 9> samples;
  auto motor = Motor::load(*runtime, artifact->path, arena);
  auto reference = Motor::load(*runtime, artifact->path);
  REQUIRE(motor);
  REQUIRE(reference);
  REQUIRE((*motor)->input_pitch(0) == 0);
  REQUIRE((*motor)->output_pitch(0) == 0);
  const auto out_shape = (*motor)->output_shape(0);
  const auto in_bytes = static_cast<std::size_t>(gpu::dense_tensor_bytes(gpu::TensorType::F16, shape));
  const auto out_bytes = static_cast<std::size_t>(gpu::dense_tensor_bytes(gpu::TensorType::F16, out_shape));
  for (std::size_t i = 0; i < samples.size(); ++i) {
    auto& sample = samples[i];
    sample.in.allocate(in_bytes);
    sample.out.allocate(out_bytes);
    std::vector<std::uint16_t> input(in_bytes / 2);
    for (std::size_t j = 0; j < input.size(); ++j)
      input[j] =
          kernels::ref::float_to_half(0.1F + 0.8F * static_cast<float>((j * 7 + i * 37) % 257) / 257.F);
    REQUIRE(cudaMemcpyAsync(sample.in.data, input.data(), in_bytes, cudaMemcpyHostToDevice, stream.value) ==
            cudaSuccess);
    const std::array in{sample.in.tensor(shape)}, out{sample.out.tensor(out_shape)};
    REQUIRE((*reference)->enqueue(stream.value, {}, in, out));
    sample.expected = read(sample.out, out_bytes, stream.value);
  }
  REQUIRE(samples[0].expected != samples[1].expected);
  const auto key = [&](std::size_t i) {
    return Graphs::Key{
        .values = {samples[i].in.tensor(shape).handle, samples[i].out.tensor(out_shape).handle}};
  };
  const auto call = [&](Graphs::Dispatch& dispatch, std::size_t i) {
    const std::array in{samples[i].in.tensor(shape)}, out{samples[i].out.tensor(out_shape)};
    return (*motor)->dispatch_call(dispatch, stream.value, arena, in, out);
  };
  Graphs graphs(64, "test du registre composé");
  const auto launch = [&](std::size_t logical, std::size_t actual) {
    return graphs.launch(stream.value, arena, key(logical),
                         [&](Graphs::Dispatch& dispatch) { return call(dispatch, actual); });
  };
  const auto checked = [&](std::size_t i) {
    REQUIRE(cudaMemsetAsync(samples[i].out.data, 0xa5, out_bytes, stream.value) == cudaSuccess);
    REQUIRE(launch(i, i));
    REQUIRE(read(samples[i].out, out_bytes, stream.value) == samples[i].expected);
  };

  checked(0);  // seul calcul direct initial
  CHECK((*motor)->captured_resident() == 0);
  {
    Gate gate(stream.value, false);
    REQUIRE(graphs.launch(stream.value, arena, key(0), [&](Graphs::Dispatch& dispatch) {
      auto ok = call(dispatch, 0);
      if (ok && dispatch.mode() == gpu::cuda::CaptureMode::Warm) gate.arm();
      return ok;
    }));  // le gate après l'enqueue warm, avant sa marque (aucun cudaMalloc bloqué derrière lui)
    CHECK((*motor)->captured_resident() == 1);
    REQUIRE(launch(0, 0));  // marque NotReady : direct utile, conserve la capsule
    CHECK(graphs.counters().captures == 0);
    CHECK(graphs.counters().capture_failures == 0);
    CHECK((*motor)->captured_resident() == 1);
    CHECK_FALSE(gate.timed_out.load());
    gate.open = true;
  }
  checked(0);  // capture réelle
  checked(0);  // hit réel
  REQUIRE(graphs.counters().captures == 1);
  REQUIRE(graphs.counters().replays == 1);

  // Une divergence d'occurrence n'exécute pas partiellement le graphe : le calcul B direct gagne.
  checked(1);
  REQUIRE(cudaMemsetAsync(samples[2].out.data, 0xa5, out_bytes, stream.value) == cudaSuccess);
  const auto before_bad = graphs.counters();
  REQUIRE(launch(1, 2));
  CHECK(read(samples[2].out, out_bytes, stream.value) == samples[2].expected);
  CHECK(graphs.counters().capture_failures == before_bad.capture_failures + 1);
  CHECK(graphs.counters().captures == before_bad.captures);

  for (std::size_t i = 1; i < 8; ++i)
    for (int pass = 0; pass < 3; ++pass) checked(i);
  REQUIRE((*motor)->captured_resident() == 8);
  REQUIRE(graphs.counters().captures == 8);

  // Vieillir les anciennes clés, en gardant un vrai hit actif. Seule une détentrice ancienne du
  // moteur saturé peut être retirée ; les huit places physiques ne sont jamais dépassées.
  for (int i = 0; i < 70; ++i) REQUIRE(launch(0, 0));
  REQUIRE(cudaStreamSynchronize(stream.value) == cudaSuccess);
  const auto before_saturation = graphs.counters();
  checked(8);
  CHECK(graphs.counters().preparation_failures == before_saturation.preparation_failures + 1);
  CHECK((*motor)->captured_resident() <= 8);
  for (int i = 0; i < 32 && graphs.counters().captures == before_saturation.captures; ++i) {
    checked(8);
    CHECK((*motor)->captured_resident() <= 8);
  }
  REQUIRE(graphs.counters().captures == before_saturation.captures + 1);
  const auto before_hits = graphs.counters();
  checked(0);
  checked(8);
  CHECK(graphs.counters().replays == before_hits.replays + 2);
  REQUIRE((*motor)->captured_resident() == 8);

  {
    Gate gate(stream.value);
    REQUIRE(launch(0, 0));
    REQUIRE(graphs.clear());  // invalidées mais toutes les marques sont derrière le gate
    CHECK((*motor)->captured_resident() == 8);
    REQUIRE(launch(0, 0));  // même index logique encore en retrait : jamais de neuvième contexte
    CHECK((*motor)->captured_resident() == 8);
    CHECK_FALSE(gate.timed_out.load());
    gate.open = true;
  }
  REQUIRE(graphs.clear_and_drain(stream.value));
  CHECK((*motor)->captured_resident() == 0);
  REQUIRE((*motor)->finish_trial(stream.value).clean());
  REQUIRE(arena->reserve(arena->bytes() + 256));
  for (int pass = 0; pass < 4; ++pass) checked(0);
  REQUIRE(graphs.clear_and_drain(stream.value));
  CHECK((*motor)->captured_resident() == 0);

  // Même registre utilisé par une variante native, sans aucune occurrence TRT.
  Graphs native(4, "test registre natif");
  const auto native_call = [&] {
    return native.launch(stream.value, arena, {}, [&](Graphs::Dispatch&) {
      return gpu::cuda::cuda_check(cudaMemsetAsync(samples[0].out.data, 0, out_bytes, stream.value), "natif");
    });
  };
  for (int pass = 0; pass < 3; ++pass) {
    REQUIRE(native_call());
    REQUIRE(cudaStreamSynchronize(stream.value) == cudaSuccess);
  }
  CHECK(native.counters().captures == 1);
  CHECK(native.counters().replays == 1);
  CHECK((*motor)->captured_resident() == 0);
  native.force_direct();
  REQUIRE(native_call());
  REQUIRE(native.clear_and_drain(stream.value));
  REQUIRE(native_call());
  CHECK(native.counters().forced_direct == 2);
  CHECK(native.counters().captures == 0);
  REQUIRE(native.clear_and_drain(stream.value));
  REQUIRE((*motor)->finish_trial(stream.value).clean());
}

}  // namespace kirari::test
