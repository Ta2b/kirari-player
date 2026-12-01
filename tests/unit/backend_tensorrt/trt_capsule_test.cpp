// Qualification matérielle du cache ordinaire de TrtEngine. Les compteurs sont internes, sans nouvel ABI.
#include <NvInferRuntime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_fixture.h"
#include "core/utf8_path.h"
#include "gpu/cuda/backend/gmfss_trial.h"
#include "gpu/cuda/backend/trt_engine.h"
#include "kernels/ref/half.h"
#include "prepare/sha256.h"

namespace kirari::test {
namespace {

struct Logger final : nvinfer1::ILogger {
  void log(Severity /*level*/, const char* /*message*/) noexcept override {}
};

struct Stream {
  cudaStream_t value = nullptr;
  explicit Stream(int priority) {
    REQUIRE(cudaStreamCreateWithPriority(&value, cudaStreamNonBlocking, priority) == cudaSuccess);
  }
  ~Stream() {
    if (value != nullptr) {
      static_cast<void>(cudaStreamSynchronize(value));
      static_cast<void>(cudaStreamDestroy(value));
    }
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
};

// Le moteur de référence survit au flux temporaire ; même un REQUIRE en échec doit vider ses captures
// avant le destructeur du Stream. La sortie normale teste explicitement le résultat du drain.
struct TrialStream {
  Stream stream;
  gpu::cuda::TrtEngine& motor;
  bool finished = false;
  TrialStream(int priority, gpu::cuda::TrtEngine& engine) : stream(priority), motor(engine) {}
  ~TrialStream() {
    if (!finished) static_cast<void>(motor.finish_trial(stream.value));
  }
  void finish() {
    const auto status = motor.finish_trial(stream.value);
    finished = true;
    REQUIRE(status.error == cudaSuccess);
    REQUIRE_FALSE(status.lost);
    REQUIRE_FALSE(status.unproven);
    REQUIRE(motor.trial_clean());
  }
};

struct Device {
  void* data = nullptr;
  ~Device() {
    if (data != nullptr) static_cast<void>(cudaFree(data));
  }
  Device() = default;
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void allocate(std::size_t bytes) { REQUIRE(cudaMalloc(&data, bytes) == cudaSuccess); }
  gpu::Tensor tensor(const gpu::Shape& shape) const {
    return {.type = gpu::TensorType::F16, .shape = shape, .handle = reinterpret_cast<std::uintptr_t>(data)};
  }
};

struct Slot {
  Device in, out;
  std::vector<std::uint16_t> input, expected;
};

std::vector<std::uint16_t> read(const Device& dev, std::size_t bytes, cudaStream_t stream) {
  std::vector<std::uint16_t> result(bytes / sizeof(std::uint16_t));
  REQUIRE(cudaMemcpyAsync(result.data(), dev.data, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  return result;
}

}  // namespace

TEST_CASE("TensorRT : refus de drain local ou fin GPU non prouvée, sans perdre le DeviceLost initial",
          "[backend_tensorrt][cpu]") {
  using Motor = gpu::cuda::TrtEngine;
  const Motor::TrialFinish local{.error = cudaErrorInvalidResourceHandle,
                                 .recovery_error = cudaErrorInvalidValue};
  const auto local_refusal = Motor::trial_refusal(local, "essai");
  CHECK(local_refusal.code == RefusalCode::VendorCallFailed);  // fin prouvée par un repli ultérieur
  CHECK(local_refusal.detail.find(cudaGetErrorName(local.error)) != std::string::npos);
  CHECK(local_refusal.detail.find(cudaGetErrorName(local.recovery_error)) != std::string::npos);
  auto unproven = local;
  unproven.unproven = true;
  const auto fatal = Motor::trial_refusal(unproven, "essai");
  CHECK(fatal.code == RefusalCode::DeviceLost);  // arène/backend partagés interdits, même codes non collants
  CHECK(fatal.detail.find("non prouvée") != std::string::npos);
  CHECK(fatal.detail.find(cudaGetErrorName(local.error)) != std::string::npos);
  CHECK(fatal.detail.find(cudaGetErrorName(local.recovery_error)) != std::string::npos);
  auto sticky = local;
  sticky.lost = true;
  sticky.recovery_error = cudaErrorIllegalAddress;
  CHECK(Motor::trial_refusal(sticky, "essai").code == RefusalCode::DeviceLost);

  using Outcome = std::expected<std::vector<std::string>, Refusal>;
  using Drain = std::expected<void, Refusal>;
  const auto preserved = gpu::cuda::gmfss_trial::finish_outcome(
      Outcome(std::unexpected(Refusal{RefusalCode::DeviceLost, "perte calcul"})),
      Drain(std::unexpected(local_refusal)));
  REQUIRE_FALSE(preserved);
  CHECK(preserved.error().code == RefusalCode::DeviceLost);
  CHECK(preserved.error().detail.find("perte calcul") != std::string::npos);
  CHECK(preserved.error().detail.find(local_refusal.detail) != std::string::npos);
  const auto upgraded = gpu::cuda::gmfss_trial::finish_outcome(
      Outcome(std::unexpected(Refusal{RefusalCode::VendorCallFailed, "candidat refusé"})),
      Drain(std::unexpected(fatal)));
  REQUIRE_FALSE(upgraded);
  CHECK(upgraded.error().code == RefusalCode::DeviceLost);
  CHECK(upgraded.error().detail.find("candidat refusé") != std::string::npos);
  CHECK(upgraded.error().detail.find(fatal.detail) != std::string::npos);
}

TEST_CASE("TensorRT ordinaire : capsules immuables, deux arènes, saturation et génération",
          "[.trt_capsules][backend_tensorrt][cuda]") {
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
  // Les flux et les buffers vivent plus longtemps que les moteurs, même en cas de REQUIRE refusé.
  int least = 0, greatest = 0;
  REQUIRE(cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess);
  Stream first(least), second(greatest);
  const auto zone1 = std::make_shared<gpu::cuda::SharedActivations>();
  const auto zone2 = std::make_shared<gpu::cuda::SharedActivations>();
  std::array<Slot, 9> slots;
  auto engine = gpu::cuda::TrtEngine::load(*runtime, artifact->path, zone1);
  REQUIRE(engine);
  REQUIRE(zone2->reserve((*engine)->activation_bytes()));  // aucune allocation au changement de flux
  // Même plan, autre contexte, workspace propre, jamais de graphes : oracle d'ordonnancement exact.
  auto direct = gpu::cuda::TrtEngine::load(*runtime, artifact->path);
  REQUIRE(direct);
  REQUIRE((*engine)->input_shape(0) == shape);
  REQUIRE((*engine)->input_pitch(0) == 0);
  REQUIRE((*engine)->output_pitch(0) == 0);
  const gpu::Shape out_shape = (*engine)->output_shape(0);
  const auto in_bytes = static_cast<std::size_t>(gpu::dense_tensor_bytes(gpu::TensorType::F16, shape));
  const auto out_bytes = static_cast<std::size_t>(gpu::dense_tensor_bytes(gpu::TensorType::F16, out_shape));
  REQUIRE(in_bytes > 0);
  REQUIRE(out_bytes > 0);
  for (std::size_t i = 0; i < slots.size(); ++i) {
    Slot& slot = slots[i];
    slot.in.allocate(in_bytes);
    slot.out.allocate(out_bytes);
    slot.input.resize(in_bytes / sizeof(std::uint16_t));
    for (std::size_t j = 0; j < slot.input.size(); ++j) {
      const float value = 0.1F + 0.7F * static_cast<float>((j * 7 + i * 39) % 257) / 257.F;
      slot.input[j] = kernels::ref::float_to_half(value);
    }
    REQUIRE(cudaMemcpyAsync(slot.in.data, slot.input.data(), in_bytes, cudaMemcpyHostToDevice, first.value) ==
            cudaSuccess);
    const std::array inputs{slot.in.tensor(shape)};
    const std::array outputs{slot.out.tensor(out_shape)};
    REQUIRE((*direct)->enqueue(first.value, {}, inputs, outputs));
    slot.expected = read(slot.out, out_bytes, first.value);
    REQUIRE(std::ranges::all_of(slot.expected, [](std::uint16_t v) { return (v & 0x7c00U) != 0x7c00U; }));
  }
  REQUIRE(slots[0].expected != slots[1].expected);
  REQUIRE((*direct)->graph_counters().captures == 0);

  const auto submit = [&](std::size_t i, cudaStream_t stream,
                          const std::shared_ptr<gpu::cuda::SharedActivations>& zone, bool poison = true) {
    auto& slot = slots[i];
    if (poison) REQUIRE(cudaMemsetAsync(slot.out.data, 0xa5, out_bytes, stream) == cudaSuccess);
    const std::array inputs{slot.in.tensor(shape)};
    const std::array outputs{slot.out.tensor(out_shape)};
    REQUIRE((*engine)->enqueue(stream, zone, inputs, outputs));
  };
  const auto checked = [&](std::size_t i, cudaStream_t stream,
                           const std::shared_ptr<gpu::cuda::SharedActivations>& zone) {
    submit(i, stream, zone);
    REQUIRE(read(slots[i].out, out_bytes, stream) == slots[i].expected);
  };

  // Contexte kSTATIC sans aucune capsule : son dernier enqueue est encore en vol sur un flux d'essai
  // qui va disparaître, lui aussi doit perdre cette identité de flux direct.
  {
    TrialStream scratch(least, **direct);
    REQUIRE(cudaMemsetAsync(slots[8].out.data, 0xa5, out_bytes, scratch.stream.value) == cudaSuccess);
    const std::array inputs{slots[8].in.tensor(shape)};
    const std::array outputs{slots[8].out.tensor(out_shape)};
    REQUIRE((*direct)->enqueue(scratch.stream.value, {}, inputs, outputs));
    scratch.finish();
  }
  CHECK(read(slots[8].out, out_bytes, first.value) == slots[8].expected);
  CHECK((*direct)->graph_counters() == gpu::GraphCounters{});
  {
    REQUIRE(cudaMemsetAsync(slots[0].out.data, 0xa5, out_bytes, first.value) == cudaSuccess);
    const std::array inputs{slots[0].in.tensor(shape)};
    const std::array outputs{slots[0].out.tensor(out_shape)};
    REQUIRE((*direct)->enqueue(first.value, {}, inputs, outputs));
    CHECK(read(slots[0].out, out_bytes, first.value) == slots[0].expected);
    CHECK((*direct)->graph_counters() == gpu::GraphCounters{});
  }

  // Comme GMFSS au chargement : moteur persistant, flux éphémères, même adresse E/S. La destruction
  // du flux peut être suivie d'une réutilisation de sa valeur par CUDA ; aucun ancien hit ne doit exister.
  {
    TrialStream scratch(least, **engine);
    submit(8, scratch.stream.value, zone1);  // direct seul, non attendu par l'appelant
    scratch.finish();
  }
  CHECK(read(slots[8].out, out_bytes, first.value) == slots[8].expected);
  CHECK((*engine)->graph_counters() == gpu::GraphCounters{});
  {
    TrialStream scratch(least, **engine);
    checked(8, scratch.stream.value, zone1);  // direct neuf : l'ancienne identité a été oubliée
    submit(8, scratch.stream.value, zone1);   // warm partiel, pas encore capturé
    scratch.finish();
  }
  CHECK(read(slots[8].out, out_bytes, first.value) == slots[8].expected);
  const auto partial = (*engine)->graph_counters();
  CHECK(partial.warm == 1);
  CHECK(partial.captures == 0);
  CHECK(partial.replays == 0);
  {
    TrialStream scratch(least, **engine);
    for (int pass = 0; pass < 3; ++pass) checked(8, scratch.stream.value, zone1);
    submit(8, scratch.stream.value, zone1);  // vrai rejeu en vol : clear avant destruction du flux
    scratch.finish();
  }
  CHECK(read(slots[8].out, out_bytes, first.value) == slots[8].expected);
  const auto trial_counters = (*engine)->graph_counters();
  CHECK(trial_counters.warm == partial.warm + 1);
  CHECK(trial_counters.captures == 1);
  CHECK(trial_counters.replays == 1);
  CHECK(trial_counters.capture_failures == 0);

  const auto scratch_generation = zone1->generation();
  REQUIRE(zone1->reserve(zone1->bytes() + 256));
  REQUIRE(zone1->generation() != scratch_generation);

  // Reprise sur le flux persistant : le premier vrai calcul est direct, y compris après un nouvel arena.
  checked(8, first.value, zone1);
  CHECK((*engine)->graph_counters() == trial_counters);
  // Huit clés vivantes, trois tours : chauffe réelle, capture, puis rejeu de chaque propre contexte.
  for (int round = 0; round < 3; ++round) {
    for (std::size_t i = 0; i < 8; ++i) checked(i, first.value, zone1);
  }
  const auto before = (*engine)->graph_counters();
  CHECK(before.warm == trial_counters.warm + 8);
  CHECK(before.captures == trial_counters.captures + 8);
  CHECK(before.replays == trial_counters.replays + 8);
  CHECK(before.capture_failures == 0);
  CHECK(before.preparation_failures == 0);

  // Une forme mensongère sur une adresse connue ne sélectionne pas la capture.
  {
    auto wrong = slots[0].in.tensor(shape);
    wrong.shape.dims[3] -= 1;
    const std::array inputs{wrong};
    const std::array outputs{slots[0].out.tensor(out_shape)};
    const auto refused = (*engine)->enqueue(first.value, zone1, inputs, outputs);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::ShapeInvalid);
    CHECK((*engine)->graph_counters() == before);
  }

  // Même adresse, autre contenu : aucune sortie retenue. Aucun autre slot ne peut être écrit.
  REQUIRE(cudaMemcpyAsync(slots[0].in.data, slots[1].input.data(), in_bytes, cudaMemcpyHostToDevice,
                          first.value) == cudaSuccess);
  REQUIRE(cudaMemsetAsync(slots[1].out.data, 0x3c, out_bytes, first.value) == cudaSuccess);
  submit(0, first.value, zone1);
  CHECK(read(slots[0].out, out_bytes, first.value) == slots[1].expected);
  CHECK(std::ranges::all_of(read(slots[1].out, out_bytes, first.value),
                            [](std::uint16_t v) { return v == 0x3c3cU; }));
  REQUIRE(cudaMemcpyAsync(slots[0].in.data, slots[0].input.data(), in_bytes, cudaMemcpyHostToDevice,
                          first.value) == cudaSuccess);

  // Plus de place : neuf adresses et un autre flux/arène passent par le contexte direct indépendant.
  submit(8, first.value, zone1);
  // L'ordre normal vient de LaneHazards. Ici deux arènes indépendantes, le transfert de contexte direct
  // attend explicitement son ancienne utilisation au changement de voie.
  checked(0, second.value, zone2);
  CHECK(read(slots[8].out, out_bytes, first.value) == slots[8].expected);
  CHECK((*engine)->graph_counters().overflow == 2);
  checked(0, first.value, zone1);  // sa capsule n'a pas été reconfigurée par le direct

  // Un cycle fini ne chasse pas une clé active. Rendre les autres clés périmées avec une file en vol.
  for (std::uint64_t i = 0; i <= gpu::GraphBook<int>::kStaleAfter * 8; ++i)
    submit(0, first.value, zone1, false);
  checked(8, first.value, zone1);  // slot stale retiré, direct si sa marque n'a pas encore fini
  for (int attempt = 0; attempt < 3; ++attempt) checked(8, first.value, zone1);
  CHECK((*engine)->graph_counters().captures == before.captures + 1);
  CHECK((*engine)->graph_counters().capture_failures == 0);

  // L'arène grandit et change de génération : aucun ancien graphe ne doit pouvoir rejouer.
  const auto generation = zone1->generation();
  const auto captures = (*engine)->graph_counters().captures;
  REQUIRE(zone1->reserve(zone1->bytes() + 256));
  REQUIRE(zone1->generation() != generation);
  for (int attempt = 0; attempt < 4; ++attempt) checked(0, first.value, zone1);
  CHECK((*engine)->graph_counters().captures == captures + 1);
  CHECK((*engine)->graph_counters().capture_failures == 0);
  // Même adresse E/S, d'abord autre flux avec la même arène (série synchronisée), puis autre arène.
  for (int attempt = 0; attempt < 3; ++attempt) checked(0, second.value, zone1);
  for (int attempt = 0; attempt < 3; ++attempt) checked(0, second.value, zone2);
  CHECK((*engine)->graph_counters().captures == captures + 3);
  const auto replays = (*engine)->graph_counters().replays;
  checked(0, first.value, zone1);
  CHECK((*engine)->graph_counters().replays == replays + 1);
  // Le moteur sera détruit avec ce rejeu encore en vol ; flux et tampons restent vivants.
  submit(0, first.value, zone1);
}

}  // namespace kirari::test
