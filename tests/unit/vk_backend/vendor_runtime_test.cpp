// Sorties de référence par modèle. L'interpréteur de lower calcule une fois la sortie de chaque
// modèle de référence (SPAN et RIFE en petit, le vrai SPAN d'AnimeJaNai s'il est installé) pour
// une entrée déterministe, l'enregistre sous le dossier des références du build
// (KIRARI_TEST_REFERENCE_DIR) et la relit ensuite. Le moteur Vulkan sur l'appareil du système
// (lavapipe en CI) doit la retrouver à la tolérance près.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "gpu/vulkan/backend/net/build.h"
#include "lower/ir.h"
#include "net_rig.h"
#include "onnx/sha256.h"
#include "test_models.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

struct ReferenceModel {
  ModelSpec spec;
  kirari::lower::Dims input;  // NCHW de l'entrée unique
  std::size_t seed = 0;
};

std::vector<ReferenceModel> reference_models(const TempDir& dir) {
  std::vector<ReferenceModel> out;
  out.push_back({.spec = write_model(dir.path(), "span_like_f16", span_like(true).bytes(), TensorType::F16),
                 .input = {1, 3, 24, 32},
                 .seed = 101});
  out.push_back({.spec = write_model(dir.path(), "rife_like_f16", rife_like(true).bytes(), TensorType::F16),
                 .input = {1, 6, 16, 24},
                 .seed = 102});
  const std::filesystem::path real(KIRARI_SPAN_MODEL);
  std::error_code error;
  if (std::filesystem::is_regular_file(real, error)) {
    const auto sha256 = kirari::onnx::sha256_file(real);
    REQUIRE(sha256);
    out.push_back({.spec = {.id = real.stem().string(), .onnx_path = real, .sha256 = *sha256},
                   .input = {1, 3, 32, 48},
                   .seed = 103});
  }
  return out;
}

std::size_t count_of(const kirari::lower::Dims& dims) {
  std::size_t count = 1;
  for (const std::int64_t d : dims) count *= static_cast<std::size_t>(d);
  return count;
}

std::string dims_text(const kirari::lower::Dims& dims) {
  std::string out;
  for (const std::int64_t d : dims) out += std::format("{}{}", out.empty() ? "" : "x", d);
  return out;
}

// La référence d'un modèle : son graphe préparé comme le backend le prépare, l'entrée
// déterministe dans [0, 1[, et la sortie de l'interpréteur, enregistrée ou relue.
struct Reference {
  kirari::lower::Graph graph;
  kirari::lower::Value input;
  kirari::lower::Value output;
  bool recorded = false;  // calculée et écrite par cet appel
};

std::filesystem::path reference_path(const ReferenceModel& m) {
  return std::filesystem::path(KIRARI_TEST_REFERENCE_DIR) /
         std::format("{}-{}-{}-s{}-{}.f32", m.spec.id, m.spec.sha256.substr(0, 8), dims_text(m.input), m.seed,
                     m.spec.precision == TensorType::F16 ? "f16" : "f32");
}

Reference reference_for(const ReferenceModel& m, const vk::net::Target& target) {
  const bool fp16 = m.spec.precision == TensorType::F16;
  const vk::net::BuildRequest request{.onnx = m.spec.onnx_path,
                                      .model_id = m.spec.id,
                                      .model_sha256 = m.spec.sha256,
                                      .input_shape = m.input,
                                      .fp16 = fp16};
  auto prepared = vk::net::prepare_graph(request, target);
  if (!prepared && prepared.error().code == RefusalCode::FeatureUnavailable) SKIP(describe(prepared.error()));
  Reference ref{.graph = require_value(std::move(prepared))};
  REQUIRE(ref.graph.inputs.size() == 1);
  REQUIRE(ref.graph.outputs.size() == 1);
  const kirari::lower::Tensor& in = ref.graph.tensors[ref.graph.inputs[0]];
  const kirari::lower::Tensor& out = ref.graph.tensors[ref.graph.outputs[0]];
  REQUIRE(out.known);
  ref.input = test_values(in.type, m.input, m.seed, 0.0F, 1.0F);
  ref.output = kirari::lower::Value{.type = out.type, .dims = out.dims};
  const std::size_t count = count_of(out.dims);
  const std::filesystem::path path = reference_path(m);
  if (auto bytes = vk::net::read_file(path); bytes && bytes->size() == count * sizeof(float)) {
    ref.output.f.resize(count);
    std::memcpy(ref.output.f.data(), bytes->data(), bytes->size());
    return ref;
  }
  const std::vector<kirari::lower::NamedValue> inputs{{in.name, ref.input}};
  ref.output = run_reference(ref.graph, inputs)[0];
  REQUIRE(ref.output.f.size() == count);
  std::error_code error;
  std::filesystem::create_directories(path.parent_path(), error);
  std::vector<std::byte> bytes(count * sizeof(float));
  std::memcpy(bytes.data(), ref.output.f.data(), bytes.size());
  require_ok(vk::net::write_file(path, bytes));
  ref.recorded = true;
  return ref;
}

}  // namespace

TEST_CASE("Référence : le moteur Vulkan retrouve la sortie enregistrée de chaque modèle",
          "[vk_backend][reference]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  TempDir dir("reference");
  for (const ReferenceModel& m : reference_models(dir)) {
    INFO(m.spec.id);
    const Reference ref = reference_for(m, rig.target);
    // Enregistrée au premier passage, relue ensuite à l'identique.
    CHECK(std::filesystem::is_regular_file(reference_path(m)));
    const Reference again = reference_for(m, rig.target);
    CHECK_FALSE(again.recorded);
    CHECK(again.output.f == ref.output.f);
    const kirari::lower::Tensor& in = ref.graph.tensors[ref.graph.inputs[0]];
    const std::vector<kirari::lower::NamedValue> inputs{{in.name, ref.input}};
    const std::vector<kirari::lower::Value> got = run_on_device(rig, ref.graph, inputs);
    require_close(got[0], ref.output, kFp16, m.spec.id);
  }
}
