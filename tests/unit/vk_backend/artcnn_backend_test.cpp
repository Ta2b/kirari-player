// ArtCNN in the Vulkan backend (nets/artcnn/backend.cpp): its kernel or the graph, chosen by a race on the
// device, from the build to the enlarged frame, whatever instance loads it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "core/binary_file.h"
#include "core/sha256.h"
#include "gpu/vulkan/backend/nets/artcnn/engine.h"
#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "gpu/vulkan/backend/nets/artcnn/race.h"
#include "kernels/image.h"
#include "net_rig.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::vk::test {
namespace {

constexpr int kHeight = 22, kWidth = 70;
constexpr ShapeSet kShapes{
    .min = {{1, 3, kHeight, kWidth}}, .opt = {{1, 3, kHeight, kWidth}}, .max = {{1, 3, kHeight, kWidth}}};

ModelSpec shipped() {
  const std::filesystem::path file =
      std::filesystem::path(KIRARI_ARTCNN_MODEL_DIR) / "2x_ArtCNN_C4F16_rgb_fp16.onnx";
  return {.id = "2x_ArtCNN_C4F16_rgb_fp16",
          .onnx_path = file,
          .sha256 = require_value(core::sha256_file_known(file)),
          .precision = TensorType::F16};
}

std::expected<Artifact, Refusal> build(VulkanBackend& backend, const ModelSpec& model,
                                       std::stop_token stop = {}) {
  Progress progress{.stop = std::move(stop)};
  return backend.build(model, kShapes, progress);
}
bool by_kernel(const Artifact& artifact) {
  return artcnn_artifact_key_parse(artifact.cache_key).has_value();
}

// What this instance makes of a noise, against the processor.
double loss_db(VulkanBackend& backend, const Artifact& artifact) {
  const std::unique_ptr<Engine> engine = require_value(backend.load(artifact));
  REQUIRE(engine->input_names().size() == 1);
  const kernels::RgbImage image = stored(synthetic_rgb(kWidth, kHeight, 11), TensorType::F16);
  const auto source = rgb_tensor(backend, kWidth, kHeight, TensorType::F16);
  const auto enlarged = rgb_tensor(backend, 2 * kWidth, 2 * kHeight, TensorType::F16);
  write_tensor(backend, source->tensor(), rgb_bytes(image, TensorType::F16));
  const std::array in{source->tensor()};
  std::array out{enlarged->tensor()};
  require_ok(backend.enqueue(*engine, in, out));
  const std::vector<kernels::PlaneF> made =
      planes_from(read_tensor(backend, enlarged->tensor(), std::size_t{3} * 4 * kWidth * kHeight * 2),
                  2 * kWidth, 2 * kHeight, 3, TensorType::F16);

  const auto file = core::read_binary_file(shipped().onnx_path, std::uintmax_t{1} << 20U);
  REQUIRE(file);
  const onnx::ArtcnnNative net = require_value(onnx::artcnn_native(*file));
  std::vector<float> rgb;
  for (const kernels::PlaneF& p : image.planes) rgb.insert(rgb.end(), p.data.begin(), p.data.end());
  const std::vector<float> truth = onnx::artcnn_forward(net, rgb, kHeight, kWidth);
  double squares = 0.0;
  auto at = truth.begin();
  for (const kernels::PlaneF& p : made)
    for (const float v : p.data) squares += std::pow(double{v} - double{*at++}, 2.0);
  return 10.0 * std::log10(static_cast<double>(truth.size()) / std::max(squares, 1e-12));
}

std::unique_ptr<VulkanBackend> make(const TempDir& dir, BackendOptions options) {
  auto backend = make_backend(dir.path(), std::move(options));
  if (artcnn::forms(16, {kHeight, kWidth}, backend->profile(), true).empty())
    SKIP("no float16 computation, no required subgroup size or too little shared memory");
  return backend;
}

}  // namespace

TEST_CASE("Backend: ArtCNN by its kernel, checked by one instance, loaded by another",
          "[vk_backend][backend][artcnn]") {
  const TempDir dir("artcnn-kernel");
  const auto builder = make(dir, {.autotune = false, .artcnn = ArtcnnBy::Kernel});
  const Artifact artifact = require_value(build(*builder, shipped()));
  REQUIRE(by_kernel(artifact));
  CHECK(artifact.reduced.layers == 7);
  CHECK(artifact.reduced.loss_measured);
  CHECK(artifact.reduced.loss_db >= 60.0F);
  CHECK_FALSE(artifact.reduced.half_storage);

  const auto chain = make(dir, {.autotune = false, .artcnn = ArtcnnBy::Kernel});
  CHECK(loss_db(*chain, artifact) >= 56.0);

  Artifact other = artifact;
  other.cache_key = "artcnn-vk:22x70:22:artcnn_c16_f16:0:32:4";
  require_refusal(chain->load(other), RefusalCode::DeviceMismatch);
  other = artifact;
  other.path = dir.path() / "gone.onnx";
  require_refusal(chain->load(other), RefusalCode::GraphInvalid);
}

TEST_CASE("Backend: ArtCNN by the faster of its kernel and the graph, raced once",
          "[vk_backend][backend][artcnn]") {
  const TempDir dir("artcnn-race");
  const std::filesystem::path races = dir.path() / "vulkan" / "artcnn-races.txt";
  std::vector<std::pair<float, std::string>> steps;
  const auto backend = make(dir, {.autotune = false});
  Progress progress{.report = [&steps](float fraction, const std::string& stage) {
    steps.emplace_back(fraction, stage.substr(0, stage.find(':')));
  }};
  const Artifact first = require_value(backend->build(shipped(), kShapes, progress));
  CHECK_FALSE(first.reused);
  CHECK(std::ranges::is_sorted(steps, {}, &std::pair<float, std::string>::first));
  CHECK(steps.back() == std::pair<float, std::string>(1.0F, "done"));
  REQUIRE(std::filesystem::exists(races));
  CHECK(loss_db(*backend, first) >= 56.0);

  // The race is not run again, by this instance or another one.
  const auto written = std::filesystem::last_write_time(races);
  const Artifact again = require_value(build(*make(dir, {.autotune = false}), shipped()));
  CHECK(again.reused);
  CHECK(again.cache_key == first.cache_key);
  CHECK(again.reduced == first.reduced);
  CHECK((std::filesystem::last_write_time(races) == written));
}

TEST_CASE("Backend: ArtCNN's kernel follows the precision settings", "[vk_backend][backend][artcnn]") {
  const TempDir dir("artcnn-precision");
  const auto key = [&](BackendOptions options) {
    options.autotune = false;
    options.artcnn = ArtcnnBy::Kernel;
    return require_value(build(*make(dir, std::move(options)), shipped())).cache_key;
  };
  CHECK_FALSE(key({.strict_precision = true}).contains("_f16"));
  // Nothing checks the kernels: float sums, and the loss is not measured.
  BackendOptions unchecked{.autotune = false, .artcnn = ArtcnnBy::Kernel};
  unchecked.tuner.verify = false;
  const Artifact artifact = require_value(build(*make(dir, std::move(unchecked)), shipped()));
  CHECK_FALSE(artifact.cache_key.contains("_f16"));
  CHECK(artifact.reduced.half_storage);
  CHECK_FALSE(artifact.reduced.loss_measured);
}

TEST_CASE("Backend: ArtCNN by the graph when asked, a build stopped before its race",
          "[vk_backend][backend][artcnn]") {
  const TempDir dir("artcnn-graph");
  const auto graph = make(dir, {.autotune = false, .artcnn = ArtcnnBy::Graph});
  CHECK_FALSE(by_kernel(require_value(build(*graph, shipped()))));
  std::stop_source stop;
  stop.request_stop();
  const auto fastest = make(dir, {.autotune = false});
  require_refusal(build(*fastest, shipped(), stop.get_token()), RefusalCode::Cancelled);
}

}  // namespace kirari::gpu::vk::test
