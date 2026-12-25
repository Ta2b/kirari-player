// The Vulkan backend through its interface: building an artifact from an ONNX, loading, enqueue replayed
// against the interpreter, round trip and refusal of artifacts, autotuner, unknown operator refused at build
// time, render device that does not suit.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../lower/onnx_builder.h"
#include "backend_rig.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/sync.h"
#include "lower/interpreter.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::attr_string;
using kirari::lower::test::ModelBuilder;

namespace {

// SPAN in small, in float16: conv 3x3 + Relu, conv 3x3, residual, pixel shuffle x2.
std::vector<std::byte> span_model(bool half) {
  ModelBuilder m;
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("input", {1, 3, -1, -1}, type);
  const auto weight = [&](const std::string& name, std::vector<std::int64_t> dims, std::size_t seed,
                          float scale) {
    std::size_t count = 1;
    for (const std::int64_t d : dims) count *= static_cast<std::size_t>(d);
    const std::vector<float> v =
        test_values(kirari::lower::DataType::F32, {static_cast<std::int64_t>(count)}, seed, -scale, scale).f;
    if (half) {
      m.initializer(kirari::lower::test::tensor_f16(name, dims, v));
    } else {
      m.initializer(kirari::lower::test::tensor_f32(name, dims, v));
    }
  };
  weight("w1", {16, 3, 3, 3}, 1, 0.3F);
  weight("b1", {16}, 2, 0.1F);
  weight("w2", {16, 16, 3, 3}, 3, 0.1F);
  weight("b2", {16}, 4, 0.1F);
  weight("w3", {12, 16, 3, 3}, 5, 0.1F);
  weight("b3", {12}, 6, 0.1F);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"input", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Add", {"c2", "r1"}, {"s2"});
  m.node("Conv", {"s2", "w3", "b3"}, {"c3"}, {same});
  m.node("DepthToSpace", {"c3"}, {"output"}, {attr_int("blocksize", 2), attr_string("mode", "CRD")});
  m.output("output", type);
  return m.bytes();
}

ShapeSet shapes(std::int64_t h, std::int64_t w) {
  const Shape s{{1, 3, h, w}};
  return {.min = s, .opt = s, .max = s};
}

Artifact build(vk::VulkanBackend& backend, const ModelSpec& model, const ShapeSet& set) {
  Progress progress;
  return require_value(backend.build(model, set, progress));
}

// A backend's log, written from its threads.
class Journal {
 public:
  void add(std::string_view text) {
    const std::scoped_lock lock(guard_);
    text_ += text;
    text_ += '\n';
  }
  std::string text() {
    const std::scoped_lock lock(guard_);
    return text_;
  }

 private:
  std::mutex guard_;
  std::string text_;
};

// A backend that logs into journal; skips without Vulkan.
std::unique_ptr<vk::VulkanBackend> make_logged_backend(Journal& journal, BackendInit init,
                                                       vk::BackendOptions options) {
  init.log = [&journal](BackendLogLevel, std::string_view text) { journal.add(text); };
  auto made = vk::VulkanBackend::create(init, std::move(options));
  if (!made) {
    const RefusalCode code = made.error().code;
    if (code == RefusalCode::LibraryUnavailable || code == RefusalCode::DeviceUnavailable)
      SKIP("no Vulkan: " << describe(made.error()));
    FAIL(describe(made.error()));
  }
  return std::move(*made);
}

}  // namespace

TEST_CASE("Backend: build, load and enqueue of a SPAN against the interpreter", "[vk_backend][backend]") {
  TempDir dir("span");
  auto backend = make_backend(
      dir.path() / "cache",
      {.autotune = true, .tuner = {.warmup = 1, .passes = 2, .repeats = 1, .mode = vk::net::TuneMode::Full}});
  const bool half = backend->profile().target.f16_storage;
  const TensorType type = half ? TensorType::F16 : TensorType::F32;
  const ModelSpec model = write_model(dir.path(), "span_test", span_model(half), type);
  std::vector<float> fractions;
  Progress progress{.report = [&](float f, const std::string&) { fractions.push_back(f); }};
  const Artifact artifact = require_value(backend->build(model, shapes(20, 28), progress));
  CHECK(std::filesystem::exists(artifact.path));
  CHECK_FALSE(fractions.empty());
  CHECK(fractions.back() == 1.0F);
  // The bar advances by the weight of the measured layers, never going back.
  CHECK(std::ranges::is_sorted(fractions));
  CHECK(std::filesystem::exists(dir.path() / "cache" / "vulkan" / "autotune.tsv"));

  auto engine = require_value(backend->load(artifact));
  REQUIRE(engine->input_names().size() == 1);
  CHECK(engine->input_names()[0] == "input");
  CHECK(engine->output_names()[0] == "output");

  const kirari::lower::Value x =
      test_values(half ? kirari::lower::DataType::F16 : kirari::lower::DataType::F32, {1, 3, 20, 28}, 7);
  auto in = require_value(backend->alloc_tensor(type, Shape{{1, 3, 20, 28}}));
  auto out = require_value(backend->alloc_tensor(type, Shape{{1, 3, 40, 56}}));
  kernels::RgbImage image(28, 20);
  for (std::size_t c = 0; c < 3; ++c) {
    std::copy_n(x.f.begin() + static_cast<std::ptrdiff_t>(c * 560), 560, image.planes[c].data.begin());
  }
  write_tensor(*backend, in->tensor(), rgb_bytes(image, type));
  std::array inputs{in->tensor()};
  std::array outputs{out->tensor()};
  // Two passes: the second replays the first's recording.
  require_ok(backend->enqueue(*engine, inputs, outputs));
  require_ok(backend->enqueue(*engine, inputs, outputs));
  const Fence fence = require_value(backend->signal());
  CHECK(fence.value == 2);
  require_ok(backend->wait(fence));

  const kernels::RgbImage got =
      rgb_from(read_tensor(*backend, out->tensor(), (half ? 2U : 4U) * 3 * 40 * 56), 56, 40, type);
  // The reference: the interpreter on the same optimized graph.
  const vk::net::BuildRequest request{
      .onnx = model.onnx_path, .model_id = model.id, .input_shape = {1, 3, 20, 28}, .fp16 = half};
  const kirari::lower::Graph graph =
      require_value(vk::net::prepare_graph(request, backend->profile().target));
  const std::vector<kirari::lower::NamedValue> named{{"input", x}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, named);
  kirari::lower::Value got_value{.type = want[0].type, .dims = want[0].dims};
  for (const auto& p : got.planes) got_value.f.insert(got_value.f.end(), p.data.begin(), p.data.end());
  require_close(got_value, want[0], half ? kFp16 : kFp32, "SPAN");

  // Wrong tensor: named refusal, nothing submitted.
  auto wrong = require_value(backend->alloc_tensor(type, Shape{{1, 3, 20, 30}}));
  std::array bad{wrong->tensor()};
  // Reading the output back itself submitted a copy: "nothing submitted" is judged against the earlier value.
  const std::uint64_t before_refusal = require_value(backend->signal()).value;
  require_refusal(backend->enqueue(*engine, bad, outputs), RefusalCode::InputMismatch);
  CHECK(require_value(backend->signal()).value == before_refusal);

  // A second build finds the valid artifact in the cache.
  const auto again = build(*backend, model, shapes(20, 28));
  CHECK(again.path == artifact.path);
  CHECK(again.cache_key == artifact.cache_key);
}

// More than eight inputs and outputs (fused DistilDRBA has several): eleven 1x1 convolutions of the same
// input, each an output, replayed against the interpreter.
TEST_CASE("Backend: enqueue of a graph with eleven outputs", "[vk_backend][backend]") {
  TempDir dir("wide");
  auto backend = make_backend(dir.path() / "cache");
  constexpr int kOutputs = 11;
  ModelBuilder m;
  m.input("input", {1, 3, -1, -1}, kirari::lower::onnx::kFloat);
  for (int k = 0; k < kOutputs; ++k) {
    const std::string w = std::format("w{}", k);
    const std::string b = std::format("b{}", k);
    const auto seed = static_cast<std::size_t>(k);
    m.initializer(kirari::lower::test::tensor_f32(
        w, {3, 3, 1, 1}, test_values(kirari::lower::DataType::F32, {9}, 10 + seed).f));
    m.initializer(
        kirari::lower::test::tensor_f32(b, {3}, test_values(kirari::lower::DataType::F32, {3}, 40 + seed).f));
    m.node("Conv", {"input", w, b}, {std::format("out{}", k)});
    m.output(std::format("out{}", k), kirari::lower::onnx::kFloat);
  }
  const ModelSpec model = write_model(dir.path(), "wide_test", m.bytes(), TensorType::F32);
  auto engine = require_value(backend->load(build(*backend, model, shapes(6, 10))));
  REQUIRE(engine->output_names().size() == kOutputs);

  const kirari::lower::Value x = test_values(kirari::lower::DataType::F32, {1, 3, 6, 10}, 3);
  auto in = require_value(backend->alloc_tensor(TensorType::F32, Shape{{1, 3, 6, 10}}));
  kernels::RgbImage image(10, 6);
  for (std::size_t c = 0; c < 3; ++c) {
    std::copy_n(x.f.begin() + static_cast<std::ptrdiff_t>(c * 60), 60, image.planes[c].data.begin());
  }
  write_tensor(*backend, in->tensor(), rgb_bytes(image, TensorType::F32));
  std::vector<std::unique_ptr<TensorBuffer>> buffers;
  std::vector<Tensor> outputs;
  for (int k = 0; k < kOutputs; ++k) {
    buffers.push_back(require_value(backend->alloc_tensor(TensorType::F32, Shape{{1, 3, 6, 10}})));
    outputs.push_back(buffers.back()->tensor());
  }
  std::array inputs{in->tensor()};
  require_ok(backend->enqueue(*engine, inputs, outputs));
  require_ok(backend->wait(require_value(backend->signal())));

  const vk::net::BuildRequest request{
      .onnx = model.onnx_path, .model_id = model.id, .input_shape = {1, 3, 6, 10}, .fp16 = false};
  const kirari::lower::Graph graph =
      require_value(vk::net::prepare_graph(request, backend->profile().target));
  const std::vector<kirari::lower::NamedValue> named{{"input", x}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, named);
  REQUIRE(want.size() == kOutputs);
  for (std::size_t k = 0; k < want.size(); ++k) {
    const kernels::RgbImage got =
        rgb_from(read_tensor(*backend, outputs[k], 4U * 3 * 6 * 10), 10, 6, TensorType::F32);
    kirari::lower::Value got_value{.type = want[k].type, .dims = want[k].dims};
    for (const auto& p : got.planes) got_value.f.insert(got_value.f.end(), p.data.begin(), p.data.end());
    require_close(got_value, want[k], kFp32, std::format("output {}", k));
  }
}

// The reduced precision notice is in the artifact and comes back at each launch, built or already there.
TEST_CASE("Backend: the reduced precision notice follows the artifact up to the player",
          "[vk_backend][backend]") {
  TempDir dir("notice");
  auto backend = make_backend(dir.path() / "cache", {.autotune = false});
  const ModelSpec model = write_model(dir.path(), "span_fp32", span_model(false), TensorType::F32);
  const Artifact first = build(*backend, model, shapes(12, 16));
  CHECK(first.reduced.layers == 0);  // without the autotuner, no reduced precision layer
  vk::net::ArtifactData data =
      require_value(vk::net::deserialize(require_value(vk::net::read_file(first.path))));
  data.notice =
      PrecisionNotice{.layers = 3, .loss_measured = true, .loss_db = 81.25F, .gain_measured = false};
  require_ok(vk::net::write_file(first.path, vk::net::serialize(data)));
  const Artifact again = build(*backend, model, shapes(12, 16));  // the artifact is valid: read back as is
  CHECK(again.reduced == data.notice);
  const vk::net::ArtifactData back =
      require_value(vk::net::deserialize(require_value(vk::net::read_file(again.path))));
  CHECK(back.notice == data.notice);
  // The number of waves (tune/wave_choice.h) too, with the dispatches of a lowering in that many.
  CHECK(back.waves == 1U);
  data.waves = 5;
  CHECK(require_value(vk::net::deserialize(vk::net::serialize(data))).waves == 5U);
}

// ArtCNN, float32 in its file, is computed in float16 (net/build.cpp, demote_to_half): the notice says so at
// the build and at each launch from the cache, even without the gate.
TEST_CASE("Backend: the float16 computation of the float32 ArtCNN is announced", "[vk_backend][backend]") {
  TempDir dir("half-storage");
  auto backend = make_backend(dir.path() / "cache", {.autotune = false, .artcnn = vk::ArtcnnBy::Graph});
  if (!backend->profile().target.f16_storage) SKIP("device without float16");
  const std::filesystem::path file =
      std::filesystem::path(KIRARI_ARTCNN_MODEL_DIR) / "2x_ArtCNN_C4F32_rgb_fp16.onnx";
  std::ifstream in(file, std::ios::binary);
  REQUIRE(in);
  std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const std::vector<std::byte> bytes(reinterpret_cast<const std::byte*>(raw.data()),
                                     reinterpret_cast<const std::byte*>(raw.data()) + raw.size());
  const ModelSpec model = write_model(dir.path(), "2x_ArtCNN_C4F32_rgb_fp16", bytes, TensorType::F16);
  const Artifact first = build(*backend, model, shapes(12, 16));
  CHECK(first.reduced.half_storage);
  CHECK_FALSE(first.reused);
  const Artifact again = build(*backend, model, shapes(12, 16));
  CHECK(again.reused);
  CHECK(again.reduced.half_storage);
  // A float16 SPAN is computed as its file says: nothing to announce.
  const ModelSpec span = write_model(dir.path(), "span_fp16", span_model(true), TensorType::F16);
  CHECK_FALSE(build(*backend, span, shapes(12, 16)).reduced.half_storage);
}

// DistilDRBA in float16 sums only when "Speed over precision" is checked: block 2 on a card with matrices,
// every piece on one whose kernels keep their weights in registers.
TEST_CASE("Backend: DistilDRBA's float16 sums follow the card and the precision setting",
          "[vk_backend][backend][no_device]") {
  const vk::net::Target matrices{.matrix_units = true};
  CHECK(vk::drba_half_sums(matrices, {}) == vk::DrbaHalfSums::Tail);
  CHECK(vk::drba_half_sums(matrices, {.strict_precision = true}) == vk::DrbaHalfSums::None);
  CHECK(vk::drba_half_sums(matrices, {.drba_tail_strict = true}) == vk::DrbaHalfSums::None);
  const vk::net::Target registers{.resident = true};
  CHECK(vk::drba_half_sums(registers, {}) == vk::DrbaHalfSums::Everywhere);
  CHECK(vk::drba_half_sums(registers, {.strict_precision = true}) == vk::DrbaHalfSums::None);
  CHECK(vk::drba_half_sums({}, {}) == vk::DrbaHalfSums::None);
}

// load() takes the artifact that build() has just read and checked at a warm launch, without reading it
// again: the file removed between the two does not prevent it, whereas a load() alone reads it again and
// refuses it.
TEST_CASE("Backend: load takes back the artifact checked by build at warm launch", "[vk_backend][backend]") {
  TempDir dir("warm");
  auto backend = make_backend(dir.path() / "cache", {.autotune = false});
  const ModelSpec model = write_model(dir.path(), "span_fp32", span_model(false), TensorType::F32);
  const Artifact cold = build(*backend, model, shapes(12, 16));
  const Artifact warm = build(*backend, model, shapes(12, 16));  // valid: read and checked once
  REQUIRE(warm.path == cold.path);
  std::filesystem::remove(warm.path);
  auto engine = backend->load(warm);
  CHECK(engine.has_value());
  // Consumed: a second load reads the file again, missing now.
  CHECK_FALSE(backend->load(warm).has_value());
}

// The player builds with one instance and loads with the chain's, and a fused engine checks all its pieces
// before loading one: the store is the module's, and it keeps several artifacts.
TEST_CASE("Backend: another instance loads the artifacts checked by build, several at once",
          "[vk_backend][backend]") {
  TempDir dir("warm-shared");
  auto builder = make_backend(dir.path() / "cache", {.autotune = false});
  const ModelSpec fp32 = write_model(dir.path(), "span_fp32", span_model(false), TensorType::F32);
  const ModelSpec fp16 = write_model(dir.path(), "span_fp16", span_model(true), TensorType::F16);
  (void)build(*builder, fp32, shapes(12, 16));
  (void)build(*builder, fp16, shapes(12, 16));
  const Artifact first = build(*builder, fp32, shapes(12, 16));  // valid: read and checked once
  const Artifact second = build(*builder, fp16, shapes(12, 16));
  REQUIRE(first.path != second.path);
  std::filesystem::remove(first.path);
  std::filesystem::remove(second.path);
  auto chain = make_backend(dir.path() / "cache", {.autotune = false});
  CHECK(chain->load(second).has_value());
  CHECK(chain->load(first).has_value());
  CHECK_FALSE(chain->load(first).has_value());  // consumed
}

TEST_CASE("Backend: artifact, round trip and refusals", "[vk_backend][backend]") {
  TempDir dir("artefact");
  auto backend = make_backend(dir.path() / "cache", {.autotune = false});
  const ModelSpec model = write_model(dir.path(), "span_fp32", span_model(false), TensorType::F32);
  const Artifact artifact = build(*backend, model, shapes(12, 16));
  const std::vector<std::byte> bytes = require_value(vk::net::read_file(artifact.path));
  const vk::net::ArtifactData data = require_value(vk::net::deserialize(bytes));
  CHECK(vk::net::serialize(data) == bytes);
  CHECK(data.choices.size() == data.graph.nodes.size());
  CHECK_FALSE(data.shaders.empty());
  CHECK(data.device_key == backend->profile().key);
  require_ok(vk::net::check_artifact(data, backend->profile()));

  std::vector<std::byte> corrupt = bytes;
  corrupt[corrupt.size() / 2] ^= std::byte{0x40};
  require_refusal(vk::net::deserialize(corrupt), RefusalCode::HashMismatch);
  require_refusal(vk::net::deserialize(std::span(bytes).first(bytes.size() / 3)), RefusalCode::HashMismatch);
  std::vector<std::byte> version = bytes;
  version[8] = std::byte{99};
  require_refusal(vk::net::deserialize(version), RefusalCode::FormatVersion);

  vk::DeviceProfile other = backend->profile();
  other.key = "1002:744c:radv:Mesa:0";
  require_refusal(vk::net::check_artifact(data, other), RefusalCode::DeviceMismatch);
  vk::net::ArtifactData changed = data;
  changed.shaders.front().hash ^= 1;
  // Shaders changed since the build: neither checked nor loaded, build redoes the artifact.
  require_refusal(vk::net::check_artifact(changed, backend->profile()), RefusalCode::FormatVersion);
  require_ok(vk::net::write_file(artifact.path, vk::net::serialize(changed)));
  require_refusal(backend->load(artifact), RefusalCode::FormatVersion);
  CHECK(build(*backend, model, shapes(12, 16)).path == artifact.path);
  CHECK(require_value(vk::net::read_file(artifact.path)) == bytes);
  changed = data;
  changed.dispatches.front().groups[0] += 1;
  // Without lowering, nothing shows; the load redoes the program and rewrites the artifact.
  require_ok(vk::net::check_artifact(changed, backend->profile()));
  require_ok(vk::net::write_file(artifact.path, vk::net::serialize(changed)));
  CHECK(build(*backend, model, shapes(12, 16)).path == artifact.path);
  CHECK(require_value(vk::net::read_file(artifact.path)) == vk::net::serialize(changed));
  (void)require_value(backend->load(artifact));
  CHECK(require_value(vk::net::read_file(artifact.path)) == bytes);
  changed = data;
  changed.choices.front().variant = "gone";
  require_refusal(vk::net::check_artifact(changed, backend->profile()), RefusalCode::FormatVersion);
  changed = data;
  changed.choices.pop_back();
  require_refusal(vk::net::check_artifact(changed, backend->profile()), RefusalCode::FormatVersion);

  // An artifact damaged on disk is not loaded; build redoes it.
  std::ofstream(artifact.path, std::ios::binary | std::ios::trunc).write("abc", 3);
  require_refusal(backend->load(artifact), RefusalCode::CacheIo);
  (void)build(*backend, model, shapes(12, 16));
  (void)require_value(backend->load(artifact));
}

TEST_CASE("Backend: unknown operator, cancellation and precision refused at build time",
          "[vk_backend][backend]") {
  TempDir dir("refusal");
  auto backend = make_backend(dir.path() / "cache", {.autotune = false});
  ModelBuilder m;
  m.input("x", {1, 3, 8, 8}).node("Selu", {"x"}, {"y"}).output("y");
  const ModelSpec unknown = write_model(dir.path(), "selu", m.bytes(), TensorType::F32);
  Progress progress;
  const auto refused = backend->build(unknown, shapes(8, 8), progress);
  require_refusal(refused, RefusalCode::OperatorUnknown);
  CHECK(refused.error().detail.find("Selu") != std::string::npos);

  const ModelSpec span = write_model(dir.path(), "span", span_model(false), TensorType::F32);
  std::stop_source stop;
  stop.request_stop();
  Progress cancelled{.stop = stop.get_token()};
  require_refusal(backend->build(span, shapes(8, 8), cancelled), RefusalCode::Cancelled);
  ModelSpec int8 = span;
  int8.precision = TensorType::I8;
  require_refusal(backend->build(int8, shapes(8, 8), progress), RefusalCode::FormatUnsupported);
  require_refusal(backend->alloc_tensor(TensorType::F16, Shape{{1, 3, 0, 64}}), RefusalCode::ShapeInvalid);
}

TEST_CASE("Backend: render device and capabilities", "[vk_backend][backend]") {
  TempDir dir("device");
  auto backend = make_backend(dir.path());
  const BackendCaps caps = backend->capabilities();
  CHECK(caps.name == "vulkan");
  CHECK_FALSE(caps.device_name.empty());

  const GpuDevice cuda{.api = GpuApi::Cuda, .pci_vendor = pci::kNvidia};
  require_refusal(vk::VulkanBackend::create(BackendInit{.render = &cuda}), RefusalCode::DeviceMismatch);
}

TEST_CASE("Backend: adoption of the render device", "[vk_backend][backend]") {
  TempDir dir("adoption");
  auto owner = make_backend(dir.path());
  vk::VkContext& c = owner->context();
  // Someone else's device (here the first backend's), described as present would do it.
  GpuDevice render{.api = GpuApi::Vulkan,
                   .pci_vendor = c.caps().vendor_id,
                   .pci_device = c.caps().device_id,
                   .name = c.caps().device_name,
                   .uuid = c.uuid()};
  VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                       .shaderFloat16 = c.caps().enabled.shader_float16 ? VK_TRUE : VK_FALSE,
                                       .timelineSemaphore = VK_TRUE};
  VkPhysicalDeviceVulkan11Features v11{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &v12,
      .storageBuffer16BitAccess = c.caps().enabled.storage_buffer_16bit ? VK_TRUE : VK_FALSE};
  const VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                           .pNext = &v11};
  render.vulkan =
      VulkanDevice{.instance = c.instance(),
                   .physical_device = c.physical_device(),
                   .device = c.device(),
                   .get_instance_proc_addr = reinterpret_cast<VoidFunction>(c.get_instance_proc_addr()),
                   .api_version = VK_API_VERSION_1_2,
                   .device_extensions = c.caps().extensions,
                   .enabled_features = &features,
                   .compute = {.family = c.queue_family(), .index = c.queue_index()}};
  auto adopted =
      require_value(vk::VulkanBackend::create(BackendInit{.render = &render, .cache_dir = dir.path()}));
  CHECK(adopted->context().uuid() == render.uuid);
  CHECK(adopted->context().device() == c.device());
  CHECK_FALSE(adopted->context().owns_device());
  // The matrix units only serve if render has enabled them: not here.
  CHECK_FALSE(adopted->profile().target.matrix_units);
  auto t = require_value(adopted->alloc_tensor(TensorType::F32, Shape{{1, 3, 8, 8}}));
  auto u = require_value(adopted->alloc_tensor(TensorType::F32, Shape{{1, 3, 16, 16}}));
  require_ok(adopted->kernels()->resample(t->tensor(), kernels::Filter::Bilinear, u->tensor()));
  require_ok(adopted->context().wait_on_host(adopted->queue().last()));
}

TEST_CASE("Backend: --profile-dispatches arrives through BackendInit and writes to the log (A45-08)",
          "[vk_backend][backend]") {
  TempDir dir("profile");
  Journal journal;
  auto backend = make_logged_backend(journal, {.cache_dir = dir.path() / "cache", .profile_dispatches = true},
                                     {.autotune = false});
  const bool half = backend->profile().target.f16_storage;
  const TensorType type = half ? TensorType::F16 : TensorType::F32;
  const ModelSpec model = write_model(dir.path(), "span_profile", span_model(half), type);
  const Artifact artifact = build(*backend, model, shapes(20, 28));
  {
    auto engine = require_value(backend->load(artifact));
    auto in = require_value(backend->alloc_tensor(type, Shape{{1, 3, 20, 28}}));
    auto out = require_value(backend->alloc_tensor(type, Shape{{1, 3, 40, 56}}));
    std::array inputs{in->tensor()};
    std::array outputs{out->tensor()};
    require_ok(backend->enqueue(*engine, inputs, outputs));
    require_ok(backend->wait(require_value(backend->signal())));
    backend->drain();
  }
  // The table when the network is unloaded, or the reason why the device does not measure.
  CHECK(journal.text().find("dispatch profile") != std::string::npos);
}

TEST_CASE("Vulkan cache: the write leaves no temporary file, the old ones are purged (A45-07)",
          "[vk_backend][backend][no_device]") {
  TempDir dir("purge");
  const std::filesystem::path folder = dir.path() / "vulkan";
  const std::vector<std::byte> bytes(64, std::byte{7});
  require_ok(vk::net::write_file(folder / "network.ajpvk", bytes));
  CHECK(require_value(vk::net::read_file(folder / "network.ajpvk")) == bytes);
  std::size_t entries = 0;
  for (const auto& entry : std::filesystem::directory_iterator(folder)) {
    (void)entry;
    ++entries;
  }
  CHECK(entries == 1);  // the temporary was renamed

  // Two temporaries of interrupted writes, in both name forms, two hours old; a recent one, which another
  // writer may be holding; a whole artifact.
  const auto touch = [&](const char* name, std::chrono::hours age) {
    std::ofstream(folder / name) << "x";
    std::filesystem::last_write_time(folder / name, std::filesystem::file_time_type::clock::now() - age);
  };
  touch("network.ajpvk.tmp-123-456", std::chrono::hours(2));
  touch(".network.ajpvk.1234-5.tmp", std::chrono::hours(2));
  touch(".other.ajpvk.99-1.tmp", std::chrono::hours(0));
  std::filesystem::last_write_time(folder / "network.ajpvk",
                                   std::filesystem::file_time_type::clock::now() - std::chrono::hours(48));
  CHECK(vk::net::purge_stale_temporaries(folder) == 2);
  CHECK_FALSE(std::filesystem::exists(folder / "network.ajpvk.tmp-123-456"));
  CHECK_FALSE(std::filesystem::exists(folder / ".network.ajpvk.1234-5.tmp"));
  CHECK(std::filesystem::exists(folder / ".other.ajpvk.99-1.tmp"));
  CHECK(std::filesystem::exists(folder / "network.ajpvk"));
  // A missing folder is not an error.
  CHECK(vk::net::purge_stale_temporaries(dir.path() / "absent") == 0);
}

// Each work size of each network makes its own artifact: per network, only the most recently served stay,
// and none unused for months (a derived model removed, a card gone).
TEST_CASE("Vulkan cache: the artifacts of a network are bounded by their last use",
          "[vk_backend][backend][no_device]") {
  TempDir dir("bound");
  const std::filesystem::path folder = dir.path() / "vulkan";
  std::filesystem::create_directories(folder);
  const auto now = std::filesystem::file_time_type::clock::now();
  const auto artifact = [&](std::string_view network, int k, std::chrono::hours age) {
    const std::filesystem::path path = folder / std::format("{}-{:016x}.ajpvk", network, k);
    std::ofstream(path) << "artifact";
    std::filesystem::last_write_time(path, now - age);
    return path;
  };
  std::vector<std::filesystem::path> span;
  for (int k = 0; k < 12; ++k) span.push_back(artifact("span_x2", k, std::chrono::hours(k)));
  const std::filesystem::path rife = artifact("rife_4.25", 1, std::chrono::hours(1));
  const std::filesystem::path forgotten = artifact("drba-1920x800", 2, std::chrono::hours(24 * 200));
  std::ofstream(folder / "autotune.tsv") << "kept";
  const vk::net::Purged purged = vk::net::purge_unused_artifacts(folder);
  CHECK(purged.files == 12 - static_cast<int>(vk::net::kArtifactsKept) + 1);
  for (std::size_t k = 0; k < span.size(); ++k)
    CHECK(std::filesystem::exists(span[k]) == (k < vk::net::kArtifactsKept));
  CHECK(std::filesystem::exists(rife));
  CHECK_FALSE(std::filesystem::exists(forgotten));
  CHECK(std::filesystem::exists(folder / "autotune.tsv"));
  // A reuse refreshes the date: the oldest kept becomes the newest.
  vk::net::touch_artifact(span[vk::net::kArtifactsKept - 1]);
  (void)artifact("span_x2", 100, std::chrono::hours(0));
  (void)vk::net::purge_unused_artifacts(folder);
  CHECK(std::filesystem::exists(span[vk::net::kArtifactsKept - 1]));
  CHECK_FALSE(std::filesystem::exists(span[vk::net::kArtifactsKept - 2]));
}

// The driver only ever adds to its cache: past the bound, the next opening starts it over.
TEST_CASE("Backend: the driver's pipeline cache is bounded", "[vk_backend][backend]") {
  TempDir dir("pipelines");
  const std::filesystem::path cache = dir.path() / "cache";
  Journal journal;
  const vk::DeviceCaps caps =
      make_logged_backend(journal, BackendInit{.cache_dir = cache}, {.autotune = false})->context().caps();
  const std::filesystem::path file =
      cache / "vulkan" / std::format("pipelines-{:04x}-{:04x}.bin", caps.vendor_id, caps.device_id);
  const std::vector<std::byte> own = require_value(vk::net::read_file(file));
  // A file this driver accepts, of a given size: its own header, then bytes it does not know.
  const auto fill = [&](std::size_t size) {
    std::vector<std::byte> driver(own.begin(), own.begin() + 32);
    driver.resize(size - sizeof(std::uint64_t));
    require_ok(vk::net::write_file(file, vk::seal_pipeline_cache(std::move(driver))));
    REQUIRE(std::filesystem::file_size(file) == size);
  };
  fill(vk::kPipelineCacheCap);
  make_logged_backend(journal, BackendInit{.cache_dir = cache}, {.autotune = false}).reset();
  CHECK(std::filesystem::file_size(file) == vk::kPipelineCacheCap);
  CHECK_FALSE(journal.text().contains("starts over"));
  fill(vk::kPipelineCacheCap + 1);
  make_logged_backend(journal, BackendInit{.cache_dir = cache}, {.autotune = false}).reset();
  CHECK(std::filesystem::file_size(file) == own.size());
  CHECK(journal.text().contains("starts over"));
}

// A network built and checked in memory serves even when the cache cannot be written (disk full, read-only
// folder): load() takes it from the store, instead of losing the stage for the session.
TEST_CASE("Backend: an artifact that cannot be written still loads", "[vk_backend][backend]") {
  TempDir dir("unwritable");
  const std::filesystem::path cache = dir.path() / "cache";
  std::filesystem::create_directories(cache);
  std::ofstream(cache / "vulkan") << "a file where the folder should be";  // refused even to root
  Journal journal;
  auto backend = make_logged_backend(journal, BackendInit{.cache_dir = cache}, {.autotune = false});
  const ModelSpec model = write_model(dir.path(), "span_fp32", span_model(false), TensorType::F32);
  Progress progress;
  auto artifact = backend->build(model, shapes(12, 16), progress);
  REQUIRE(artifact.has_value());
  CHECK_FALSE(std::filesystem::exists(artifact->path));
  CHECK(journal.text().contains("engine not kept on disk"));
  CHECK(backend->load(*artifact).has_value());
  // Taken by that load: the next opening of the chain builds it again, as the log says.
  CHECK(journal.text().contains("built again at the next opening"));
  const Artifact again = require_value(backend->build(model, shapes(12, 16), progress));
  CHECK_FALSE(again.reused);
}

// The first opening of a network waits for the driver above all: a stop asked while it compiles the pipelines
// of the layer checks ends the build there. The bar moves from the first pipeline to the gate.
TEST_CASE("Backend: a build stops while its pipelines are created", "[vk_backend][backend]") {
  TempDir dir("pipelines");
  auto backend = make_backend(dir.path() / "cache", {.autotune = true});
  if (!backend->profile().target.f16_storage) SKIP("no float16 storage");
  const ModelSpec model = write_model(dir.path(), "span_stop", span_model(true), TensorType::F16);
  std::stop_source stop;
  std::vector<std::string> stages;
  std::vector<float> fractions;
  Progress progress{.report =
                        [&](float fraction, const std::string& stage) {
                          stages.push_back(stage.substr(0, stage.find(':')));
                          fractions.push_back(fraction);
                          if (stages.back() == "pipelines") stop.request_stop();
                        },
                    .stop = stop.get_token()};
  require_refusal(backend->build(model, shapes(64, 64), progress), RefusalCode::Cancelled);
  CHECK_FALSE(std::ranges::contains(stages, "kernels"));

  stages.clear();
  fractions.clear();
  progress.stop = {};
  (void)require_value(backend->build(model, shapes(64, 64), progress));
  CHECK(std::ranges::contains(stages, "pipelines"));
  CHECK(std::ranges::contains(stages, "gate"));
  CHECK(std::ranges::is_sorted(fractions));
  CHECK(fractions.back() == 1.0F);
}

// A GPU memory filled for a moment, by a game for instance, during the first opening of a network: the checks
// cannot be played, and what they decide for lack of memory only serves this playback.
TEST_CASE("Backend: a gate short of memory does not keep the reference kernels", "[vk_backend][backend]") {
  const bool layers = GENERATE(false, true);  // the memory is missing during the layer checks, or the gate
  INFO((layers ? "layer checks" : "end-to-end gate"));
  TempDir dir("gate-memory");
  const std::filesystem::path cache = dir.path() / "cache";
  Journal journal;
  auto backend = make_logged_backend(journal, BackendInit{.cache_dir = cache}, {.autotune = true});
  if (!backend->profile().target.f16_storage) SKIP("no float16 storage");
  const ModelSpec model = write_model(dir.path(), "span_memory", span_model(true), TensorType::F16);
  constexpr std::uint32_t kAll = 1'000'000;
  Progress progress{.report = [&](float, const std::string& stage) {
    if (stage == "lowered") backend->context().fail_next_submits(layers ? 0 : kAll);
  }};
  if (layers) backend->context().fail_next_submits(kAll);
  const Artifact first = require_value(backend->build(model, shapes(64, 64), progress));
  backend->context().fail_next_submits(0);
  INFO(journal.text());
  CHECK(backend->load(first).has_value());

  auto next = make_backend(cache, {.autotune = true});
  const Artifact again = build(*next, model, shapes(64, 64));
  CHECK_FALSE(again.reused);
  const vk::net::ArtifactData data =
      require_value(vk::net::deserialize(require_value(vk::net::read_file(again.path))));
  CHECK(data.choices != require_value(vk::net::reference_choices(data.graph, next->profile().target)));
  CHECK(build(*next, model, shapes(64, 64)).reused);
}

// The float twin takes about twice the memory of the network: it lacks some first. The gate then compares
// with the reference kernels, a wider rule: what it lets through is judged again once the memory is back, and
// a card where the twin never fits does not build at every opening.
TEST_CASE("Backend: a float twin short of memory is judged again at the next opening",
          "[vk_backend][backend]") {
  TempDir dir("twin-memory");
  Journal journal;
  auto backend =
      make_logged_backend(journal, BackendInit{.cache_dir = dir.path() / "cache"}, {.autotune = true});
  if (!backend->profile().target.f16_storage) SKIP("no float16 storage");
  const ModelSpec model = write_model(dir.path(), "span_twin", span_model(true), TensorType::F16);
  const auto unjudged = [](const Artifact& artifact) {
    return require_value(vk::net::deserialize(require_value(vk::net::read_file(artifact.path)))).unjudged;
  };
  // The first submission of the twin.
  Progress short_twin{.report = [&](float, const std::string& stage) {
    if (stage == "lowered") backend->context().fail_next_submits(1);
  }};
  const Artifact first = require_value(backend->build(model, shapes(64, 64), short_twin));
  INFO(journal.text());
  REQUIRE(journal.text().contains("gate judged without the float computation"));
  CHECK(unjudged(first) == 1);

  SECTION("the memory is back") {
    const Artifact again = build(*backend, model, shapes(64, 64));
    CHECK_FALSE(again.reused);
    CHECK(unjudged(again) == 0);
    CHECK(build(*backend, model, shapes(64, 64)).reused);
  }
  SECTION("the twin never fits") {
    int builds = 0;
    while (builds < 10 && !require_value(backend->build(model, shapes(64, 64), short_twin)).reused) ++builds;
    CHECK(builds == 3);
  }
}

TEST_CASE("Backend: an artifact whose program changed goes through the gate again at load (A45-13)",
          "[vk_backend][backend]") {
  TempDir dir("gate");
  Journal journal;
  auto backend = make_logged_backend(journal, {.cache_dir = dir.path() / "cache"},
                                     {.autotune = true, .tuner = {.warmup = 1, .passes = 1, .repeats = 1}});
  const bool half = backend->profile().target.f16_storage;
  const ModelSpec model =
      write_model(dir.path(), "span_gate", span_model(half), half ? TensorType::F16 : TensorType::F32);
  const Artifact artifact = build(*backend, model, shapes(12, 16));
  // The gate reports in the log when it passes, when it falls back or when it cannot be played.
  const auto gates = [&] {
    const std::string text = journal.text();
    std::size_t count = 0;
    for (const std::string_view mark : {"end-to-end gate", "gate judged", "too far from the reference"}) {
      for (std::size_t at = text.find(mark); at != std::string::npos; at = text.find(mark, at + 1)) ++count;
    }
    return count;
  };
  const std::size_t built = gates();
  CHECK(built >= 1);
  // Loaded as it was built: the gate does not replay.
  (void)require_value(backend->load(artifact));
  CHECK(gates() == built);
  // As after an update that changes the lowering without changing the version: the stored program is no
  // longer the one the lowering redoes.
  const std::vector<std::byte> bytes = require_value(vk::net::read_file(artifact.path));
  vk::net::ArtifactData changed = require_value(vk::net::deserialize(bytes));
  changed.dispatches.front().groups[0] += 1;
  require_ok(vk::net::write_file(artifact.path, vk::net::serialize(changed)));
  (void)require_value(backend->load(artifact));
  CHECK(gates() > built);
  CHECK(journal.text().find("program rebuilt differently") != std::string::npos);
  // Rewritten for the program that serves: the next load has nothing to redo.
  const std::vector<std::byte> rewritten = require_value(vk::net::read_file(artifact.path));
  const std::size_t replayed = gates();
  (void)require_value(backend->load(artifact));
  CHECK(gates() == replayed);
  CHECK(require_value(vk::net::read_file(artifact.path)) == rewritten);
}

// The gate's lines are only written at build time: a network read back from the cache says in the log of
// each session which kernels its build kept (E60-02). The reference build keeps the reference everywhere.
TEST_CASE("Backend: a network read from the cache says its kernels in the log (E60-02)",
          "[vk_backend][backend]") {
  TempDir dir("reused-log");
  Journal journal;
  auto backend = make_logged_backend(
      journal, BackendInit{.cache_dir = dir.path() / "cache", .trials = kReferenceKernels}, {});
  const bool half = backend->profile().target.f16_storage;
  const ModelSpec model =
      write_model(dir.path(), "span_reused", span_model(half), half ? TensorType::F16 : TensorType::F32);
  const Artifact first = build(*backend, model, shapes(12, 16));
  CHECK_FALSE(first.reused);
  CHECK_FALSE(journal.text().contains("engine read from the cache"));
  const Artifact again = build(*backend, model, shapes(12, 16));
  REQUIRE(again.reused);
  const vk::net::ArtifactData data =
      require_value(vk::net::deserialize(require_value(vk::net::read_file(again.path))));
  CHECK(journal.text().contains(
      std::format("span_reused: engine read from the cache, {0} of {0} nodes at their reference kernel",
                  data.choices.size())));
}

// The reference of the native kernel verdict (kReferenceKernels): a separate cache, the direct kernels, the
// same output as the interpreter; the host copies of KernelOps (write_tensor, read_tensor) make the round
// trip.
TEST_CASE("Backend: reference of the kernel verdict and host copies of the tensors",
          "[vk_backend][backend]") {
  TempDir dir("reference");
  Journal journal;
  auto backend = make_logged_backend(
      journal, BackendInit{.cache_dir = dir.path() / "cache", .trials = kReferenceKernels}, {});
  const bool half = backend->profile().target.f16_storage;
  const TensorType type = half ? TensorType::F16 : TensorType::F32;
  const ModelSpec model = write_model(dir.path(), "span_ref", span_model(half), type);
  Progress progress;
  const Artifact artifact = require_value(backend->build(model, shapes(20, 28), progress));
  CHECK(artifact.path.parent_path() == dir.path() / "cache" / "reference" / "vulkan");
  CHECK_FALSE(std::filesystem::exists(dir.path() / "cache" / "reference" / "vulkan" / "autotune.tsv"));
  auto engine = require_value(backend->load(artifact));

  const kirari::lower::Value x =
      test_values(half ? kirari::lower::DataType::F16 : kirari::lower::DataType::F32, {1, 3, 20, 28}, 11);
  auto in = require_value(backend->alloc_tensor(type, Shape{{1, 3, 20, 28}}));
  auto out = require_value(backend->alloc_tensor(type, Shape{{1, 3, 40, 56}}));
  kernels::RgbImage image(28, 20);
  for (std::size_t c = 0; c < 3; ++c)
    std::copy_n(x.f.begin() + static_cast<std::ptrdiff_t>(c * 560), 560, image.planes[c].data.begin());
  const std::vector<std::byte> sent = rgb_bytes(image, type);
  KernelOps& ops = *backend->kernels();
  require_ok(ops.write_tensor(in->tensor(), sent));
  std::vector<std::byte> back(sent.size());
  require_ok(ops.read_tensor(in->tensor(), back));
  CHECK(back == sent);
  // A wrong size is refused without a copy.
  std::vector<std::byte> short_read(sent.size() - 2);
  require_refusal(ops.read_tensor(in->tensor(), short_read), RefusalCode::ShapeInvalid);

  std::array inputs{in->tensor()};
  std::array outputs{out->tensor()};
  require_ok(backend->enqueue(*engine, inputs, outputs));
  std::vector<std::byte> result((half ? 2U : 4U) * 3 * 40 * 56);
  require_ok(ops.read_tensor(out->tensor(), result));
  const kernels::RgbImage got = rgb_from(result, 56, 40, type);
  const vk::net::BuildRequest request{
      .onnx = model.onnx_path, .model_id = model.id, .input_shape = {1, 3, 20, 28}, .fp16 = half};
  const kirari::lower::Graph graph =
      require_value(vk::net::prepare_graph(request, backend->profile().target));
  const std::vector<kirari::lower::NamedValue> named{{"input", x}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, named);
  kirari::lower::Value got_value{.type = want[0].type, .dims = want[0].dims};
  for (const auto& p : got.planes) got_value.f.insert(got_value.f.end(), p.data.begin(), p.data.end());
  require_close(got_value, want[0], half ? kFp16 : kFp32, "reference SPAN");
}

// The end of a chain gives back the ring of the screen right after the drain: whatever its last submission
// writes must be written by then, however slow the GPU.
TEST_CASE("Backend: the drain waits for the end of the queued work", "[vk_backend][backend]") {
  TempDir dir("drain");
  auto backend = make_backend(dir.path());
  vk::VkContext& context = backend->context();
  auto gate = require_value(vk::TimelineSemaphore::create(context, 0));
  const kernels::RgbImage image = synthetic_rgb(32, 16, 3);
  auto in = rgb_tensor(*backend, 32, 16, TensorType::F32);
  auto out = rgb_tensor(*backend, 32, 16, TensorType::F32);
  write_tensor(*backend, in->tensor(), rgb_bytes(image, TensorType::F32));
  require_ok(backend->wait(Fence{.handle = reinterpret_cast<std::uintptr_t>(gate.handle()), .value = 1}));
  require_ok(backend->kernels()->resample(in->tensor(), kernels::Filter::Area, out->tensor()));
  const Fence done = require_value(backend->signal());
  bool signalled = false;
  std::jthread gpu([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    signalled = gate.signal(1).has_value();
  });
  backend->drain();
  require_ok(context.wait_on_host({.semaphore = vk::detail::to_semaphore(done.handle), .value = done.value},
                                  std::chrono::nanoseconds::zero()));
  gpu.join();
  CHECK(signalled);
}
