// Fused RIFE end to end on the Vulkan backend, as a hidden test (a real RIFE read in place, a few seconds on
// a GPU, minutes on lavapipe): the derived manifest (onnx/rife_split.h) built and loaded, against the whole
// RIFE on the same backend, on a pair of shifted synthetic images: image PSNR of at least 50 dB, and of at
// least 55 dB against the interpreter in float, which shares no kernel with the engine, also at 1024 × 576;
// the motion variant, replayed through the reference warp against the whole RIFE's image. ci.yml runs it,
// when started by hand, on the downloaded models; without a model it is skipped. And the encoding kept from
// one call to the next (same pair at another instant, following pair), bit for bit against the chain that
// encodes everything.
//   kirari_vk_backend_tests "[.rife_fused]"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "fused_reference.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "onnx/rife_split.h"
#include "worse.h"

namespace kirari::gpu::vk::test {
namespace {

using kirari::test::worse;

namespace fs = std::filesystem;

// A synthetic anime drawing: flat areas, gradient, one sharp line; shift moves it to the right. A single
// line: a periodic grid of lines shifted by 6 pixels makes the flow ambiguous, and the slightest rounding
// there changes the output by several dB from 128 × 256 on (32 dB at 1024 × 576, all in float).
kernels::RgbImage drawing(int h, int w, int shift) {
  kernels::RgbImage image;
  for (int c = 0; c < 3; ++c) {
    kernels::PlaneF plane(w, h, 0.0F);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const int u = std::max(0, x - shift);
        float v = 0.25F + 0.1F * static_cast<float>(c);
        if (u > w / 3 && u < 2 * w / 3 && y > h / 4) v = 0.7F - 0.1F * static_cast<float>(c);
        if (y > h / 2) v += 0.25F * static_cast<float>(u) / static_cast<float>(w);
        if (std::abs(u + 2 * y - w) < 2) v = 0.05F;
        plane.at(x, y) = std::clamp(v, 0.F, 1.F);
      }
    }
    image.planes[static_cast<std::size_t>(c)] = std::move(plane);
  }
  return image;
}

ShapeSet fixed(const Shape& shape) {
  return {.min = shape, .opt = shape, .max = shape};
}

ModelSpec spec_of(const fs::path& file) {
  auto sha = core::sha256_file(file);
  REQUIRE(sha);
  return {.id = file.stem().string(), .onnx_path = file, .sha256 = *sha, .precision = TensorType::F16};
}

void compare_chain(const std::string& file, bool motion, int h = 64, int w = 128) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / file;
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  TempDir dir("kirari-rife-fused-vk");
  std::unique_ptr<VulkanBackend> backend = make_backend(dir.path() / "cache", {.profile_dispatches = true});
  if (!backend->capabilities().rife_fused) SKIP("device without 16-bit storage");
  const Shape input_shape{.dims = {1, 11, h, w}};
  Progress progress;
  const auto manifest = onnx::derive_rife_fused(
      onnx, dir.path(), h, w, motion ? onnx::RifeFusedOutput::Motion : onnx::RifeFusedOutput::Image);
  REQUIRE(manifest);
  auto fused_artifact = backend->build(spec_of(*manifest), fixed(input_shape), progress);
  if (!fused_artifact) FAIL(fused_artifact.error().detail);
  auto fused = backend->load(*fused_artifact);
  if (!fused) FAIL(fused.error().detail);

  // The whole RIFE, reference of the image; the motion variant is compared with it through the reference
  // warp.
  auto whole_artifact = backend->build(spec_of(onnx), fixed(input_shape), progress);
  if (!whole_artifact) FAIL(whole_artifact.error().detail);
  auto whole = backend->load(*whole_artifact);
  if (!whole) FAIL(whole.error().detail);

  auto a = rgb_tensor(*backend, w, h, TensorType::F16);
  auto b = rgb_tensor(*backend, w, h, TensorType::F16);
  write_tensor(*backend, a->tensor(), rgb_bytes(drawing(h, w, 0), TensorType::F16));
  write_tensor(*backend, b->tensor(), rgb_bytes(drawing(h, w, 6), TensorType::F16));
  auto input = backend->alloc_tensor(TensorType::F16, input_shape);
  REQUIRE(input);
  REQUIRE(backend->kernels()->rife_input(a->tensor(), b->tensor(), 0.5F, (*input)->tensor()));
  const std::array inputs{(*input)->tensor()};

  // Every pipeline of the engine exists before its first frame.
  const std::size_t ready = backend->pipelines().size();
  const auto run = [&](Engine& engine, int planes) {
    auto out = rgb_tensor(*backend, w, h, TensorType::F16, planes);
    std::unique_ptr<TensorBuffer> mask;
    std::vector<Tensor> all{out->tensor()};
    if (planes == 4) {
      mask = rgb_tensor(*backend, w, h, TensorType::F16, 1);
      all.push_back(mask->tensor());
    }
    for (int i = 0; i < 2; ++i) REQUIRE(backend->enqueue(engine, inputs, all));  // the second replays
    return planes_from(read_tensor(*backend, out->tensor(), static_cast<std::size_t>(planes * h * w * 2)), w,
                       h, planes, TensorType::F16);
  };
  if (motion) {
    // The flow and the mask of the fused path, replayed through the reference warp on a and b: the whole
    // RIFE's image.
    auto flow_out = rgb_tensor(*backend, w, h, TensorType::F16, 4);
    auto mask_out = rgb_tensor(*backend, w, h, TensorType::F16, 1);
    std::array outputs{flow_out->tensor(), mask_out->tensor()};
    REQUIRE(backend->enqueue(**fused, inputs, outputs));
    CHECK(backend->pipelines().size() == ready);
    const auto flow =
        planes_from(read_tensor(*backend, flow_out->tensor(), static_cast<std::size_t>(4 * h * w * 2)), w, h,
                    4, TensorType::F16);
    const auto mask =
        planes_from(read_tensor(*backend, mask_out->tensor(), static_cast<std::size_t>(h * w * 2)), w, h, 1,
                    TensorType::F16);
    float largest = 0.0F;
    for (const auto& plane : flow)
      for (const float v : plane.data) largest = std::max(largest, std::abs(v));
    CHECK(largest < 64.0F);
    const kernels::RgbImage first = stored(drawing(h, w, 0), TensorType::F16);
    const kernels::RgbImage second = stored(drawing(h, w, 6), TensorType::F16);
    const auto replayed = motion_image({first.planes.begin(), first.planes.end()},
                                       {second.planes.begin(), second.planes.end()}, flow, mask[0], false);
    const double psnr = planes_psnr(replayed, run(**whole, 3));
    WARN(file << " motion: PSNR " << psnr << " dB, the reference warp against the whole RIFE");
    CHECK(psnr >= 55.0);  // 67.5 dB measured under lavapipe; inverted mask: 39 dB, inverted flow: 20 dB
    return;
  }
  const auto want = run(**whole, 3);
  const auto got = run(**fused, 3);
  CHECK(backend->pipelines().size() == ready);
  check_steps_timed(*backend, "RIFE, ", "fused RIFE engine");
  double square = 0.0;
  double worst = 0.0;
  std::size_t count = 0;
  for (std::size_t c = 0; c < 3; ++c) {
    for (std::size_t i = 0; i < want[c].data.size(); ++i) {
      const double d = static_cast<double>(got[c].data[i]) - static_cast<double>(want[c].data[i]);
      square += d * d;
      worst = worse(worst, std::abs(d));
      ++count;
    }
  }
  const double mse = square / static_cast<double>(count);
  const double psnr = mse == 0.0 ? 200.0 : 10.0 * std::log10(1.0 / mse);
  WARN(file << ": PSNR " << psnr << " dB against the whole RIFE, maximal deviation " << worst);
  CHECK(psnr >= 50.0);
  // Against a reference that goes through no Vulkan kernel: the interpreter, in float, on the input as
  // rife_input wrote it.
  const auto fed =
      planes_from(read_tensor(*backend, (*input)->tensor(), static_cast<std::size_t>(11 * h * w * 2)), w, h,
                  11, TensorType::F16);
  const double fidelity = planes_psnr(got, interpreter_planes(onnx, {fed}, h, w, 3));
  WARN(file << ": PSNR " << fidelity << " dB against the interpreter in float");
  CHECK(fidelity >= 55.0);
}

// The encoding kept from one call to the next (next_times_only, next_pair_follows) gives the exact bytes of a
// chain that encodes everything at each call: three images, their three pairs in two input buffers in turn,
// two instants for the first ones, on the image variant and the motion variant.
void kept_encoding_is_exact(const std::string& file, bool motion) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / file;
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  TempDir dir("kirari-rife-fused-encode-vk");
  std::unique_ptr<VulkanBackend> backend = make_backend(dir.path() / "cache");
  if (!backend->capabilities().rife_fused) SKIP("device without 16-bit storage");
  constexpr int h = 64;
  constexpr int w = 128;
  const Shape input_shape{.dims = {1, 11, h, w}};
  Progress progress;
  const auto manifest = onnx::derive_rife_fused(
      onnx, dir.path(), h, w, motion ? onnx::RifeFusedOutput::Motion : onnx::RifeFusedOutput::Image);
  REQUIRE(manifest);
  auto artifact = backend->build(spec_of(*manifest), fixed(input_shape), progress);
  if (!artifact) FAIL(artifact.error().detail);
  auto loaded = backend->load(*artifact);
  if (!loaded) FAIL(loaded.error().detail);
  auto* fused = dynamic_cast<RifeFusedEngine*>(loaded->get());
  REQUIRE(fused != nullptr);

  // Smaller than the input: black around them.
  constexpr int frame_h = 50;
  constexpr int frame_w = 112;
  std::array<std::unique_ptr<TensorBuffer>, 3> images;
  for (std::size_t i = 0; i < images.size(); ++i) {
    images[i] = rgb_tensor(*backend, frame_w, frame_h, TensorType::F16);
    write_tensor(*backend, images[i]->tensor(),
                 rgb_bytes(drawing(frame_h, frame_w, 4 * static_cast<int>(i)), TensorType::F16));
  }
  std::array<std::unique_ptr<TensorBuffer>, 2> inputs;
  for (auto& input : inputs) {
    auto made = backend->alloc_tensor(TensorType::F16, input_shape);
    REQUIRE(made);
    input = std::move(*made);
  }
  const int planes = motion ? 4 : 3;
  auto out = rgb_tensor(*backend, w, h, TensorType::F16, planes);
  auto mask = rgb_tensor(*backend, w, h, TensorType::F16, 1);
  std::vector<Tensor> outs{out->tensor()};
  if (motion) outs.push_back(mask->tensor());
  const auto read = [&] {
    std::vector<std::byte> bytes =
        read_tensor(*backend, out->tensor(), static_cast<std::size_t>(planes * h * w * 2));
    if (motion) {
      const std::vector<std::byte> m =
          read_tensor(*backend, mask->tensor(), static_cast<std::size_t>(h * w * 2));
      bytes.insert(bytes.end(), m.begin(), m.end());
    }
    return bytes;
  };
  // One call: the pair (first, the next one) in buffer buffer at instant t; whole rewrites everything, or if
  // placed leaves the frames where they are, otherwise rife_time only writes the instant.
  enum class Say { Nothing, TimesOnly, Follows };
  bool placed = false;
  const auto call = [&](std::size_t first, std::size_t buffer, float t, bool whole, Say say) {
    const Tensor& input = inputs[buffer]->tensor();
    if (whole) {
      const Tensor &a = images[first]->tensor(), &b = images[(first + 1) % images.size()]->tensor();
      REQUIRE((placed ? backend->kernels()->rife_frames(a, b, t, input)
                      : backend->kernels()->rife_input(a, b, t, input)));
    } else {
      REQUIRE(backend->kernels()->rife_time(input, t));
    }
    if (say == Say::TimesOnly) fused->next_times_only();
    if (say == Say::Follows) fused->next_pair_follows();
    const std::array ins{input};
    REQUIRE(backend->enqueue(*fused, ins, outs));
    return read();
  };

  // Everything encoded at each call: the reference.
  const auto want_a = call(0, 0, 0.25F, true, Say::Nothing);
  const auto want_b = call(0, 0, 0.75F, true, Say::Nothing);
  const auto want_c = call(1, 1, 0.5F, true, Say::Nothing);
  const auto want_d = call(1, 1, 0.25F, true, Say::Nothing);
  const auto want_e = call(2, 0, 0.5F, true, Say::Nothing);
  // The same path keeping the encoding: the pair when cold, the instant alone, the following pair, the
  // instant alone, the following pair.
  for (const bool in_place : {false, true}) {
    CAPTURE(in_place);
    placed = in_place;
    const RifeFusedEngine::Ring::Counts before = fused->encode_counts();
    CHECK(call(0, 0, 0.25F, true, Say::Nothing) == want_a);
    CHECK(call(0, 0, 0.75F, false, Say::TimesOnly) == want_b);
    CHECK(call(1, 1, 0.5F, true, Say::Follows) == want_c);
    CHECK(call(1, 1, 0.25F, false, Say::TimesOnly) == want_d);
    CHECK(call(2, 0, 0.5F, true, Say::Follows) == want_e);
    const RifeFusedEngine::Ring::Counts after = fused->encode_counts();
    CHECK(after.all - before.all == 1);
    CHECK(after.last - before.last == 2);
    CHECK(after.none - before.none == 2);
  }
  const RifeFusedEngine::Ring::Counts after = fused->encode_counts();
  CHECK(want_a != want_b);  // the instant does change the output

  // An instant announced on an input other than the last call's, then a pair that follows a refused call:
  // everything is encoded, nothing wrong.
  CHECK(call(1, 1, 0.5F, true, Say::TimesOnly) == want_c);
  const std::array ins{inputs[0]->tensor()};
  std::array input_as_output{inputs[1]->tensor()};
  CHECK_FALSE(backend->enqueue(*fused, ins, input_as_output));
  CHECK(call(2, 0, 0.5F, true, Say::Follows) == want_e);
  const RifeFusedEngine::Ring::Counts end = fused->encode_counts();
  CHECK(end.all - after.all == 2);
  CHECK(end.last == after.last);
  CHECK(end.none == after.none);
}

}  // namespace

TEST_CASE("Fused RIFE: the encoding reused from one call to the next renders the same bytes",
          "[vk_backend][.rife_fused]") {
  SECTION("4.22 lite, image") {
    kept_encoding_is_exact("rife_v4.22_lite.onnx", false);
  }
  SECTION("4.22 lite, motion") {
    kept_encoding_is_exact("rife_v4.22_lite.onnx", true);
  }
  SECTION("4.25, motion") {  // the playback path under Vulkan (chain_rife.cpp, vulkan_motion)
    kept_encoding_is_exact("rife_v4.25.onnx", true);
  }
  SECTION("4.25, image") {
    kept_encoding_is_exact("rife_v4.25.onnx", false);
  }
}

TEST_CASE("Fused RIFE: the Vulkan chain against the whole RIFE", "[vk_backend][.rife_fused]") {
  SECTION("4.22 lite, image") {
    compare_chain("rife_v4.22_lite.onnx", false);
  }
  SECTION("4.22 lite, motion") {
    compare_chain("rife_v4.22_lite.onnx", true);
  }
  SECTION("4.25, image") {
    compare_chain("rife_v4.25.onnx", false);
  }
  SECTION("4.25, motion") {  // the playback path under Vulkan (chain_rife.cpp, vulkan_motion)
    compare_chain("rife_v4.25.onnx", true);
  }
  // A size where the blocks work on hundreds of thousands of pixels, as in playback.
  SECTION("4.25, motion, 1024 × 576") {
    compare_chain("rife_v4.25.onnx", true, 576, 1024);
  }
  SECTION("4.25, image, 1024 × 576") {
    compare_chain("rife_v4.25.onnx", false, 576, 1024);
  }
}

TEST_CASE("Vulkan RIFE: the fused one is offered as soon as there is 16-bit storage",
          "[vk_backend][rife_fused]") {
  TempDir dir("kirari-rife-fused-caps");
  auto backend = make_backend(dir.path() / "cache");
  CHECK(backend->capabilities().rife_fused == backend->profile().target.f16_storage);
}

}  // namespace kirari::gpu::vk::test
