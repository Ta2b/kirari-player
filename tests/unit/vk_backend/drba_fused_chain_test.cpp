// Fused DistilDRBA end to end on the Vulkan backend, as a hidden test (the real DistilDRBA v2 lite read in
// place; minutes on lavapipe): the derived manifest (onnx/drba_split.h) built and loaded, against the whole
// DistilDRBA on the same backend, on three shifted synthetic images, on both sides of the middle image (tau
// 0.5 and 1.25): PSNR of at least 50 dB; the motion variant, replayed through the reference warp against the
// whole DistilDRBA's image. Also against the interpreter in float, which shares no kernel with the engine: at
// least 55 dB. ci.yml runs it, when started by hand, on the downloaded model; without a model it is skipped.
//   kirari_vk_backend_tests "[.drba_fused]"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "fused_reference.h"
#include "gpu/vulkan/backend/nets/drba/fused_engine.h"
#include "onnx/drba_split.h"
#include "onnx/model_source.h"
#include "onnx/onnx_dims.h"
#include "worse.h"

namespace kirari::gpu::vk::test {
namespace {

using kirari::test::worse;

namespace fs = std::filesystem;

// A synthetic anime drawing: flat areas, gradient, sharp lines; shift moves it to the right.
std::vector<kernels::PlaneF> drawing(int h, int w, int shift) {
  std::vector<kernels::PlaneF> planes;
  for (int c = 0; c < 3; ++c) {
    kernels::PlaneF plane(w, h, 0.0F);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const int u = std::max(0, x - shift);
        float v = 0.25F + 0.1F * static_cast<float>(c);
        if (u > w / 3 && u < 2 * w / 3 && y > h / 4) v = 0.7F - 0.1F * static_cast<float>(c);
        if (y > h / 2) v += 0.25F * static_cast<float>(u) / static_cast<float>(w);
        if ((u + 2 * y) % 37 < 2) v = 0.05F;
        plane.at(x, y) = std::clamp(v, 0.F, 1.F);
      }
    }
    planes.push_back(std::move(plane));
  }
  return planes;
}

// A pair in 7 planes, like rife_input: the first image, the second, tau / 2.
std::vector<kernels::PlaneF> pair_of(const std::vector<kernels::PlaneF>& a,
                                     const std::vector<kernels::PlaneF>& b, int h, int w, float tau) {
  std::vector<kernels::PlaneF> planes(a);
  planes.insert(planes.end(), b.begin(), b.end());
  planes.emplace_back(w, h, tau / 2.0F);
  return planes;
}

ShapeSet fixed(const Shape& shape) {
  return {.min = shape, .opt = shape, .max = shape};
}

ModelSpec spec_of(const fs::path& file) {
  auto sha = core::sha256_file(file);
  REQUIRE(sha);
  return {.id = file.stem().string(), .onnx_path = file, .sha256 = *sha, .precision = TensorType::F16};
}

}  // namespace

TEST_CASE("Fused DistilDRBA: the Vulkan chain against the whole DistilDRBA", "[vk_backend][.drba_fused]") {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  // Without matrices too: X_1 and X_2 are written in Nhwc16 there by their glue, as with them. Block 2 summed
  // in float16 (default with matrices, like the tail of the native CUDA kernel) or under the strict gate;
  // without matrices, the strict gate alone: the combination is not generated rather than skipped, because
  // the fused engines step of ci.yml refuses any skipped case.
  const auto [trials, sums16] = GENERATE(table<std::uint32_t, bool>({
      {0U, false},
      {0U, true},
      {kTrialVkNoMatrix, false},
  }));
  CAPTURE(trials, sums16);
  TempDir dir("kirari-drba-fused-vk");
  std::unique_ptr<VulkanBackend> backend =
      make_backend(dir.path() / "cache", {.profile_dispatches = true, .drba_tail_strict = !sums16}, trials);
  if (!backend->capabilities().drba_fused) SKIP("device without 16-bit storage");
  constexpr int h = 64;
  constexpr int w = 128;
  const Shape input_shape{.dims = {1, 7, h, w}};
  Progress progress;
  const auto manifest = onnx::derive_drba_fused(onnx, dir.path(), h, w);
  REQUIRE(manifest);
  auto fused_artifact = backend->build(spec_of(*manifest), fixed(input_shape), progress);
  if (!fused_artifact) FAIL(fused_artifact.error().detail);
  auto fused = backend->load(*fused_artifact);
  if (!fused) FAIL(fused.error().detail);
  REQUIRE((*fused)->input_names().size() == 2);
  // The whole DistilDRBA, with dimensions fixed as the player loads it (two inputs: frozen).
  const auto bytes = onnx::read_onnx_bytes(onnx);
  REQUIRE(bytes);
  const std::vector<onnx::NamedDim> dims{{"H", h}, {"W", w}};
  const auto static_bytes = onnx::with_fixed_dims(*bytes, dims);
  REQUIRE(static_bytes);
  const fs::path static_onnx = dir.path() / "distil_drba_v2_lite-fixe.onnx";
  {
    std::ofstream out(static_onnx, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(static_bytes->data()),
              static_cast<std::streamsize>(static_bytes->size()));
  }
  auto whole_artifact = backend->build(spec_of(static_onnx), fixed(input_shape), progress);
  if (!whole_artifact) FAIL(whole_artifact.error().detail);
  auto whole = backend->load(*whole_artifact);
  if (!whole) FAIL(whole.error().detail);

  const auto img0 = drawing(h, w, 0);
  const auto img1 = drawing(h, w, 4);
  const auto img2 = drawing(h, w, 8);
  auto in01 = rgb_tensor(*backend, w, h, TensorType::F16, 7);
  auto in12 = rgb_tensor(*backend, w, h, TensorType::F16, 7);
  const std::array inputs{in01->tensor(), in12->tensor()};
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
  // Every pipeline of the engine exists before its first frame, in the motion variant that the player takes.
  const std::size_t ready = backend->pipelines().size();
  (void)run(**fused, 4);
  CHECK(backend->pipelines().size() == ready);
  // Times-only call: the same images at another instant, announced by next_times_only: no image encoded.
  const auto times_only = [&](float tau) {
    write_tensor(*backend, in01->tensor(), planes_bytes(pair_of(img0, img1, h, w, tau), TensorType::F16));
    write_tensor(*backend, in12->tensor(), planes_bytes(pair_of(img1, img2, h, w, tau), TensorType::F16));
    auto out = rgb_tensor(*backend, w, h, TensorType::F16, 3);
    std::array all{out->tensor()};
    (*fused)->next_times_only();
    REQUIRE(backend->enqueue(**fused, inputs, all));
    return planes_from(read_tensor(*backend, out->tensor(), static_cast<std::size_t>(3 * h * w * 2)), w, h, 3,
                       TensorType::F16);
  };
  for (const auto& [tau, reuse] :
       {std::pair{0.5F, false}, std::pair{1.25F, false}, std::pair{0.75F, true}, std::pair{0.25F, true}}) {
    write_tensor(*backend, in01->tensor(), planes_bytes(pair_of(img0, img1, h, w, tau), TensorType::F16));
    write_tensor(*backend, in12->tensor(), planes_bytes(pair_of(img1, img2, h, w, tau), TensorType::F16));
    const auto want = run(**whole, 3);
    const auto got = reuse ? times_only(tau) : run(**fused, 3);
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
    WARN("tau " << tau << (reuse ? " (times only)" : "") << ": PSNR " << psnr
                << " dB against the whole DistilDRBA, maximal deviation " << worst);
    CHECK(psnr >= 50.0);
    if (!reuse) {
      // Against a reference that goes through no Vulkan kernel: the interpreter, in float.
      const auto reference = interpreter_planes(
          static_onnx, {pair_of(img0, img1, h, w, tau), pair_of(img1, img2, h, w, tau)}, h, w, 3);
      const double fidelity = planes_psnr(got, reference);
      WARN("tau " << tau << ": PSNR " << fidelity << " dB against the interpreter in float");
      CHECK(fidelity >= 55.0);
    }
  }
  // The motion variant, at tau 0.5: the flow and the mask of the final warp, replayed through the reference
  // warp (the centre image through flow 0-1 and the mask, the side one through flow 2-3, like
  // interpolate_drba_motion), against the whole DistilDRBA's image.
  write_tensor(*backend, in01->tensor(), planes_bytes(pair_of(img0, img1, h, w, 0.5F), TensorType::F16));
  write_tensor(*backend, in12->tensor(), planes_bytes(pair_of(img1, img2, h, w, 0.5F), TensorType::F16));
  auto flow_out = rgb_tensor(*backend, w, h, TensorType::F16, 4);
  auto mask_out = rgb_tensor(*backend, w, h, TensorType::F16, 1);
  std::array outputs{flow_out->tensor(), mask_out->tensor()};
  REQUIRE(backend->enqueue(**fused, inputs, outputs));
  const auto flow =
      planes_from(read_tensor(*backend, flow_out->tensor(), static_cast<std::size_t>(4 * h * w * 2)), w, h, 4,
                  TensorType::F16);
  const auto mask =
      planes_from(read_tensor(*backend, mask_out->tensor(), static_cast<std::size_t>(h * w * 2)), w, h, 1,
                  TensorType::F16);
  float largest = 0.0F;
  for (const auto& plane : flow)
    for (const float v : plane.data) largest = std::max(largest, std::abs(v));
  CHECK(largest < 64.0F);
  const auto half = [](const std::vector<kernels::PlaneF>& image) {
    std::vector<kernels::PlaneF> out = image;
    for (kernels::PlaneF& plane : out)
      for (float& v : plane.data) v = kernels::ref::round_to_half(v);
    return out;
  };
  const auto replayed = motion_image(half(img1), half(img0), flow, mask[0], true);
  const double psnr = planes_psnr(replayed, run(**whole, 3));
  WARN("motion: PSNR " << psnr << " dB, the reference warp against the whole DistilDRBA");
  CHECK(psnr >= 55.0);  // 76.7 dB measured under lavapipe
  check_steps_timed(*backend, "DistilDRBA, ", "fused DistilDRBA engine");
}

// What a call keeps from the one before (next_times_only, next_pair_follows) gives the exact bytes of an
// engine that encodes the three images at each call: four trios in a row, so that each slot of the ring is
// written again, two instants for the first ones.
TEST_CASE("Fused DistilDRBA: the encodings reused from one call to the next render the same bytes",
          "[vk_backend][.drba_fused]") {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  const std::uint32_t trials = GENERATE(0U, kTrialVkNoMatrix);
  CAPTURE(trials);
  TempDir dir("kirari-drba-fused-encode-vk");
  std::unique_ptr<VulkanBackend> backend = make_backend(dir.path() / "cache", {}, trials);
  if (!backend->capabilities().drba_fused) SKIP("device without 16-bit storage");
  constexpr int h = 64;
  constexpr int w = 128;
  Progress progress;
  const auto manifest = onnx::derive_drba_fused(onnx, dir.path(), h, w);
  REQUIRE(manifest);
  auto artifact = backend->build(spec_of(*manifest), fixed(Shape{.dims = {1, 7, h, w}}), progress);
  if (!artifact) FAIL(artifact.error().detail);
  auto loaded = backend->load(*artifact);
  if (!loaded) FAIL(loaded.error().detail);
  auto* fused = dynamic_cast<DrbaFusedEngine*>(loaded->get());
  REQUIRE(fused != nullptr);

  auto in01 = rgb_tensor(*backend, w, h, TensorType::F16, 7);
  auto in12 = rgb_tensor(*backend, w, h, TensorType::F16, 7);
  const std::array inputs{in01->tensor(), in12->tensor()};
  auto flow = rgb_tensor(*backend, w, h, TensorType::F16, 4);
  auto mask = rgb_tensor(*backend, w, h, TensorType::F16, 1);
  std::array outputs{flow->tensor(), mask->tensor()};
  // Smaller than the inputs: black around them.
  constexpr int frame_h = 50;
  constexpr int frame_w = 112;
  std::array<std::unique_ptr<TensorBuffer>, 6> images;
  for (std::size_t i = 0; i < images.size(); ++i) {
    images[i] = rgb_tensor(*backend, frame_w, frame_h, TensorType::F16);
    write_tensor(*backend, images[i]->tensor(),
                 planes_bytes(drawing(frame_h, frame_w, 3 * static_cast<int>(i)), TensorType::F16));
  }
  enum class Say { Nothing, TimesOnly, Follows };
  bool placed = false;  // the frames left where they are
  // The trio that starts at image first, at the instant tau.
  const auto call = [&](int first, float tau, Say say) {
    KernelOps& ops = *backend->kernels();
    for (std::size_t pair = 0; pair < 2; ++pair) {
      const std::size_t at = static_cast<std::size_t>(first) + pair;
      const Tensor &a = images[at]->tensor(), &b = images[at + 1]->tensor();
      if (say == Say::TimesOnly)
        REQUIRE(ops.rife_time(inputs[pair], tau / 2.0F));
      else
        REQUIRE((placed ? ops.rife_frames(a, b, tau / 2.0F, inputs[pair])
                        : ops.rife_input(a, b, tau / 2.0F, inputs[pair])));
    }
    if (say == Say::TimesOnly) fused->next_times_only();
    if (say == Say::Follows) fused->next_pair_follows();
    REQUIRE(backend->enqueue(*fused, inputs, outputs));
    std::vector<std::byte> bytes =
        read_tensor(*backend, flow->tensor(), static_cast<std::size_t>(4 * h * w * 2));
    const std::vector<std::byte> m =
        read_tensor(*backend, mask->tensor(), static_cast<std::size_t>(h * w * 2));
    bytes.insert(bytes.end(), m.begin(), m.end());
    return bytes;
  };

  struct Call {
    int first;
    float tau;
    Say say;
  };
  constexpr std::array kCalls{Call{0, 0.5F, Say::Nothing},   Call{0, 1.25F, Say::TimesOnly},
                              Call{1, 0.75F, Say::Follows},  Call{1, 1.5F, Say::TimesOnly},
                              Call{2, 0.5F, Say::Follows},   Call{3, 1.25F, Say::Follows},
                              Call{3, 0.25F, Say::TimesOnly}};
  std::vector<std::vector<std::byte>> want;
  for (const Call& c : kCalls) want.push_back(call(c.first, c.tau, Say::Nothing));
  CHECK(want[0] != want[1]);  // the instant does change the output
  for (const bool in_place : {false, true}) {
    placed = in_place;
    const DrbaFusedEngine::Ring::Counts before = fused->encode_counts();
    for (std::size_t i = 0; i < kCalls.size(); ++i) {
      INFO("call " << i << (in_place ? ", frames in place" : ""));
      CHECK(call(kCalls[i].first, kCalls[i].tau, kCalls[i].say) == want[i]);
    }
    const DrbaFusedEngine::Ring::Counts after = fused->encode_counts();
    CHECK(after.all - before.all == 1);
    CHECK(after.last - before.last == 3);
    CHECK(after.none - before.none == 3);
  }
  // The variant that gives the image reads the frames in the planes of its inputs.
  const auto image_of = [&](bool in_place) {
    placed = in_place;
    (void)call(0, 0.5F, Say::Nothing);
    auto out = rgb_tensor(*backend, w, h, TensorType::F16, 3);
    std::array all{out->tensor()};
    REQUIRE(backend->enqueue(*fused, inputs, all));
    return read_tensor(*backend, out->tensor(), static_cast<std::size_t>(3 * h * w * 2));
  };
  CHECK(image_of(true) == image_of(false));
  placed = true;
  const DrbaFusedEngine::Ring::Counts after = fused->encode_counts();
  // After a refused call, everything is encoded, whatever is announced.
  std::array wrong{mask->tensor(), flow->tensor()};
  CHECK_FALSE(backend->enqueue(*fused, inputs, wrong));
  CHECK(call(1, 0.75F, Say::Follows) == want[2]);
  CHECK(fused->encode_counts().all - after.all == 1);
  // Ordinary playback does not time the steps inside the network.
  CHECK(std::ranges::none_of(backend->kernels()->gpu_profile(), [](const GpuStageSummary& stage) {
    return stage.name.starts_with("DistilDRBA, ");
  }));
}

}  // namespace kirari::gpu::vk::test
