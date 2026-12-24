// Fused RIFE through the CUDA backend: the encoding kept from one call to the next
// (gpu::Engine::next_times_only, another instant of the same pair; next_pair_follows, B taken over as A at
// the next pair) returns the exact bytes of the chain that encodes both images at each call. Three images,
// two pairs in two input buffers, two instants per pair; the run three times in a row (direct execution, CUDA
// graph capture, replay). A motion has the same bytes when the engine reads the images where they are
// (KernelOps::rife_frames). Another engine that runs between two calls in the same activation area, a second
// RIFE or a SPAN, does not touch it: each RIFE keeps its own images (nets/rife/frames.h). Hidden test, on the
// NVIDIA card and the player's models: kirari_backend_cuda_tests "[.rife_fused]".
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "backend_fixture.h"
#include "core/file_sync.h"
#include "core/sha256.h"
#include "gpu/nvidia/nets/rife/engine.h"
#include "gpu/span_fp8/onnx_weights.h"
#include "gpu/span_fp8/package.h"
#include "onnx/rife_split.h"

namespace kirari::test {
namespace {

namespace fs = std::filesystem;

std::vector<float> drawing(int h, int w, int shift) {
  std::vector<float> plane(static_cast<std::size_t>(3 * h * w));
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const int u = std::max(0, x - shift);
        float v = 0.25F + 0.1F * static_cast<float>(c);
        if (u > w / 3 && u < 2 * w / 3 && y > h / 4) v = 0.7F - 0.1F * static_cast<float>(c);
        if (y > h / 2) v += 0.25F * static_cast<float>(u) / static_cast<float>(w);
        if ((u + 2 * y) % 97 < 2) v = 0.05F;
        plane[static_cast<std::size_t>((c * h + y) * w + x)] = std::clamp(v, 0.F, 1.F);
      }
    }
  }
  return plane;
}

// The FP16 bytes of a tensor, read back on the host.
std::vector<std::uint16_t> bytes_of(const gpu::Tensor& tensor) {
  std::size_t count = 1;
  for (const auto d : tensor.shape.dims) count *= static_cast<std::size_t>(d);
  std::vector<std::uint16_t> half(count);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(half.data(), reinterpret_cast<const void*>(tensor.handle), count * 2,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  return half;
}

std::unique_ptr<gpu::Engine> fused_engine(gpu::Backend& backend, const fs::path& onnx, const fs::path& dir,
                                          int h, int w, bool motion) {
  const auto manifest = onnx::derive_rife_fused(
      onnx, dir, h, w, motion ? onnx::RifeFusedOutput::Motion : onnx::RifeFusedOutput::Image);
  REQUIRE(manifest);
  const auto sha = core::sha256_file(*manifest);
  REQUIRE(sha);
  const gpu::Shape shape{.dims = {1, 11, h, w}};
  gpu::Progress progress;
  auto artifact =
      backend.build(gpu::ModelSpec{.id = manifest->stem().string(), .onnx_path = *manifest, .sha256 = *sha},
                    gpu::ShapeSet{.min = shape, .opt = shape, .max = shape}, progress);
  REQUIRE(artifact);
  auto engine = backend.load(*artifact);
  REQUIRE(engine);
  return std::move(*engine);
}

// How a call makes its input: the images written in it, or left where they are (a motion alone), or nothing
// but the instant.
enum class Fill : std::uint8_t { Images, InPlace, Instant };

void kept_encoding_is_exact(const std::string& file, bool motion) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / file;
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  REQUIRE(loaded.backend->capabilities().rife_fused);
  gpu::Backend& backend = *loaded.backend;
  constexpr int h = 384;
  constexpr int w = 640;
  const fs::path scratch = kirari::test::scratch_root() / "kirari-rife-fused-encode-test";
  fs::create_directories(scratch);
  const std::unique_ptr<gpu::Engine> fused = fused_engine(backend, onnx, scratch, h, w, motion);
  // The other variant, which shares the lane's activation zone.
  const std::unique_ptr<gpu::Engine> other = fused_engine(backend, onnx, scratch, h, w, !motion);

  const gpu::Shape rgb{.dims = {1, 3, h, w}};
  std::array<std::unique_ptr<gpu::TensorBuffer>, 3> images;  // two points and two lines of black around them
  for (std::size_t i = 0; i < images.size(); ++i) {
    auto made = backend.alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h - 4, w - 4}});
    REQUIRE(made);
    images[i] = std::move(*made);
    upload(images[i]->tensor(), drawing(h - 4, w - 4, 6 * static_cast<int>(i)));
  }
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> inputs;
  for (auto& input : inputs) {
    auto made = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, 11, h, w}});
    REQUIRE(made);
    input = std::move(*made);
  }
  const auto outputs_for = [&](bool flow) {
    std::vector<std::unique_ptr<gpu::TensorBuffer>> buffers;
    const std::vector<gpu::Shape> shapes =
        flow ? std::vector<gpu::Shape>{{.dims = {1, 4, h, w}}, {.dims = {1, 1, h, w}}}
             : std::vector<gpu::Shape>{rgb};
    for (const gpu::Shape& shape : shapes) {
      auto made = backend.alloc_tensor(gpu::TensorType::F16, shape);
      REQUIRE(made);
      buffers.push_back(std::move(*made));
    }
    return buffers;
  };
  const auto outs = outputs_for(motion);
  const auto other_outs = outputs_for(!motion);
  std::vector<gpu::Tensor> out_tensors;
  for (const auto& b : outs) out_tensors.push_back(b->tensor());
  std::vector<gpu::Tensor> other_tensors;
  for (const auto& b : other_outs) other_tensors.push_back(b->tensor());
  const auto read = [&] {
    std::vector<std::uint16_t> all;
    for (const gpu::Tensor& t : out_tensors) {
      const auto part = bytes_of(t);
      all.insert(all.end(), part.begin(), part.end());
    }
    return all;
  };

  enum class Say { Nothing, TimesOnly, Follows };
  // The pair (first, first + 1) in buffer buffer at instant t.
  const auto call = [&](std::size_t first, std::size_t buffer, float t, Fill fill, Say say) {
    const gpu::Tensor &a = images[first]->tensor(), &b = images[first + 1]->tensor(),
                      &input = inputs[buffer]->tensor();
    gpu::KernelOps& ops = *backend.kernels();
    REQUIRE((fill == Fill::Images    ? ops.rife_input(a, b, t, input)
             : fill == Fill::InPlace ? ops.rife_frames(a, b, t, input)
                                     : ops.rife_time(input, t)));
    if (say == Say::TimesOnly) fused->next_times_only();
    if (say == Say::Follows) fused->next_pair_follows();
    const std::array ins{input};
    REQUIRE(backend.enqueue(*fused, ins, out_tensors));
    return read();
  };
  struct Step {
    std::size_t first;
    std::size_t buffer;
    float t;
    bool whole;
    Say say;
  };
  const std::array<Step, 4> steps{
      Step{0, 0, 0.25F, true, Say::Nothing}, Step{0, 0, 0.75F, false, Say::TimesOnly},
      Step{1, 1, 0.5F, true, Say::Follows}, Step{1, 1, 0.25F, false, Say::TimesOnly}};
  std::vector<std::vector<std::uint16_t>> want;
  for (const Step& s : steps) want.push_back(call(s.first, s.buffer, s.t, Fill::Images, Say::Nothing));
  CHECK(want[0] != want[1]);  // the instant does change the output
  for (const Fill whole : {Fill::Images, Fill::InPlace}) {
    if (whole == Fill::InPlace) {
      if (!motion) continue;
      // Nothing is read there any more but the instant.
      for (const auto& input : inputs)
        upload(input->tensor(), std::vector<float>(std::size_t{11} * h * w, std::nanf("")));
    }
    for (int round = 0; round < 3; ++round) {  // direct, capture, replay
      for (std::size_t i = 0; i < steps.size(); ++i) {
        const Step& s = steps[i];
        INFO("images " << (whole == Fill::Images ? "written" : "in place") << ", round " << round << ", call "
                       << i);
        CHECK(call(s.first, s.buffer, s.t, s.whole ? whole : Fill::Instant, s.say) == want[i]);
      }
    }
  }
  auto* engine = static_cast<gpu::cuda::RifeFusedEngine*>(fused.get());
  // The other engine of the area runs between two calls: the next one still takes over the kept encoding as
  // it is (encoder skipped).
  const std::array other_in{inputs[0]->tensor()};
  REQUIRE(backend.kernels()->rife_input(images[0]->tensor(), images[1]->tensor(), 0.5F, inputs[0]->tensor()));
  for (const float t : {0.5F, 0.25F}) {
    REQUIRE(backend.enqueue(*other, other_in, other_tensors));
    const auto before = engine->encode_counts();
    INFO("after the other engine, instant " << t);
    CHECK(call(1, 1, t, Fill::Instant, Say::TimesOnly) == want[t == 0.5F ? 2 : 3]);
    CHECK(engine->encode_counts().none == before.none + 1);
  }
  // A refusal forgets the announcement: the next call on the same buffer gives the same bytes.
  const std::array refused_in{inputs[1]->tensor()};
  const auto refused = backend.enqueue(*fused, refused_in, {});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::ShapeInvalid);
  CHECK(call(1, 1, 0.5F, Fill::Instant, Say::TimesOnly) == want[2]);
}

// Images left where they are serve a motion, which does not warp them, while they are there; the encoder
// reads their pixels by twos.
void images_in_place_or_refused(const std::string& file) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / file;
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  gpu::Backend& backend = *loaded.backend;
  constexpr int h = 384;
  constexpr int w = 640;
  const fs::path scratch = kirari::test::scratch_root() / "kirari-rife-fused-encode-test";
  fs::create_directories(scratch);
  const auto tensor = [&](std::int64_t planes, int height, int width) {
    auto made = backend.alloc_tensor(gpu::TensorType::F16, {.dims = {1, planes, height, width}});
    REQUIRE(made);
    return std::move(*made);
  };
  const auto refusal = [](const std::expected<void, Refusal>& call) {
    REQUIRE_FALSE(call);
    return call.error().code;
  };
  gpu::KernelOps& ops = *backend.kernels();
  auto a = tensor(3, h - 4, w), b = tensor(3, h - 4, w);
  for (const auto& image : {a.get(), b.get()}) upload(image->tensor(), drawing(h - 4, w, 0));
  const auto odd = tensor(3, h - 5, w), input = tensor(11, h, w), image = tensor(3, h, w),
             flow = tensor(4, h, w), mask = tensor(1, h, w);
  CHECK(refusal(ops.rife_frames(odd->tensor(), odd->tensor(), .5F, input->tensor())) ==
        RefusalCode::FormatUnsupported);

  const std::array ins{input->tensor()};
  std::array gives_image{image->tensor()};
  std::array gives_motion{flow->tensor(), mask->tensor()};
  const auto images = fused_engine(backend, onnx, scratch, h, w, false),
             motions = fused_engine(backend, onnx, scratch, h, w, true);
  REQUIRE(ops.rife_frames(a->tensor(), b->tensor(), .5F, input->tensor()));
  CHECK(refusal(backend.enqueue(*images, ins, gives_image)) == RefusalCode::FormatUnsupported);
  CHECK(backend.enqueue(*motions, ins, gives_motion));
  b.reset();
  CHECK(refusal(backend.enqueue(*motions, ins, gives_motion)) == RefusalCode::SequenceOrder);
  REQUIRE(ops.rife_input(a->tensor(), a->tensor(), .5F, input->tensor()));
  CHECK(backend.enqueue(*images, ins, gives_image));
}

// On a single lane, SPAN and RIFE share the activation area. A SPAN run between two calls writes over what
// RIFE computed there, not over the images it keeps: the encoding still serves (counted by the engine), and
// the bytes stay those of the chain that encodes everything.
void kept_encoding_survives_span(const std::string& file) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / file;
  const fs::path span_model(KIRARI_SPAN_MODEL);
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (!fs::is_regular_file(span_model)) SKIP("SPAN missing: " << span_model.string());
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  REQUIRE(loaded.backend->capabilities().rife_fused);
  gpu::Backend& backend = *loaded.backend;
  backend.use_lane(gpu::Lane::Upscale);  // everything on the Upscale lane: a single zone, as in the player
  constexpr int h = 384;
  constexpr int w = 640;
  const fs::path scratch = kirari::test::scratch_root() / "kirari-rife-fused-encode-test";
  fs::create_directories(scratch);
  const std::unique_ptr<gpu::Engine> fused = fused_engine(backend, onnx, scratch, h, w, false);
  const auto span_sha = core::sha256_file(span_model);
  REQUIRE(span_sha);
  // The CUDA backend refuses an ordinary ONNX: SPAN goes through the native FP16 package the player draws
  // from the model (span_variants.cpp), like backend_motion_test.cpp.
  auto package = gpu::span_fp8::package_from_onnx_file(span_model);
  REQUIRE(package);
  package->fp16 = true;
  const fs::path packed = scratch / (span_model.stem().string() + "-fp16.span8");
  REQUIRE(core::write_atomic(packed, gpu::span_fp8::serialize(*package)));
  const gpu::Shape span_in{.dims = {1, 3, h / 2, w / 2}};
  gpu::Progress progress;
  auto span_artifact = backend.build(
      gpu::ModelSpec{.id = span_model.stem().string(), .onnx_path = packed, .sha256 = *span_sha},
      gpu::ShapeSet{.min = span_in, .opt = span_in, .max = span_in}, progress);
  INFO((span_artifact ? "" : span_artifact.error().detail));
  REQUIRE(span_artifact);
  auto span = backend.load(*span_artifact);
  REQUIRE(span);
  auto span_input = backend.alloc_tensor(gpu::TensorType::F16, span_in);
  auto span_output = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, 3, h, w}});
  REQUIRE(span_input);
  REQUIRE(span_output);
  const std::array span_ins{(*span_input)->tensor()};
  std::array span_outs{(*span_output)->tensor()};
  const auto run_span = [&] { REQUIRE(backend.enqueue(**span, span_ins, span_outs)); };

  const gpu::Shape rgb{.dims = {1, 3, h, w}};
  std::array<std::unique_ptr<gpu::TensorBuffer>, 3> images;
  for (std::size_t i = 0; i < images.size(); ++i) {
    auto made = backend.alloc_tensor(gpu::TensorType::F16, rgb);
    REQUIRE(made);
    images[i] = std::move(*made);
    upload(images[i]->tensor(), drawing(h, w, 6 * static_cast<int>(i)));
  }
  auto input = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, 11, h, w}});
  auto output = backend.alloc_tensor(gpu::TensorType::F16, rgb);
  REQUIRE(input);
  REQUIRE(output);
  const std::array ins{(*input)->tensor()};
  std::array outs{(*output)->tensor()};
  const auto call = [&](float t, bool times_only) {
    if (times_only) {
      REQUIRE(backend.kernels()->rife_time((*input)->tensor(), t));
      fused->next_times_only();
    } else {
      REQUIRE(backend.kernels()->rife_input(images[0]->tensor(), images[1]->tensor(), t, (*input)->tensor()));
    }
    REQUIRE(backend.enqueue(*fused, ins, outs));
    return bytes_of((*output)->tensor());
  };
  run_span();
  const auto want = call(0.75F, false);
  auto* engine = static_cast<gpu::cuda::RifeFusedEngine*>(fused.get());
  for (int round = 0; round < 3; ++round) {  // direct, capture, replay
    INFO("round " << round);
    static_cast<void>(call(0.25F, false));
    run_span();  // the enlarged source image, between two instants of the same pair
    const auto before = engine->encode_counts();
    CHECK(call(0.75F, true) == want);
    CHECK(engine->encode_counts().none == before.none + 1);  // the encoder skipped despite SPAN
  }
}

}  // namespace

TEST_CASE("Fused RIFE: a SPAN on the same lane does not erase the kept encoding (C03-01)",
          "[.rife_fused][backend_cuda][cuda]") {
  kept_encoding_survives_span("rife_v4.22_lite.onnx");
}

TEST_CASE("Fused RIFE: the encoding reused from one call to the next renders the same bytes",
          "[.rife_fused][backend_cuda][cuda][parity]") {
  SECTION("4.22 lite, image") {
    kept_encoding_is_exact("rife_v4.22_lite.onnx", false);
  }
  SECTION("4.22 lite, flow and mask") {
    kept_encoding_is_exact("rife_v4.22_lite.onnx", true);
  }
  SECTION("4.25, image") {
    kept_encoding_is_exact("rife_v4.25.onnx", false);
  }
  SECTION("4.25, flow and mask") {
    kept_encoding_is_exact("rife_v4.25.onnx", true);
  }
}

TEST_CASE("Fused RIFE: images left where they are are read there, or refused",
          "[.rife_fused][backend_cuda][cuda]") {
  images_in_place_or_refused("rife_v4.22_lite.onnx");
}

}  // namespace kirari::test
