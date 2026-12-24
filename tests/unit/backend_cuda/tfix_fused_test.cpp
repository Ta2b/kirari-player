// Native TemporalFix Strong: the same windows at rotating addresses, after a lane change and with modified
// content at the same address, give the same image each time. Public interface only, without forcing the
// capture or the replay.
#include "kernels/spec/tfix_fused.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "core/sha256.h"
#include "core/utf8_path.h"
#include "onnx/onnx_cache.h"
#include "onnx/onnx_frames.h"
#include "onnx/tfix_split.h"

namespace kirari::test {
namespace {
namespace fs = std::filesystem;
using Halves = std::vector<std::uint16_t>;
constexpr int kH = 48,
              kW = 64;  // size of the network, not that of the image at half size
constexpr std::size_t kFrames = kernels::kTfixFrames;
constexpr std::size_t kPool = kFrames + 2;
constexpr std::uint16_t kPoison = 0xFFFFU;

std::size_t elements(const gpu::Tensor& t) {
  return static_cast<std::size_t>(gpu::dense_tensor_bytes(t.type, t.shape) / sizeof(std::uint16_t));
}

Halves read(const gpu::Tensor& t) {
  REQUIRE(t.type == gpu::TensorType::F16);
  Halves values(elements(t));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(values.data(), reinterpret_cast<const void*>(t.handle + t.offset),
                     values.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
  return values;
}

void poison(const gpu::Tensor& t) {
  REQUIRE(t.type == gpu::TensorType::F16);
  REQUIRE(cudaMemset(reinterpret_cast<void*>(t.handle + t.offset), 0xFF,
                     elements(t) * sizeof(std::uint16_t)) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
}

void finite(std::span<const std::uint16_t> values) {
  CHECK(std::ranges::all_of(values, [](auto v) { return (v & 0x7C00U) != 0x7C00U; }));
}

// What is stored in halves: the features of levels 4 and 2 by twos, then level 8 whole. The colours of ten
// bits are always numbers, and these widths leave no padding at the end of a row.
static_assert(kW / kernels::tfix_level_scale(1) % kernels::kTfixTexelRow == 0);
void finite_kept(const Halves& values, std::uintptr_t start) {
  const kernels::TfixTexels layout = kernels::tfix_texels(kH, kW);
  const std::size_t base =
      (kernels::kTfixTexelBase - start % kernels::kTfixTexelBase) % kernels::kTfixTexelBase;
  const auto check = [&](std::size_t offset, std::int64_t count) {
    const std::size_t from = (base + offset) / sizeof(std::uint16_t);
    const auto n = static_cast<std::size_t>(count);
    REQUIRE(from + n <= values.size());
    finite(std::span(values).subspan(from, n));
  };
  for (std::size_t i = 0; i < layout.traits.size(); ++i) {
    const kernels::TfixDims level = kernels::tfix_level(static_cast<int>(i) + 1, kH, kW);
    const std::size_t pair = kernels::tfix_texel_bytes(level.height, level.width);
    check(layout.traits[i], 2 * level.plane());
    check(layout.traits[i] + pair, 2 * level.plane());
  }
  check(layout.coarse, kernels::tfix_level(0, kH, kW, kernels::kTfixCoarse).elements());
}

std::vector<float> drawing(int h, int w, int frame) {
  std::vector<float> values(static_cast<std::size_t>(3 * h * w));
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const int u = x - frame * 2;
        const bool box = u > w / 4 && u < w / 2 && y > h / 3 && y < 3 * h / 4;
        const int n = (x * 17 + y * 11 + frame * 7 + c * 5) % 29;
        values[static_cast<std::size_t>((c * h + y) * w + x)] =
            (box ? 0.75F : 0.2F) + 0.035F * static_cast<float>(c) + 0.002F * static_cast<float>(n);
      }
  return values;
}

std::unique_ptr<gpu::Engine> build(gpu::Backend& backend, const fs::path& model, const gpu::Shape& shape) {
  const auto sha = core::sha256_file(model);
  REQUIRE(sha);
  gpu::Progress progress;
  auto artifact =
      backend.build(gpu::ModelSpec{.id = core::to_utf8(model.stem()), .onnx_path = model, .sha256 = *sha},
                    gpu::ShapeSet{.min = shape, .opt = shape, .max = shape}, progress);
  INFO((artifact ? "" : artifact.error().detail));
  REQUIRE(artifact);
  auto engine = backend.load(*artifact);
  INFO((engine ? "" : engine.error().detail));
  REQUIRE(engine);
  return std::move(*engine);
}

void enqueue(gpu::Backend& backend, gpu::Engine& engine, std::span<const gpu::Tensor> inputs,
             const gpu::Tensor& output) {
  std::array outputs{output};
  const auto result = backend.enqueue(engine, inputs, outputs);
  INFO((result ? "" : result.error().detail));
  REQUIRE(result);
}

void run_windows(const fs::path& model, bool half) {
  Loaded loaded;
  INFO(loaded.refusal.detail);
  REQUIRE(loaded.backend != nullptr);
  auto& backend = *loaded.backend;
  backend.use_lane(gpu::Lane::Upscale);
  const int h = half ? 2 * kH : kH, w = half ? 2 * kW : kW;
  const gpu::Shape image_shape{.dims = {1, kernels::kTfixImage, h, w}};
  const gpu::Shape packed_shape{.dims = {1, kernels::tfix_packed_planes(kH, kW, half, true), h, w}};
  const auto dir = loaded.cache / "tfix-fused-models";
  fs::create_directories(dir);
  const auto alloc = [&](const gpu::Shape& shape) {
    auto buffer = backend.alloc_tensor(gpu::TensorType::F16, shape);
    REQUIRE(buffer);
    return std::move(*buffer);
  };
  std::array<std::unique_ptr<gpu::TensorBuffer>, kPool> images, packed;
  for (std::size_t i = 0; i < kPool; ++i) {
    images[i] = alloc(image_shape);
    packed[i] = alloc(packed_shape);
    upload(images[i]->tensor(), drawing(h, w, static_cast<int>(i)));
  }
  std::array outputs{alloc(image_shape), alloc(image_shape), alloc(image_shape)};
  constexpr std::size_t kChanged = kernels::kTfixCenter;

  const auto encoder_path = onnx::derive_tfix_fused(model, dir, onnx::TfixRole::Encoder, kH, kW, half);
  const auto window_path = onnx::derive_tfix_fused(model, dir, onnx::TfixRole::Window, kH, kW, half);
  REQUIRE(encoder_path);
  REQUIRE(window_path);
  const auto encoder = build(backend, *encoder_path, image_shape);
  const auto window = build(backend, *window_path, image_shape);
  REQUIRE(encoder->input_names().size() == 1);
  REQUIRE(encoder->output_names().size() == 1);
  REQUIRE(window->input_names().size() == 2 * kFrames);
  REQUIRE(window->output_names().size() == 1);
  for (std::size_t k = 0; k < kFrames; ++k) {
    REQUIRE(window->input_names()[k] == onnx::frame_input_name("input", static_cast<int>(k)));
    REQUIRE(window->input_names()[kFrames + k] == onnx::feature_input_name("features", static_cast<int>(k)));
  }

  std::array<Halves, kPool> source_snapshot, packed_snapshot;
  const auto encode_frame = [&](std::size_t i) {
    source_snapshot[i] = read(images[i]->tensor());
    poison(packed[i]->tensor());
    const std::array inputs{images[i]->tensor()};
    enqueue(backend, *encoder, inputs, packed[i]->tensor());
    packed_snapshot[i] = read(packed[i]->tensor());
    finite_kept(packed_snapshot[i], packed[i]->tensor().handle + packed[i]->tensor().offset);
    CHECK(read(images[i]->tensor()) == source_snapshot[i]);
  };
  for (std::size_t i = 0; i < kPool; ++i) encode_frame(i);

  // Repeat each state several times with rotating outputs and two lanes. The backend chooses by itself the
  // direct launch, the capture or the replay; the outputs are observable.
  std::array<Halves, 4> seen;
  for (std::size_t pass = 0; pass < 18U; ++pass) {
    INFO("window " << pass);
    if (pass == 6U) backend.use_lane(gpu::Lane::Interpolate);
    if (pass == 12U) {
      backend.use_lane(gpu::Lane::Upscale);
      upload(images[kChanged]->tensor(), drawing(h, w, 19));
      encode_frame(kChanged);
    }
    const auto first = (pass % 2U) * 2U;
    const auto state = (pass >= 12U ? 2U : 0U) + pass % 2U;
    std::array<gpu::Tensor, 2 * kFrames> inputs;
    for (std::size_t k = 0; k < kFrames; ++k) {
      inputs[k] = images[first + k]->tensor();
      inputs[kFrames + k] = packed[first + k]->tensor();
    }
    const auto target = pass % outputs.size();
    for (const auto& out : outputs) poison(out->tensor());
    enqueue(backend, *window, inputs, outputs[target]->tensor());
    auto result = read(outputs[target]->tensor());
    finite(result);
    if (seen[state].empty()) {
      seen[state] = std::move(result);
    } else {
      CHECK(result == seen[state]);
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      if (i != target)
        CHECK(std::ranges::all_of(read(outputs[i]->tensor()), [](auto v) { return v == kPoison; }));
    }
    for (std::size_t i = 0; i < images.size(); ++i) {
      CHECK(read(images[i]->tensor()) == source_snapshot[i]);
      CHECK(read(packed[i]->tensor()) == packed_snapshot[i]);
    }
  }
  CHECK_FALSE(seen[0] == seen[1]);
  CHECK_FALSE(seen[0] == seen[2]);
}

}  // namespace

TEST_CASE("Fused TemporalFix Strong: whole graph, rotating windows and addresses",
          "[.tfix_fused][backend_cuda][cuda][parity]") {
  const auto model = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s3_v1_op18_fp16.onnx";
  if (!fs::is_regular_file(model)) SKIP("TemporalFix Strong model missing: " << core::to_utf8(model));
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  for (const bool half : {true, false}) {
    INFO("half size: " << half);
    run_windows(model, half);
  }
}

}  // namespace kirari::test
