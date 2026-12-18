// The cross parity of the networks: opening of both backends, tensors, scene and judgement (cross_parity.h).
#include "cross_parity.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/engines/kernel_verdict.h"
#include "core/utf8_path.h"
#include "onnx/sha256.h"

namespace kirari::test::cross {

namespace fs = std::filesystem;

// --- The two backends ---

std::string missing_backends() {
  const fs::path vulkan(KIRARI_BACKEND_VULKAN);
  if (vulkan.empty() || !fs::is_regular_file(vulkan)) return "Vulkan module not built";
  if (!has_cuda()) return "no NVIDIA GPU";
  return {};
}

std::unique_ptr<Loaded> open_side(Side side, std::uint32_t trials) {
  const fs::path cache(KIRARI_TEST_CACHE_DIR);
  // The Vulkan artifacts are stored apart (the reference in the backend's "reference" subfolder); their
  // engines do not mix with those of the CUDA tests.
  std::unique_ptr<Loaded> loaded;
  if (side == Side::VulkanReference)
    loaded =
        std::make_unique<Loaded>(gpu::kReferenceKernels, cache / "croisee-vulkan", KIRARI_BACKEND_VULKAN);
  else if (side == Side::Vulkan)
    loaded = std::make_unique<Loaded>(trials, cache / "croisee-vulkan-lecture", KIRARI_BACKEND_VULKAN);
  else
    loaded = std::make_unique<Loaded>(trials, cache);
  INFO(loaded->refusal.detail);
  REQUIRE(loaded->backend != nullptr);
  CHECK(loaded->backend->capabilities().name == (side == Side::Cuda ? "cuda" : "vulkan"));
  return loaded;
}

fs::path derived_dir() {
  const fs::path dir = scratch_root() / "kirari-parite-croisee";
  fs::create_directories(dir);
  return dir;
}

std::unique_ptr<gpu::Engine> build_engine(gpu::Backend& backend, const fs::path& model,
                                          const gpu::Shape& shape, gpu::Lane lane) {
  const auto sha = onnx::sha256_file(model);
  REQUIRE(sha);
  gpu::Progress progress;
  auto artifact =
      backend.build(gpu::ModelSpec{.id = core::to_utf8(model.stem()), .onnx_path = model, .sha256 = *sha},
                    gpu::ShapeSet{.min = shape, .opt = shape, .max = shape}, progress);
  INFO(core::to_utf8(model.filename()) << ": " << (artifact ? "" : artifact.error().detail));
  REQUIRE(artifact);
  backend.use_lane(lane);
  auto engine = backend.load(*artifact);
  backend.use_lane(gpu::Lane::Upscale);
  INFO((engine ? "" : engine.error().detail));
  REQUIRE(engine);
  return std::move(*engine);
}

// --- Tenseurs ---

std::unique_ptr<gpu::TensorBuffer> alloc(gpu::Backend& backend, int channels, int width, int height) {
  auto made = backend.alloc_tensor(gpu::TensorType::F16, gpu::Shape{.dims = {1, channels, height, width}});
  INFO((made ? "" : made.error().detail));
  REQUIRE(made);
  return std::move(*made);
}

void put(gpu::Backend& backend, const gpu::Tensor& tensor, const kernels::RgbImage& image) {
  REQUIRE(tensor.shape.dims[1] == 3);
  REQUIRE(tensor.shape.dims[2] == image.height());
  REQUIRE(tensor.shape.dims[3] == image.width());
  const auto written =
      backend.kernels()->write_tensor(tensor, app::play::tensor_bytes(image, gpu::TensorType::F16));
  INFO((written ? "" : written.error().detail));
  REQUIRE(written);
}

kernels::RgbImage take(gpu::Backend& backend, const gpu::Tensor& tensor) {
  REQUIRE(tensor.shape.dims[1] == 3);
  const auto width = static_cast<int>(tensor.shape.dims[3]);
  const auto height = static_cast<int>(tensor.shape.dims[2]);
  backend.drain();  // the work of the other lanes too (GMFSS's pair, TemporalFix's encoder)
  std::vector<std::byte> bytes(3 * static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 2);
  const auto read = backend.kernels()->read_tensor(tensor, bytes);
  INFO((read ? "" : read.error().detail));
  REQUIRE(read);
  return app::play::image_from_bytes(bytes, width, height, gpu::TensorType::F16);
}

// --- Scene ---

kernels::RgbImage scene_frame(int index, int width, int height) {
  constexpr int kSlideX = 5;  // the background slides 5 pixels right and 2 down per frame
  constexpr int kSlideY = 2;
  const int margin = 8 * kSlideX;
  const kernels::RgbImage back = app::play::verdict_image(width + margin, height + margin);
  kernels::RgbImage image(width, height);
  // The shape: a bright disc ringed with black, which crosses from right to left, 11 pixels per frame.
  const float radius = static_cast<float>(height) / 6.0F;
  const float cx = static_cast<float>(width) * 0.6F - 11.0F * static_cast<float>(index);
  const float cy = static_cast<float>(height) * 0.55F;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int bx = std::clamp(x + margin / 2 - kSlideX * index, 0, width + margin - 1);
      const int by = std::clamp(y + margin / 2 - kSlideY * index, 0, height + margin - 1);
      const float d = std::hypot(static_cast<float>(x) - cx, static_cast<float>(y) - cy);
      for (std::size_t c = 0; c < 3; ++c) {
        float v = back.planes[c].at(bx, by);
        if (d < radius - 2.0F) {
          constexpr std::array<float, 3> kSkin{0.97F, 0.80F, 0.70F};
          v = kSkin[c];
        } else if (d < radius) {
          v = 0.05F;  // the line
        }
        image.planes[c].at(x, y) = v;
      }
    }
  }
  return image;
}

// --- Jugement ---

void judge(const std::string& network, const kernels::RgbImage& reference, const kernels::RgbImage& cuda) {
  REQUIRE(cuda.width() == reference.width());
  REQUIRE(cuda.height() == reference.height());
  const double db = app::play::verdict_psnr(reference, cuda);
  const double tile_db = app::play::verdict_worst_tile_psnr(reference, cuda);
  double worst = 0.0;
  for (std::size_t c = 0; c < 3; ++c) {
    const auto& want = reference.planes[c].data;
    const auto& got = cuda.planes[c].data;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double gap = std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
      worst = std::max(worst, std::isfinite(gap) ? gap : 1.0);
    }
  }
  // Equal outputs give an infinite PSNR: written as a large number, read back without an error.
  const auto shown = [](double value) { return std::isfinite(value) ? value : 999.0; };
  INFO("cross parity " << network << ": " << shown(db) << " dB (threshold " << kMinDb << "), worst tile "
                       << shown(tile_db) << " dB (threshold " << kTileMinDb << "), maximal deviation "
                       << worst);
#ifdef KIRARI_PARITE_REPORT
  std::ofstream(KIRARI_PARITE_REPORT, std::ios::app)
      << "croisee." << network << '\t' << shown(db) << '\t' << kMinDb << '\t' << worst << '\t'
      << reference.planes[0].area() << '\t' << shown(tile_db) << '\n';
#endif
  CHECK(db >= kMinDb);
  CHECK(tile_db >= kTileMinDb);
}

}  // namespace kirari::test::cross
