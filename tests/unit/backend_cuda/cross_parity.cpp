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
#include "app/play/engines/verdict_probes.h"
#include "core/sha256.h"
#include "core/utf8_path.h"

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
  const fs::path dir = scratch_root() / "kirari-cross-parity";
  fs::create_directories(dir);
  return dir;
}

std::unique_ptr<gpu::Engine> build_engine(gpu::Backend& backend, const fs::path& model,
                                          const gpu::Shape& shape, gpu::Lane lane) {
  const auto sha = core::sha256_file(model);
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

// --- Tensors ---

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
      backend.kernels()->write_tensor(tensor, app::play::tensor_image(image, gpu::TensorType::F16).bytes);
  INFO((written ? "" : written.error().detail));
  REQUIRE(written);
}

app::play::TensorImage take(gpu::Backend& backend, const gpu::Tensor& tensor) {
  auto taken = app::play::take_verdict_image(backend, tensor);
  INFO((taken ? "" : taken.error().detail));
  REQUIRE(taken);
  return std::move(*taken);
}

// --- Scene ---

kernels::RgbImage scene_frame(int index, int width, int height) {
  return app::play::verdict_scene_frame(index, width, height);
}

std::vector<app::play::TensorImage> images_of(std::expected<app::play::VerdictShots, Refusal> shots) {
  INFO((shots ? "" : shots.error().detail));
  REQUIRE(shots);
  std::vector<app::play::TensorImage> images;
  for (app::play::VerdictShot& shot : *shots) images.push_back(std::move(shot.image));
  return images;
}

// --- Judgement ---

void judge(const std::string& network, const app::play::TensorImage& reference,
           const app::play::TensorImage& cuda, const app::play::VerdictFloors& floors) {
  REQUIRE(cuda.width == reference.width);
  REQUIRE(cuda.height == reference.height);
  const app::play::VerdictMeasure measure = app::play::measure_verdict(reference, cuda);
  const kernels::RgbImage wants = app::play::float_image(reference);
  const kernels::RgbImage gots = app::play::float_image(cuda);
  double worst = 0.0;
  for (std::size_t c = 0; c < 3; ++c) {
    const auto& want = wants.planes[c].data;
    const auto& got = gots.planes[c].data;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double gap = std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
      worst = std::max(worst, std::isfinite(gap) ? gap : 1.0);
    }
  }
  // Equal outputs give an infinite PSNR: written as a large number, read back without an error.
  const auto shown = [](double value) { return std::isfinite(value) ? value : 999.0; };
  INFO("cross parity " << network << ": " << shown(measure.psnr_db) << " dB (threshold " << floors.image_db
                       << "), worst tile " << shown(measure.tile_db) << " dB (threshold " << floors.tile_db
                       << "), maximal deviation " << worst);
#ifdef KIRARI_PARITY_REPORT
  std::ofstream(KIRARI_PARITY_REPORT, std::ios::app)
      << "croisee." << network << '\t' << shown(measure.psnr_db) << '\t' << floors.image_db << '\t' << worst
      << '\t' << wants.planes[0].area() << '\t' << shown(measure.tile_db) << '\n';
#endif
  INFO("player's verdict: " << app::play::verdict_measure_text(measure));
  CHECK(app::play::verdict_failure(measure, floors).empty());
}

}  // namespace kirari::test::cross
