// The images that GMFSS makes of its two graphs in pieces, as a hidden test (the player's models read in
// place): by the matrix units if the card has them, then by the kernels of every card. The pass of the
// player's verdict (app/play/engines/verdict_probes.h) judges them by its floors, against the whole graphs by
// the reference kernels, the same reference as CUDA's.
//   kirari_vk_backend_tests "[.gmfss_pair]" -c "AnimeRun"
#include <array>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include "app/play/engines/kernel_verdict.h"
#include "app/play/engines/verdict_probes.h"
#include "backend_rig.h"
#include "core/file_sync.h"
#include "core/sha256.h"
#include "core/utf8_path.h"
#include "gmfss_rig.h"
#include "gpu/lanes.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "net_rig.h"
#include "onnx/gmfss_fusion_pieces.h"
#include "onnx/model_source.h"
#include "onnx/onnx_dims.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;

constexpr int kWidth = 640;
constexpr int kHeight = 360;

// The graph with its named dimensions fixed for the padded planes, like static_gmfss (gmfss_model.cpp).
fs::path fixed_copy(const fs::path& model, const fs::path& dir, const kernels::RifeGeometry& g) {
  std::vector<onnx::NamedDim> dims{{"H", g.padded_height}, {"W", g.padded_width}};
  for (const int scale : {2, 4, 8}) {
    dims.push_back({std::format("H/{}", scale), g.padded_height / scale});
    dims.push_back({std::format("W/{}", scale), g.padded_width / scale});
  }
  const std::vector<std::byte> bytes = require_value(onnx::read_onnx_bytes(model));
  const fs::path out = dir / model.filename();
  REQUIRE(core::write_atomic(out, require_value(onnx::with_fixed_dims(bytes, dims))));
  return out;
}

std::unique_ptr<Engine> engine_of(VulkanBackend& backend, const fs::path& model, const Shape& shape,
                                  Lane lane) {
  const auto sha = core::sha256_file(model);
  REQUIRE(sha);
  Progress progress;
  const Artifact artifact = require_value(
      backend.build(ModelSpec{.id = core::to_utf8(model.stem()), .onnx_path = model, .sha256 = *sha},
                    ShapeSet{.min = shape, .opt = shape, .max = shape}, progress));
  backend.use_lane(lane);
  std::unique_ptr<Engine> engine = require_value(backend.load(artifact));
  backend.use_lane(Lane::Upscale);
  return engine;
}

}  // namespace

TEST_CASE("GMFSS: the images of its graphs in pieces against the reference kernels",
          "[vk_backend][gmfss][.gmfss_pair]") {
  const GmfssGraphs graphs = GENERATE(from_range(kGmfssGraphs));
  if (!fs::exists(graphs.pair()) || !fs::exists(graphs.fusion())) SKIP("no graphs of GMFSS " << graphs.name);
  DYNAMIC_SECTION(graphs.name) {
    const kernels::RifeGeometry g = kernels::rife_geometry(kWidth, kHeight, kernels::kGmfssAlign);
    const TempDir dir("kirari-gmfss-images");
    const fs::path pair = fixed_copy(graphs.pair(), dir.path(), g);
    const fs::path fusion = fixed_copy(graphs.fusion(), dir.path(), g);
    const fs::path pair_pieces =
        require_value(graphs.cut_pair(pair, g.padded_height / 2, g.padded_width / 2));
    const fs::path fusion_pieces =
        require_value(onnx::derive_gmfss_fusion_pieces(fusion, g.padded_height / 2, g.padded_width / 2));

    const auto images = [&](const fs::path& pair_model, const fs::path& fusion_model, std::uint32_t trials) {
      const auto backend =
          make_backend(dir.path() / std::format("cache{}", trials), {.autotune = trials == 0}, trials);
      const auto pair_engine =
          engine_of(*backend, pair_model,
                    {.dims = {1, kernels::kGmfssFramePlanes, g.padded_height, g.padded_width}}, Lane::Pair);
      const auto fusion_engine =
          engine_of(*backend, fusion_model, {.dims = {1, 3, g.padded_height / 2, g.padded_width / 2}},
                    Lane::Interpolate);
      return require_value(app::play::gmfss_verdict_pass(
          *backend, *pair_engine, *fusion_engine, {.geometry = g, .width = kWidth, .height = kHeight}));
    };
    const app::play::VerdictShots wanted = images(pair, fusion, kReferenceKernels);
    struct Case {
      const char* name;
      std::uint32_t trials;
    };
    for (const Case& c : {Case{"as the card chooses", 0}, Case{"no matrix unit", kTrialVkNoMatrix}}) {
      const app::play::VerdictShots made = images(pair_pieces, fusion_pieces, c.trials);
      REQUIRE(made.size() == wanted.size());
      for (std::size_t i = 0; i < made.size(); ++i) {
        const app::play::VerdictMeasure m = app::play::measure_verdict(wanted[i].image, made[i].image);
        INFO(c.name << ", " << made[i].what << ": " << app::play::verdict_measure_text(m));
        CHECK(app::play::verdict_failure(m, app::play::gmfss_verdict_floors(kWidth, kHeight)).empty());
      }
    }
  }
}

}  // namespace kirari::gpu::vk::test
