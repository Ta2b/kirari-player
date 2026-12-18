// The cross parity of GMFSS Fortuna Union (cross_parity.h): its two graphs fixed to the padded planes
// (static_gmfss), whole under Vulkan, split for the native kernels under CUDA (".gmfsspair", ".gmfssfused"
// manifests), as app/play/live/chain_gmfss.cpp prepares them; then run as the gpu stage runs them
// (chain/run/upscale_gmfss.cpp): the pair's input (gmfss_frames), the "pair" graph on its lane, then at each
// instant the eight splats and the fusion (gmfss_fuse_splats, or soft_splat_fill and the fusion), the image
// cropped. Hidden test, on the NVIDIA card and the player's models: kirari_backend_cuda_tests
// "[.cross_parity]".
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "cross_parity.h"
#include "gpu/gmfss_trials.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_pair_split.h"
#include "onnx/model_source.h"
#include "onnx/onnx_dims.h"
#include "onnx/onnx_split.h"

namespace kirari::test::cross {
namespace {

namespace fs = std::filesystem;

constexpr std::array<float, 2> kInstants{0.25F, 0.5F};

struct GmfssFiles {
  fs::path pair;
  fs::path fusion;
};

// The player's graphs: the RIFE folder, then its neighbour "gmfss" (gmfss_places).
std::optional<GmfssFiles> find_files() {
  const fs::path rife(KIRARI_RIFE_MODEL_DIR);
  for (const fs::path& dir : {rife, rife.parent_path() / "gmfss"}) {
    GmfssFiles files{.pair = dir / "gmfss_fortuna_union_pair.onnx",
                     .fusion = dir / "gmfss_fortuna_union_fusion.onnx"};
    if (fs::is_regular_file(files.pair) && fs::is_regular_file(files.fusion)) return files;
  }
  return std::nullopt;
}

// An export from before format 2 lacks the "feature0_1" output: the player refuses it (gmfss_pair_current,
// RIFE in its place), and so does the test, rather than failing on a name it does not allocate.
bool current_format(const fs::path& pair) {
  const auto bytes = onnx::read_onnx_bytes(pair);
  if (!bytes) return false;
  const auto graph = onnx::read_onnx_graph(*bytes);
  return graph && std::ranges::find(graph->outputs, "feature0_1") != graph->outputs.end();
}

// The graph with its named dimensions fixed for the padded planes pw × ph, like static_gmfss
// (gmfss_model.cpp), written once in the derived folder: the CUDA manifests derive from this copy.
fs::path fixed_copy(const fs::path& model, int pw, int ph) {
  const fs::path out = derived_dir() / std::format("{}-{}x{}.onnx", core::to_utf8(model.stem()), pw, ph);
  if (fs::is_regular_file(out)) return out;
  std::vector<onnx::NamedDim> dims{{"H", ph}, {"W", pw}};
  for (const int scale : {2, 4, 8}) {
    dims.push_back({std::format("H/{}", scale), ph / scale});
    dims.push_back({std::format("W/{}", scale), pw / scale});
  }
  const auto bytes = onnx::read_onnx_bytes(model);
  INFO((bytes ? "" : bytes.error().detail));
  REQUIRE(bytes);
  const auto fixed = onnx::with_fixed_dims(*bytes, dims);
  INFO((fixed ? "" : fixed.error().detail));
  REQUIRE(fixed);
  REQUIRE(core::write_atomic(out, *fixed));
  return out;
}

// --- Named tensors and splats (upscale_gmfss.cpp, a single set) ---

struct Named {
  std::vector<std::pair<std::string, std::unique_ptr<gpu::TensorBuffer>>> tensors;

  gpu::Tensor at(const std::string& name) const {
    const auto found = std::ranges::find(tensors, name, [](const auto& entry) { return entry.first; });
    INFO("tensor \"" << name << "\"");
    REQUIRE(found != tensors.end());
    return found->second->tensor();
  }
  std::vector<gpu::Tensor> ordered(std::span<const std::string> names) const {
    std::vector<gpu::Tensor> out;
    for (const std::string& name : names) out.push_back(at(name));
    return out;
  }
};

Named allocate_named(gpu::Backend& backend, const kernels::RifeGeometry& g) {
  Named named;
  const auto add = [&](std::string name, int channels, int scale) {
    named.tensors.emplace_back(std::move(name),
                               alloc(backend, channels, g.padded_width / scale, g.padded_height / scale));
  };
  for (int side = 0; side < 2; ++side) {
    add(std::format("half{}", side), kernels::kGmfssImagePlanes, 2);
    add(std::format("feature{}_1", side), kernels::kGmfssFeaturePlanes, 2);
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const int channels = kernels::gmfss_warped_channels(level);
      if (level > 1) add(std::format("source{}_{}", side, level), channels, 1 << level);
      add(std::format("motion{}_{}", side, level), kernels::kGmfssMotionChannels, 1 << level);
      add(std::format("warped{}_{}", side, level), channels, 1 << level);
    }
  }
  named.tensors.emplace_back("time", alloc(backend, 1, 1, 1));
  return named;
}

// Planes [first, first + count) of a 1 × c × h × w tensor.
gpu::Tensor channel_slice(const gpu::Tensor& whole, std::int64_t first, std::int64_t count) {
  gpu::Tensor slice = whole;
  const std::int64_t plane = whole.shape.dims[2] * whole.shape.dims[3];
  slice.shape.dims[1] = count;
  slice.offset += static_cast<std::uint64_t>(first * plane) * sizeof(std::uint16_t);
  return slice;
}

// The eight splats of an instant: per side, the image and the level-1 features, then levels 2 and 3.
std::vector<gpu::KernelOps::SplatJob> splat_jobs(const Named& named, float t) {
  std::vector<gpu::KernelOps::SplatJob> jobs;
  for (int side = 0; side < 2; ++side) {
    const float s = kernels::gmfss_side_time(side, t);
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const gpu::Tensor motion = named.at(std::format("motion{}_{}", side, level));
      const gpu::Tensor warped = named.at(std::format("warped{}_{}", side, level));
      if (level > 1) {
        jobs.push_back({.source = named.at(std::format("source{}_{}", side, level)),
                        .motion = motion,
                        .s = s,
                        .out = warped});
        continue;
      }
      jobs.push_back({.source = named.at(std::format("half{}", side)),
                      .motion = motion,
                      .s = s,
                      .out = channel_slice(warped, 0, kernels::kGmfssImagePlanes)});
      jobs.push_back(
          {.source = named.at(std::format("feature{}_1", side)),
           .motion = motion,
           .s = s,
           .out = channel_slice(warped, kernels::kGmfssImagePlanes, kernels::kGmfssFeaturePlanes)});
    }
  }
  return jobs;
}

// --- One side ---

std::vector<kernels::RgbImage> gmfss_side(Side side, const GmfssFiles& files, std::uint32_t cuda_trials) {
  const auto loaded = open_side(side, cuda_trials);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().gmfss);
  const kernels::RifeGeometry g = kernels::rife_geometry(kWidth, kHeight, kernels::kGmfssAlign);
  fs::path pair_model = fixed_copy(files.pair, g.padded_width, g.padded_height);
  fs::path fusion_model = fixed_copy(files.fusion, g.padded_width, g.padded_height);
  if (side == Side::Cuda) {  // the native kernels alone, at the fusion's size (select_gmfss_manifests)
    const auto pair = onnx::derive_gmfss_pair(pair_model, g.padded_height / 2, g.padded_width / 2);
    INFO((pair ? "" : pair.error().detail));
    REQUIRE(pair);
    const auto fusion = onnx::derive_gmfss_fused(fusion_model, g.padded_height / 2, g.padded_width / 2);
    INFO((fusion ? "" : fusion.error().detail));
    REQUIRE(fusion);
    pair_model = *pair;
    fusion_model = *fusion;
  }
  const auto pair = build_engine(
      backend, pair_model,
      gpu::Shape{.dims = {1, kernels::kGmfssFramePlanes, g.padded_height, g.padded_width}}, gpu::Lane::Pair);
  const auto fusion =
      build_engine(backend, fusion_model, gpu::Shape{.dims = {1, 3, g.padded_height / 2, g.padded_width / 2}},
                   gpu::Lane::Interpolate);
  REQUIRE(pair->input_names().size() == 1);
  REQUIRE(fusion->output_names().size() == 1);
  const Named named = allocate_named(backend, g);
  std::vector<gpu::Tensor> pair_outputs = named.ordered(pair->output_names());
  const std::vector<gpu::Tensor> fusion_inputs = named.ordered(fusion->input_names());
  const gpu::Tensor time = named.at("time");

  gpu::KernelOps& ops = *backend.kernels();
  const auto a = alloc(backend, 3, kWidth, kHeight);
  const auto b = alloc(backend, 3, kWidth, kHeight);
  put(backend, a->tensor(), scene_frame(0));
  put(backend, b->tensor(), scene_frame(1));
  const auto frames = alloc(backend, kernels::kGmfssFramePlanes, g.padded_width, g.padded_height);
  const auto padded = alloc(backend, 3, g.padded_width, g.padded_height);
  backend.use_lane(gpu::Lane::Pair);
  REQUIRE(ops.gmfss_frames(a->tensor(), b->tensor(), frames->tensor()));
  static_cast<void>(pair->next_gmfss_pair(false));  // a first pair: nothing to take over
  const std::array pair_in{frames->tensor()};
  const auto paired = backend.enqueue(*pair, pair_in, pair_outputs);
  INFO((paired ? "" : paired.error().detail));
  REQUIRE(paired);

  std::vector<kernels::RgbImage> results;
  backend.use_lane(gpu::Lane::Interpolate);
  for (const float t : kInstants) {
    const std::vector<gpu::KernelOps::SplatJob> jobs = splat_jobs(named, t);
    std::array results_out{padded->tensor()};
    // Like fuse_gmfss: the splats written into the fusion's input when the backend can, otherwise the splats
    // then the fusion.
    auto fused = ops.gmfss_fuse_splats(*fusion, jobs, time, t, fusion_inputs, results_out);
    if (!fused) {
      INFO(fused.error().detail);
      REQUIRE(fused.error().code == RefusalCode::FormatUnsupported);
      REQUIRE(ops.soft_splat_fill(jobs, time, t));
      fused = backend.enqueue(*fusion, fusion_inputs, results_out);
      INFO((fused ? "" : fused.error().detail));
      REQUIRE(fused);
    }
    const auto cropped = alloc(backend, 3, kWidth, kHeight);
    REQUIRE(ops.rife_crop(padded->tensor(), cropped->tensor()));
    results.push_back(take(backend, cropped->tensor()));
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return results;
}

void gmfss_parity(std::uint32_t cuda_trials, const std::string& path) {
  const std::optional<GmfssFiles> files = find_files();
  if (!files) SKIP("GMFSS graphs missing from " << KIRARI_RIFE_MODEL_DIR << " and from its gmfss neighbour");
  if (!current_format(files->pair))
    SKIP(core::to_utf8(files->pair) << ": export older than format 2 (tools/gmfss/export_gmfss.py)");
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const std::vector<kernels::RgbImage> reference = gmfss_side(Side::VulkanReference, *files, 0);
  const std::vector<kernels::RgbImage> cuda = gmfss_side(Side::Cuda, *files, cuda_trials);
  REQUIRE(cuda.size() == reference.size());
  for (std::size_t i = 0; i < kInstants.size(); ++i)
    judge(std::format("gmfss_union.{}.t{:.2f}", path, kInstants[i]), reference[i], cuda[i]);
}

}  // namespace

TEST_CASE("Cross parity: GMFSS union, native CUDA against the Vulkan reference",
          "[.cross_parity][backend_cuda][cuda][parity]") {
  SECTION("splats then fusion") {
    gmfss_parity(0, "common");
  }
  // The reference card's path (chain_backend_init): the splats into the native GridNet's input, which the
  // backend only keeps at sm 8.9 and at its measured sizes; elsewhere, the same path as above.
  SECTION("direct splats") {
    gmfss_parity(gpu::kTrialGmfssDirectSplats, "splats_directs");
  }
}

}  // namespace kirari::test::cross
