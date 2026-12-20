// The cross parity of GMFSS Fortuna Union (cross_parity.h): its two graphs fixed to the padded planes
// (static_gmfss), whole under Vulkan, split for the native kernels under CUDA (".gmfsspair", ".gmfssfused"
// manifests), as app/play/live/chain_gmfss.cpp prepares them; then run through the player's verdict pass
// (app/play/engines/verdict_probes.h): the pair's input (gmfss_frames), the "pair" graph on its lane, then at
// each instant the eight splats and the fusion (gmfss_fuse_splats, or soft_splat_fill and the fusion), the
// image cropped. At 640 × 360 and at 1920 × 1080 (the native paths chosen by size). The reuse of A's features
// by a second pair runs the pass as the gpu stage does (chain/run/upscale_gmfss.cpp), the verdict pass having
// a single pair. Hidden test, on the NVIDIA card and the player's models: kirari_backend_cuda_tests
// "[.cross_parity]", also run by `ctest -L parity`.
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

#include "app/play/engines/kernel_verdict.h"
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

constexpr std::array<float, 2> kInstants{0.25F, 0.5F};  // gmfss_verdict_pass's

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

// The work size of a measurement.
struct Size {
  int width = kWidth;
  int height = kHeight;
};
constexpr Size kSmall{};
constexpr Size k1080{.width = 1920, .height = 1080};

// The two graphs of one side, built and loaded at the size, with their tensors, as upscale_gmfss.cpp holds
// them (a single set: each pass is drained before the next).
struct GmfssRig {
  std::unique_ptr<Loaded> loaded;
  Size size;
  kernels::RifeGeometry g;
  std::unique_ptr<gpu::Engine> pair;
  std::unique_ptr<gpu::Engine> fusion;
  Named named;
  std::unique_ptr<gpu::TensorBuffer> frames;
  std::unique_ptr<gpu::TensorBuffer> padded;
};

GmfssRig gmfss_rig(Side side, const GmfssFiles& files, std::uint32_t cuda_trials, Size size) {
  GmfssRig rig{.loaded = open_side(side, cuda_trials),
               .size = size,
               .g = kernels::rife_geometry(size.width, size.height, kernels::kGmfssAlign)};
  gpu::Backend& backend = *rig.loaded->backend;
  REQUIRE(backend.capabilities().gmfss);
  const kernels::RifeGeometry& g = rig.g;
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
  rig.pair = build_engine(
      backend, pair_model,
      gpu::Shape{.dims = {1, kernels::kGmfssFramePlanes, g.padded_height, g.padded_width}}, gpu::Lane::Pair);
  rig.fusion =
      build_engine(backend, fusion_model, gpu::Shape{.dims = {1, 3, g.padded_height / 2, g.padded_width / 2}},
                   gpu::Lane::Interpolate);
  REQUIRE(rig.pair->input_names().size() == 1);
  REQUIRE(rig.fusion->output_names().size() == 1);
  rig.named = allocate_named(backend, g);
  rig.frames = alloc(backend, kernels::kGmfssFramePlanes, g.padded_width, g.padded_height);
  rig.padded = alloc(backend, 3, g.padded_width, g.padded_height);
  return rig;
}

// The features of A taken over from the previous pass's B (Engine::next_gmfss_pair): the tensors of side 1's
// features become those of side 0, and side 0's, free, receive the new B, as bind_feature_views does with
// its banks.
void swap_feature_sides(Named& named) {
  const auto swap = [&](const std::string& zero, const std::string& one) {
    const auto find = [&](const std::string& name) {
      const auto found =
          std::ranges::find(named.tensors, name, [](const auto& entry) { return entry.first; });
      REQUIRE(found != named.tensors.end());
      return found;
    };
    std::swap(find(zero)->second, find(one)->second);
  };
  swap("feature0_1", "feature1_1");
  for (int level = 2; level <= kernels::kGmfssLevels; ++level)
    swap(std::format("source0_{}", level), std::format("source1_{}", level));
}

// One pair (frames first and first + 1 of the scene), then the image at each instant of kInstants. follows:
// A is the previous pass's B, its features taken over when the engine can (reused says whether it did).
std::vector<kernels::RgbImage> gmfss_pass(GmfssRig& rig, int first, bool follows, bool* reused = nullptr) {
  gpu::Backend& backend = *rig.loaded->backend;
  gpu::KernelOps& ops = *backend.kernels();
  const Size size = rig.size;
  const auto a = alloc(backend, 3, size.width, size.height);
  const auto b = alloc(backend, 3, size.width, size.height);
  put(backend, a->tensor(), scene_frame(first, size.width, size.height));
  put(backend, b->tensor(), scene_frame(first + 1, size.width, size.height));
  backend.use_lane(gpu::Lane::Pair);
  REQUIRE(ops.gmfss_frames(a->tensor(), b->tensor(), rig.frames->tensor()));
  const bool takes_over = rig.pair->next_gmfss_pair(follows);
  if (takes_over) swap_feature_sides(rig.named);
  if (reused != nullptr) *reused = takes_over;
  std::vector<gpu::Tensor> pair_outputs = rig.named.ordered(rig.pair->output_names());
  const std::vector<gpu::Tensor> fusion_inputs = rig.named.ordered(rig.fusion->input_names());
  const gpu::Tensor time = rig.named.at("time");
  const std::array pair_in{rig.frames->tensor()};
  const auto paired = backend.enqueue(*rig.pair, pair_in, pair_outputs);
  INFO((paired ? "" : paired.error().detail));
  REQUIRE(paired);

  std::vector<kernels::RgbImage> results;
  backend.use_lane(gpu::Lane::Interpolate);
  for (const float t : kInstants) {
    const std::vector<gpu::KernelOps::SplatJob> jobs = splat_jobs(rig.named, t);
    std::array results_out{rig.padded->tensor()};
    // Like fuse_gmfss: the splats written into the fusion's input when the backend can, otherwise the splats
    // then the fusion.
    auto fused = ops.gmfss_fuse_splats(*rig.fusion, jobs, time, t, fusion_inputs, results_out);
    if (!fused) {
      INFO(fused.error().detail);
      REQUIRE(fused.error().code == RefusalCode::FormatUnsupported);
      REQUIRE(ops.soft_splat_fill(jobs, time, t));
      fused = backend.enqueue(*rig.fusion, fusion_inputs, results_out);
      INFO((fused ? "" : fused.error().detail));
      REQUIRE(fused);
    }
    const auto cropped = alloc(backend, 3, size.width, size.height);
    REQUIRE(ops.rife_crop(rig.padded->tensor(), cropped->tensor()));
    results.push_back(take(backend, cropped->tensor()));
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return results;
}

// One side through the player's verdict pass: a first pair, then the image at each instant of kInstants.
std::vector<kernels::RgbImage> gmfss_side(Side side, const GmfssFiles& files, std::uint32_t cuda_trials,
                                          Size size) {
  GmfssRig rig = gmfss_rig(side, files, cuda_trials, size);
  return images_of(
      app::play::gmfss_verdict_pass(*rig.loaded->backend, *rig.pair, *rig.fusion,
                                    {.geometry = rig.g, .width = size.width, .height = size.height}));
}

// The graphs found, of the current format, and both backends: otherwise the reason to skip.
std::optional<GmfssFiles> usable_files() {
  const std::optional<GmfssFiles> files = find_files();
  if (!files) SKIP("GMFSS graphs missing from " << KIRARI_RIFE_MODEL_DIR << " and from its gmfss neighbour");
  if (!current_format(files->pair))
    SKIP(core::to_utf8(files->pair) << ": export older than format 2 (tools/gmfss/export_gmfss.py)");
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  return files;
}

void gmfss_parity(std::uint32_t cuda_trials, const std::string& path, Size size = kSmall) {
  const std::optional<GmfssFiles> files = usable_files();
  const std::vector<kernels::RgbImage> reference = gmfss_side(Side::VulkanReference, *files, 0, size);
  const std::vector<kernels::RgbImage> cuda = gmfss_side(Side::Cuda, *files, cuda_trials, size);
  REQUIRE(cuda.size() == reference.size());
  const std::string at = size.width == kWidth ? std::string() : std::format(".{}p", size.height);
  for (std::size_t i = 0; i < kInstants.size(); ++i)
    judge(std::format("gmfss_union.{}{}.t{:.2f}", path, at, kInstants[i]), reference[i], cuda[i]);
}

// The second pair of a shot, its A's features taken over from the first pair's B (the default reuse: the
// backbone's slots swapped, the FeatureNet aliased), against the same pair computed from scratch on a fresh
// backend. Above 60 dB: the reuse only changes the order of GMFlow's statistics, never the features read.
void gmfss_reuse(std::uint32_t cuda_trials, Size size) {
  const std::optional<GmfssFiles> files = usable_files();
  cuda_trials |= gpu::kTrialGmfssFeatureReuse;  // the player's default (--gmfss-feature-reuse)
  std::vector<kernels::RgbImage> taken_over;
  {  // one backend at a time, as the player holds it
    GmfssRig shot = gmfss_rig(Side::Cuda, *files, cuda_trials, size);
    static_cast<void>(gmfss_pass(shot, 0, false));
    bool reused = false;
    taken_over = gmfss_pass(shot, 1, true, &reused);
    REQUIRE(reused);  // otherwise this compares nothing
  }
  GmfssRig alone = gmfss_rig(Side::Cuda, *files, cuda_trials, size);
  const std::vector<kernels::RgbImage> fresh = gmfss_pass(alone, 1, false);
  REQUIRE(taken_over.size() == fresh.size());
  for (std::size_t i = 0; i < kInstants.size(); ++i) {
    const double db = app::play::verdict_psnr(fresh[i], taken_over[i]);
    INFO("t " << kInstants[i] << ": " << db << " dB between the reused and the fresh pair");
    CHECK(db >= 60.0);
  }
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
  // 1080p: the fusion at 960 × 544 or so, where the native GridNet's fixed mask, the ring tail, the
  // FeatureNet's mask and the compact MLP take over (the default paths at the sizes the player plays).
  SECTION("splats then fusion, 1080p") {
    gmfss_parity(0, "common", k1080);
  }
  SECTION("direct splats, 1080p") {
    gmfss_parity(gpu::kTrialGmfssDirectSplats, "splats_directs", k1080);
  }
}

TEST_CASE("Cross parity: GMFSS union, the second pair with reused features equals a fresh pair",
          "[.cross_parity][backend_cuda][cuda][parity]") {
  SECTION("1080p") {
    gmfss_reuse(0, k1080);
  }
  SECTION("1080p, direct splats") {
    gmfss_reuse(gpu::kTrialGmfssDirectSplats, k1080);
  }
  SECTION("640 x 360") {
    gmfss_reuse(0, kSmall);
  }
}

}  // namespace kirari::test::cross
