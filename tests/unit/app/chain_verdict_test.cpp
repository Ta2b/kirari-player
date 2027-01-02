// The chain's side of the kernel verdict without a GPU (app/play/live/chain_verdict.h): the networks judged
// and those left out, the report's fact, and the link from a refused judgement to the move to Vulkan, through
// the decision and the cache of verdict_judge.h.
#include "app/play/live/chain_verdict.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/engines/gmfss_model.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "onnx_builder.h"

namespace kirari::app::play {
namespace {

struct Folder {
  std::filesystem::path dir;
  explicit Folder(const std::string& name)
      : dir(kirari::test::scratch_root() / ("kirari-chain-verdict-" + name)) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
  }
  ~Folder() { std::filesystem::remove_all(dir); }
  Folder(const Folder&) = delete;
  Folder& operator=(const Folder&) = delete;
  std::filesystem::path model(const std::string& name) const {
    const std::filesystem::path path = dir / name;
    std::ofstream(path) << name;
    return path;
  }
};

class NamedEngine final : public gpu::Engine {
 public:
  std::span<const std::string> input_names() const override { return names_; }
  std::span<const std::string> output_names() const override { return names_; }

 private:
  std::vector<std::string> names_{"input"};
};

KernelVerdictKey base_key() {
  return {.card = "RTX 5070", .driver = "CUDA 13.0 · 590.1", .module = "libkirari_backend_cuda.so:10:1"};
}

// A CUDA chain with motion RIFE and GMFSS, the latter with its motion at 720p (chain_gmfss.cpp), which has
// no Vulkan counterpart.
void add_networks(ChainEngines& c, const Folder& folder) {
  c.backend_name = "cuda";
  const WorkSize work{1920, 1080};
  c.work = work;
  c.native_networks.push_back({.role = NativeRole::RifeMotion,
                               .model = folder.model("rife_v4.25.onnx"),
                               .size = {1280, 720},
                               .geometry = kernels::rife_geometry(1280, 720),
                               .motion = true});
  c.native_networks.push_back(
      {.role = NativeRole::Gmfss,
       .model = folder.model("gmfss_pair.onnx"),
       .fusion = folder.model("gmfss_fusion.onnx"),
       .size = work,
       .geometry = kernels::rife_geometry(work.width, work.height, kernels::kGmfssAlign)});
}

// GMFSS's motion at 720p, the only network the verdict left unjudged, is removed: every native network loaded
// is judged, and the report names each one.
TEST_CASE("Chain verdict: every native network is judged and named in the report", "[app][kernel_verdict]") {
  const Folder folder("judged");
  ChainEngines c;
  add_networks(c, folder);
  const VerdictPlan plan = plan_verdict(base_key(), c);
  REQUIRE(plan.networks.size() == 2);
  CHECK(plan.networks[0].network.key.network == "rife-motion");
  CHECK(plan.networks[1].network.key.network.starts_with("gmfss"));
  const NetworkJudgement pass{.outcome = NetworkOutcome::Passed};
  const ChainJudgement passed{.check = KernelCheck::Passed, .networks = {pass, pass}};
  const std::string fact = verdict_fact(plan, passed);
  INFO(fact);
  CHECK(fact.find("RIFE motion") != std::string::npos);
  CHECK(fact.find("GMFSS") != std::string::npos);
  CHECK(fact.find("not judged") == std::string::npos);
}

TEST_CASE("Chain verdict: the warp of playback is judged under its own key", "[app][kernel_verdict]") {
  const Folder folder("warp");
  ChainEngines c;
  add_networks(c, folder);
  PlaySettings settings;
  settings.cubic_warp = true;
  // Without motion RIFE loaded, the warp stays bilinear (ChainEngines::upscale).
  WarpPlay play = played_warp(c, settings);
  CHECK(play.warp == kernels::RifeWarp::Bilinear);
  c.rife_motion = std::make_unique<NamedEngine>();
  c.engine = std::make_unique<NamedEngine>();
  play = played_warp(c, settings);
  CHECK(play.warp == kernels::RifeWarp::CatmullRom);
  CHECK(play.slot == nullptr);
  const VerdictPlan cubic = plan_verdict(base_key(), c, play);
  const VerdictPlan bilinear = plan_verdict(base_key(), c);
  REQUIRE(cubic.networks.size() == 2);
  REQUIRE(bilinear.networks.size() == 2);
  CHECK(cubic.networks[0].network.key.network == "rife-motion-cubic");
  CHECK(verdict_key_text(cubic.networks[0].network.key) !=
        verdict_key_text(bilinear.networks[0].network.key));
  // Without SPAN, playback warps no frame at twice the size: judged under another key, which SPAN redoes.
  CHECK(play.doubled);
  c.engine.reset();
  play = played_warp(c, settings);
  CHECK_FALSE(play.doubled);
  CHECK(plan_verdict(base_key(), c, play).networks[0].network.key.network == "rife-motion-cubic-x1");
  // GMFSS's fusion model enters its key, beside its pair graph.
  const std::string before = verdict_key_text(plan_verdict(base_key(), c).networks.back().network.key);
  std::ofstream(c.native_networks[1].fusion, std::ios::app) << " replaced";
  CHECK(verdict_key_text(plan_verdict(base_key(), c).networks.back().network.key) != before);
}

TEST_CASE(
    "Chain verdict: a native pass that gives a wrong frame moves the chain to Vulkan and keeps the refusal",
    "[app][kernel_verdict]") {
  const Folder folder("moved");
  const std::filesystem::path file = folder.dir / "kernel-verdicts.tsv";
  ChainEngines c;
  add_networks(c, folder);
  c.native_networks.push_back({.role = NativeRole::Drba,
                               .model = folder.model("distil_drba_v2_lite.onnx"),
                               .size = {1280, 720},
                               .geometry = kernels::rife_geometry(1280, 720, kernels::kDrbaAlign),
                               .motion = true});
  const VerdictPlan plan = plan_verdict(base_key(), c);
  REQUIRE(plan.networks.size() == 3);
  std::vector<VerdictNetwork> networks;
  for (const JudgedNetwork& j : plan.networks) networks.push_back(j.network);

  kernels::RgbImage image = verdict_image(64, 48);
  const TensorImage right = tensor_image(image, gpu::TensorType::F16);
  for (float& v : image.planes[1].data) v = 1.0F - v;  // a green plane inverted: a wrong kernel
  const TensorImage wrong = tensor_image(image, gpu::TensorType::F16);
  int reference_calls = 0;
  int native_calls = 0;
  const VerdictRuns runs{
      .reference = [&](std::span<const std::size_t> indices)
          -> std::expected<std::vector<std::expected<VerdictShots, Refusal>>, Refusal> {
        ++reference_calls;
        return std::vector<std::expected<VerdictShots, Refusal>>(
            indices.size(), VerdictShots{{.what = "t 0.25", .image = right}});
      },
      .native = [&](std::size_t i) -> std::expected<VerdictShots, Refusal> {
        ++native_calls;
        // DistilDRBA's kernels are wrong on this card, RIFE's right.
        return VerdictShots{
            {.what = "t 0.25", .image = plan.networks[i].native->role == NativeRole::Drba ? wrong : right}};
      }};
  const ChainJudgement first = judge_networks(file, networks, true, runs);
  CHECK(first.check == KernelCheck::Refused);
  CHECK(first.refused.find("DistilDRBA") != std::string::npos);
  REQUIRE(moves_to_vulkan(first));
  CHECK(verdict_fact(plan, first).find("DistilDRBA distil_drba_v2_lite 1280x720 refused") !=
        std::string::npos);
  // The failure of the opening once the chain has moved: prepare_chain starts the round again on Vulkan,
  // without remembering a stage refusal; a stage refusal does not.
  const StageFailure moved = moved_to_vulkan_failure();
  CHECK(restarts_on_vulkan(moved));
  CHECK_FALSE(moved.stage);
  CHECK_FALSE(restarts_on_vulkan(
      StageFailure{.refusal = {RefusalCode::BuilderFailed, "SPAN refused"}, .stage = ChainStage::Upscale}));
  const int reference_before = reference_calls;
  const int native_before = native_calls;
  // Check enabled: refused from the cache without running anything.
  const ChainJudgement again = judge_networks(file, networks, true, runs);
  CHECK(again.check == KernelCheck::Refused);
  CHECK(moves_to_vulkan(again));
  // Check disabled: ignores cached refusals and skips judging.
  const ChainJudgement skipped = judge_networks(file, networks, false, runs);
  CHECK(skipped.check == KernelCheck::Skipped);
  CHECK_FALSE(moves_to_vulkan(skipped));
  CHECK(reference_calls == reference_before);
  CHECK(native_calls == native_before);
  // A judgement that passes, or that judged nothing, keeps CUDA.
  CHECK_FALSE(moves_to_vulkan(ChainJudgement{.check = KernelCheck::Passed}));
  CHECK_FALSE(moves_to_vulkan(ChainJudgement{.check = KernelCheck::Skipped}));
}

// Each opening refreshes the date of the fixed graphs it serves (purge_sized_derivatives keeps the last sizes
// served): that date must not enter the key, or the verdict runs again at every opening.
TEST_CASE("Chain verdict: GMFSS opened again reads its kept verdict", "[app][kernel_verdict]") {
  const Folder folder("gmfss-again");
  const std::filesystem::path file = folder.dir / "kernel-verdicts.tsv";
  const std::filesystem::path derived = folder.dir / "derived";
  std::filesystem::create_directories(derived);
  const GmfssModels models{.pair = folder.dir / kGmfssPairFile, .fusion = folder.dir / kGmfssFusionFile};
  const auto write = [](const std::filesystem::path& path, const std::string& op) {
    lower::test::ModelBuilder graph;
    graph.input("x", {1, 3, 8, 8}).node(op, {"x"}, {"y"}).output("y");
    const std::vector<std::byte> bytes = graph.bytes();
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  };
  write(models.pair, "Relu");
  write(models.fusion, "Tanh");
  const auto opened = [&](WorkSize work) {
    const auto g = kernels::rife_geometry(work.width, work.height, kernels::kGmfssAlign);
    auto fixed = fixed_gmfss(models, work, g, derived);
    INFO((fixed ? "" : fixed.error().detail));
    REQUIRE(fixed);
    ChainEngines c;
    c.work = work;
    c.native_networks.push_back(fixed->judged);
    return plan_verdict(base_key(), c).networks.front().network.key;
  };
  REQUIRE(keep_verdict(file, opened({1920, 1080}), {.state = VerdictState::Passed, .psnr_db = 60.0}));
  CHECK(cached_verdict(file, opened({1920, 1080})));
  // Another size, then other weights of either graph: a verdict of their own.
  CHECK_FALSE(cached_verdict(file, opened({1280, 720})));
  write(models.fusion, "Sigmoid");
  CHECK_FALSE(cached_verdict(file, opened({1920, 1080})));
}

TEST_CASE("Chain verdict: the ingestion is judged under the key of its settings", "[app][kernel_verdict]") {
  const Folder folder("ingest");
  ChainEngines c;
  add_networks(c, folder);
  c.work = {1280, 720};
  PlaySettings settings;
  settings.deband = false;
  const ColorInfo color{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited};
  const IngestProbe probe = played_ingest(c, settings, 1920, 1080, color);
  CHECK(probe.out_width == 1280);
  CHECK(probe.out_height == 720);
  CHECK_FALSE(probe.deband);
  const VerdictPlan plan = plan_verdict(base_key(), c, {}, probe);
  REQUIRE(plan.networks.size() == 3);
  const JudgedNetwork& ingest = plan.networks.back();
  REQUIRE(ingest.ingest);
  CHECK(ingest.network.label == "Ingestion 1920x1080 to 1280x720");
  CHECK(ingest.network.key.network.starts_with("ingest-1920x1080"));
  // Another filter, another colour or the debanding (SPAN loaded) picks other kernels: another verdict.
  settings.downscale = Downscale::Spline36;
  const VerdictPlan spline = plan_verdict(base_key(), c, {}, played_ingest(c, settings, 1920, 1080, color));
  CHECK(verdict_key_text(spline.networks.back().network.key) != verdict_key_text(ingest.network.key));
  const VerdictPlan full = plan_verdict(
      base_key(), c, {},
      played_ingest(c, settings, 1920, 1080, {.matrix = ColorMatrix::Bt709, .range = ColorRange::Full}));
  CHECK(verdict_key_text(full.networks.back().network.key) !=
        verdict_key_text(spline.networks.back().network.key));
  // A source decoded in planar: another branch of the kernel, another verdict; the others keep their key.
  const VerdictPlan planar =
      plan_verdict(base_key(), c, {}, played_ingest(c, settings, 1920, 1080, color, PixelFormat::Yuv420p10));
  CHECK(verdict_key_text(planar.networks.back().network.key) !=
        verdict_key_text(spline.networks.back().network.key));
  CHECK_FALSE(spline.networks.back().network.key.network.contains("-f"));
  settings.deband = true;
  CHECK_FALSE(played_ingest(c, settings, 1920, 1080, color).deband);  // without SPAN, no debanding here
  c.engine = std::make_unique<NamedEngine>();
  CHECK(played_ingest(c, settings, 1920, 1080, color).deband);
  // A work larger than the source (never the chain's) is not an ingestion to judge.
  c.work = {3840, 2160};
  const VerdictPlan larger = plan_verdict(base_key(), c, {}, played_ingest(c, settings, 1920, 1080, color));
  CHECK(std::ranges::none_of(larger.networks, [](const JudgedNetwork& j) { return j.ingest.has_value(); }));
}

// F52-03: without Vulkan to take over, the refused network's stage goes, not the whole chain served wrong.
TEST_CASE("Chain verdict: without Vulkan, a refusal takes away its own stage", "[app][kernel_verdict]") {
  const Folder folder("refused-stage");
  ChainEngines c;
  add_networks(c, folder);
  c.native_networks.insert(
      c.native_networks.begin(),
      {.role = NativeRole::TemporalFix, .model = folder.model("tfix.onnx"), .size = c.work});
  const VerdictPlan plan = plan_verdict(base_key(), c);
  REQUIRE(plan.networks.size() == 3);  // TemporalFix, RIFE motion, GMFSS
  const auto refused_at = [](std::size_t i) {
    return ChainJudgement{.check = KernelCheck::Refused, .refused = "x", .refused_index = i};
  };
  const auto temporal = refused_stage(plan, refused_at(0));
  REQUIRE(temporal);
  CHECK(temporal->stage == ChainStage::Upscale);
  CHECK(temporal->temporal_fix);
  CHECK_FALSE(restarts_on_vulkan(*temporal));
  const auto motion = refused_stage(plan, refused_at(1));
  REQUIRE(motion);
  CHECK(motion->stage == ChainStage::Motion);
  CHECK_FALSE(motion->temporal_fix);
  CHECK(motion->refusal.detail.find("RIFE motion") != std::string::npos);
  // A kept crash names no stage, nor does a judgement without an index.
  ChainJudgement crashed = refused_at(1);
  crashed.crashed = true;
  CHECK_FALSE(refused_stage(plan, crashed));
  CHECK_FALSE(refused_stage(plan, ChainJudgement{.check = KernelCheck::Refused}));
}

// F11-01: a preset in playback is derived again for Vulkan before anything loads there; the export, the
// benchmark and Custom replay the requested chain on Vulkan.
TEST_CASE("Chain verdict: after a move to Vulkan, a preset is derived again before loading",
          "[app][kernel_verdict]") {
  PlaySettings settings;
  settings.preset = Preset::Auto;
  CHECK(after_vulkan_move(settings, true) == AfterVulkanMove::Rederive);
  CHECK(after_vulkan_move(settings, false) == AfterVulkanMove::SameRound);
  settings.preset = Preset::Custom;
  CHECK(after_vulkan_move(settings, true) == AfterVulkanMove::SameRound);
}

}  // namespace
}  // namespace kirari::app::play
