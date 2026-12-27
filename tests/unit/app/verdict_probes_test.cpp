// The verdict passes of the interpolation networks take playback's calls (app/play/engines/verdict_probes.h):
// a host backend records each warp, its motion and its target, and each pair GMFSS takes, without computing.
#include "app/play/engines/verdict_probes.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iterator>
#include <map>
#include <memory>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/engines/verdict_judge.h"
#include "app/play/live/chain_setup.h"
#include "app/play/live/chain_verdict.h"
#include "app/play/settings/settings.h"
#include "core/frame.h"
#include "core/ring.h"
#include "kernels/ref/half.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {
namespace {

class HostTensor final : public gpu::TensorBuffer {
 public:
  explicit HostTensor(gpu::Tensor tensor) : tensor_(tensor) {}
  const gpu::Tensor& tensor() const override { return tensor_; }

 private:
  gpu::Tensor tensor_;
};

class Engine final : public gpu::Engine {
 public:
  Engine(std::vector<std::string> inputs, std::vector<std::string> outputs)
      : inputs_(std::move(inputs)), outputs_(std::move(outputs)) {}
  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  void next_times_only() override { ++times_only; }
  void next_pair_follows() override { ++follows; }
  bool next_gmfss_pair(bool after_previous) override {
    pairs.push_back(after_previous);
    return after_previous;
  }
  bool next_instant(float t) override {
    if (takes_instants) instants.push_back(t);
    return takes_instants;
  }
  int times_only = 0;
  int follows = 0;
  std::vector<bool> pairs;      // the follows of each GMFSS pair
  bool takes_instants = false;  // a fusion that does the splats itself
  std::vector<float> instants;

 private:
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
};

// A warp as the backend received it.
struct Warped {
  std::string op;
  gpu::Motion motion;
  bool previous = false;  // the poses' previous middle
  float t = 0.0F;
  int width = 0;  // of a and b
  std::uintptr_t a = 0;
  std::uintptr_t b = 0;
  gpu::RingWrite sync;  // of a warp into a ring slot
};

class RecordingBackend final : public gpu::Backend, public gpu::KernelOps {
 public:
  std::string name = "host";
  bool ring_targets = true;
  std::vector<Warped> warps;
  std::vector<gpu::Lane> ran;  // the lane of each engine call
  std::vector<float> splats;   // the instant of each splat batch

  gpu::BackendCaps capabilities() const override { return {.name = name, .ring_targets = ring_targets}; }
  std::expected<gpu::Artifact, Refusal> build(const gpu::ModelSpec& /*model*/,
                                              const gpu::ShapeSet& /*shapes*/,
                                              gpu::Progress& /*progress*/) override {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "host"});
  }
  std::expected<std::unique_ptr<gpu::Engine>, Refusal> load(const gpu::Artifact& /*artifact*/) override {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "host"});
  }
  std::expected<std::unique_ptr<gpu::TensorBuffer>, Refusal> alloc_tensor(gpu::TensorType type,
                                                                          const gpu::Shape& shape) override {
    return std::make_unique<HostTensor>(gpu::Tensor{.type = type, .shape = shape, .handle = next_++});
  }
  gpu::KernelOps* kernels() override { return this; }
  void use_lane(gpu::Lane lane) override { lane_ = lane; }
  std::expected<void, Refusal> enqueue(gpu::Engine& /*engine*/, std::span<const gpu::Tensor> /*inputs*/,
                                       std::span<gpu::Tensor> /*outputs*/) override {
    ran.push_back(lane_);
    return {};
  }
  std::expected<gpu::Fence, Refusal> signal() override { return gpu::Fence{.handle = 1, .value = 1}; }
  std::expected<void, Refusal> wait(const gpu::Fence& /*fence*/) override { return {}; }

  bool fused_deband = true;
  std::vector<DecodedFrame> ingested;
  std::vector<gpu::IngestSpec> specs;
  int debanded = 0;
  std::expected<void, Refusal> ingest(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                      const gpu::Tensor& /*rgb*/) override {
    ingested.push_back(frame);
    specs.push_back(spec);
    return {};
  }
  bool debands_on_ingest() const override { return fused_deband; }
  std::expected<void, Refusal> deband(const gpu::Tensor& /*rgb*/) override {
    ++debanded;
    return {};
  }
  std::expected<void, Refusal> resample(const gpu::Tensor& /*in*/, kernels::Filter /*filter*/,
                                        const gpu::Tensor& /*out*/) override {
    return {};
  }
  std::expected<void, Refusal> rife_crop(const gpu::Tensor& /*padded*/, const gpu::Tensor& /*out*/) override {
    return {};
  }
  std::expected<void, Refusal> warp_blend(const gpu::Tensor& a, const gpu::Tensor& b,
                                          const gpu::Motion& motion, float t,
                                          const gpu::Tensor& /*out*/) override {
    warps.push_back({.op = "warp_blend",
                     .motion = motion,
                     .t = t,
                     .width = static_cast<int>(a.shape.dims[3]),
                     .a = a.handle,
                     .b = b.handle});
    return {};
  }
  std::expected<void, Refusal> warp_blend_poses(const gpu::Tensor& a, const gpu::Tensor& b,
                                                const gpu::Motion& motion, const gpu::Motion* previous,
                                                float t, const gpu::Tensor& /*out*/) override {
    warps.push_back({.op = "warp_blend_poses",
                     .motion = motion,
                     .previous = previous != nullptr,
                     .t = t,
                     .width = static_cast<int>(a.shape.dims[3]),
                     .a = a.handle,
                     .b = b.handle});
    return {};
  }
  std::expected<void, Refusal> warp_blend_ring(const gpu::Tensor& a, const gpu::Tensor& b,
                                               const gpu::Motion& motion, float t,
                                               const gpu::RingTarget& target) override {
    warps.push_back({.op = "warp_blend_ring",
                     .motion = motion,
                     .t = t,
                     .width = static_cast<int>(a.shape.dims[3]),
                     .a = a.handle,
                     .b = b.handle,
                     .sync = target.sync});
    return {};
  }
  std::expected<void, Refusal> read_ring(const RingSlotDesc& /*slot*/, const gpu::RingWrite& /*sync*/,
                                         const gpu::Tensor& /*rgb*/) override {
    return {};
  }
  std::expected<void, Refusal> write_ring(const gpu::Tensor& /*rgb*/, const RingSlotDesc& /*slot*/,
                                          const gpu::RingWrite& /*sync*/) override {
    return {};
  }
  int copied = 0;    // pairs of frames written in an input
  int in_place = 0;  // left where they are
  std::expected<void, Refusal> rife_input(const gpu::Tensor& /*a*/, const gpu::Tensor& /*b*/, float /*t*/,
                                          const gpu::Tensor& /*input*/) override {
    ++copied;
    return {};
  }
  std::expected<void, Refusal> rife_frames(const gpu::Tensor& /*a*/, const gpu::Tensor& /*b*/, float /*t*/,
                                           const gpu::Tensor& /*input*/) override {
    ++in_place;
    return {};
  }
  std::expected<void, Refusal> rife_time(const gpu::Tensor& /*input*/, float /*t*/) override { return {}; }
  std::expected<void, Refusal> gmfss_frames(const gpu::Tensor& /*a*/, const gpu::Tensor& /*b*/,
                                            const gpu::Tensor& /*frames*/) override {
    return {};
  }
  std::expected<void, Refusal> soft_splat_fill(std::span<const SplatJob> /*jobs*/,
                                               const gpu::Tensor& /*time*/, float t) override {
    splats.push_back(t);
    return {};
  }
  std::expected<void, Refusal> gmfss_pose_ratios(const gpu::Tensor& before, const gpu::Tensor& /*from_a*/,
                                                 const gpu::Tensor& from_b,
                                                 const gpu::Tensor& /*ratios*/) override {
    rated.emplace_back(before.handle, from_b.handle);
    return {};
  }
  std::expected<void, Refusal> gmfss_pose_motions(const gpu::Tensor& /*ratios*/,
                                                  std::span<const PosedMotion> motions, float t) override {
    if (motions.size() != kMaxPosedMotions)
      return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "six motions expected"});
    posed.push_back(t);
    return {};
  }
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> rated;  // motion1_1 before, and of the pair
  std::vector<float> posed;                                      // instants of the scaled motions
  // A tensor reads back as it was written, an output as zeros: the passes' images are not judged here, only
  // their calls.
  std::expected<void, Refusal> write_tensor(const gpu::Tensor& tensor,
                                            std::span<const std::byte> bytes) override {
    written[tensor.handle].assign(bytes.begin(), bytes.end());
    return {};
  }
  std::expected<void, Refusal> read_tensor(const gpu::Tensor& tensor, std::span<std::byte> bytes) override {
    std::ranges::fill(bytes, std::byte{0});
    if (const auto kept = written.find(tensor.handle); kept != written.end())
      std::ranges::copy(kept->second, bytes.begin());
    return {};
  }
  std::map<std::uintptr_t, std::vector<std::byte>> written;

  std::size_t count(std::string_view op) const {
    return static_cast<std::size_t>(std::ranges::count(warps, op, &Warped::op));
  }

 private:
  std::uintptr_t next_ = 1;
  gpu::Lane lane_ = gpu::Lane::Upscale;
};

constexpr int kWidth = 64;
constexpr int kHeight = 32;

// The image of 3 × height × width that the pass wrote.
TensorImage image_of(const RecordingBackend& backend, std::uintptr_t handle, int width, int height) {
  return {.width = width, .height = height, .bytes = backend.written.at(handle)};
}

// The warp at twice the size reads the frames of the last warp made at its instant, enlarged.
void check_doubled_frames(const RecordingBackend& backend) {
  const auto large = std::ranges::find(backend.warps, 2 * kWidth, &Warped::width);
  REQUIRE(large != backend.warps.end());
  const auto made_before = std::ranges::subrange(backend.warps.begin(), large) | std::views::reverse;
  const auto small = std::ranges::find(made_before, large->t, &Warped::t);
  REQUIRE(small != made_before.end());
  for (const auto& [from, to] : {std::pair{small->a, large->a}, std::pair{small->b, large->b}}) {
    CHECK((backend.written.at(to) == doubled_image(image_of(backend, from, kWidth, kHeight)).bytes));
  }
}

// Value c of the flow given at (x, y) of its padded planes, in the backend's own layout (gpu::Motion).
float given_flow(const RecordingBackend& backend, const gpu::Motion& motion, std::size_t c, std::size_t x,
                 std::size_t y) {
  const auto width = static_cast<std::size_t>(motion.flow.shape.dims[3]);
  const std::size_t points = width * static_cast<std::size_t>(motion.flow.shape.dims[2]);
  const std::size_t i = y * width + x;
  std::uint16_t half = 0;
  std::memcpy(&half,
              backend.written.at(motion.flow.handle).data() +
                  sizeof(half) * (backend.name == "cuda" ? 4 * i + c : c * points + i),
              sizeof(half));
  return kernels::ref::half_to_float(half);
}

// The global motion serves the last warps only, one per law through op: a slow pan, and a motion that owes
// nothing to the network, still but over the lower right quarter of its planes.
void check_global_motion(const RecordingBackend& backend, std::string_view op,
                         const std::vector<bool>& laws) {
  REQUIRE(backend.warps.size() > laws.size());
  const auto networks = static_cast<std::ptrdiff_t>(backend.warps.size() - laws.size());
  for (const Warped& w : backend.warps | std::views::take(networks)) CHECK_FALSE(w.motion.pan_lock);
  const std::vector<kernels::RgbImage> pair = verdict_scene_frames(1, 2, kWidth, kHeight);
  for (std::size_t i = 0; i < laws.size(); ++i) {
    const Warped& w = backend.warps[static_cast<std::size_t>(networks) + i];
    CHECK(w.op == op);
    CHECK(w.motion.pan_lock);
    CHECK(w.motion.at_instant == laws[i]);
    CHECK((backend.written.at(w.a) == tensor_image(pair[0], gpu::TensorType::F16).bytes));
    CHECK((backend.written.at(w.b) == tensor_image(verdict_slow_pan(pair[1]), gpu::TensorType::F16).bytes));
    const auto right = static_cast<std::size_t>(w.motion.flow.shape.dims[3]) - 1;
    const auto bottom = static_cast<std::size_t>(w.motion.flow.shape.dims[2]) - 1;
    constexpr std::array kAway{1.0F, 0.5F, -1.5F, -0.75F};
    for (std::size_t c = 0; c < 4; ++c) {
      CHECK(given_flow(backend, w.motion, c, 0, 0) == 0.0F);
      CHECK(given_flow(backend, w.motion, c, right, 0) == 0.0F);
      CHECK(given_flow(backend, w.motion, c, right / 2, bottom) == 0.0F);
      CHECK(given_flow(backend, w.motion, c, right, bottom) == kAway[c]);
      CHECK(given_flow(backend, w.motion, c, right / 2 + 1, bottom / 2 + 1) == kAway[c]);
    }
    CHECK(backend.written.contains(w.motion.mask.handle));
  }
}

TEST_CASE("Verdict passes: the RIFE verdict warps like playback", "[app][kernel_verdict]") {
  RecordingBackend backend;
  backend.name = "cuda";
  Engine engine({"input"}, {"flow", "mask"});
  const RingSlotDesc slot{.width = kWidth, .height = kHeight};
  const RifeProbe probe{.geometry = kernels::rife_geometry(kWidth, kHeight),
                        .width = kWidth,
                        .height = kHeight,
                        .motion = true,
                        .play = {.warp = kernels::RifeWarp::CatmullRom, .slot = &slot}};
  const auto shots = rife_verdict_pass(backend, engine, probe);
  INFO((shots ? "" : shots.error().detail));
  REQUIRE(shots);
  for (const Warped& w : backend.warps) CHECK(w.motion.warp == kernels::RifeWarp::CatmullRom);
  CHECK(backend.in_place == 2);  // its two pairs, as playback gives them to a motion
  CHECK(backend.copied == 0);
  CHECK(backend.count("warp_blend_poses") == 1);
  CHECK(std::ranges::any_of(backend.warps, [](const Warped& w) { return w.previous; }));
  check_doubled_frames(backend);
  // From the middle and at the instant, in the ring like playback's intermediate frames.
  check_global_motion(backend, "warp_blend_ring", {false, true});
  CHECK(std::ranges::count(*shots, true, &VerdictShot::clamped) == 2);
  // Both in one slot: the second write waits for the first one's read (core/ring.h).
  CHECK(std::prev(backend.warps.end(), 2)->sync.signal_value == 1);
  CHECK(backend.warps.back().sync.wait_value == 2);
  CHECK(backend.warps.back().sync.signal_value == 3);
  for (const VerdictShot& shot : *shots)
    CHECK(shot.floors.image_db == (shot.clamped ? kWarpVerdictFloors : kRifeVerdictFloors).image_db);
  // Without a slot (the reference side), the same shots, all in tensors.
  RecordingBackend reference;
  Engine reference_engine({"input"}, {"flow", "mask"});
  RifeProbe plain = probe;
  plain.play.slot = nullptr;
  const auto reference_shots = rife_verdict_pass(reference, reference_engine, plain);
  REQUIRE(reference_shots);
  REQUIRE(reference_shots->size() == shots->size());
  for (std::size_t i = 0; i < shots->size(); ++i) CHECK((*shots)[i].reference == i);
  CHECK(std::ranges::none_of(*reference_shots, &VerdictShot::clamped));
  check_global_motion(reference, "warp_blend", {false, true});
  // Without SPAN, nothing at twice the size: for a 4K source those frames are 8K.
  RecordingBackend alone;
  Engine alone_engine({"input"}, {"flow", "mask"});
  plain.play.doubled = false;
  const auto alone_shots = rife_verdict_pass(alone, alone_engine, plain);
  REQUIRE(alone_shots);
  CHECK(alone_shots->size() + 1 == reference_shots->size());
  CHECK(std::ranges::all_of(alone.warps, [](const Warped& w) { return w.width == kWidth; }));
}

TEST_CASE("Verdict passes: RIFE's image output warps nothing", "[app][kernel_verdict]") {
  RecordingBackend backend;
  Engine engine({"input"}, {"image"});
  const auto shots = rife_verdict_pass(backend, engine,
                                       {.geometry = kernels::rife_geometry(kWidth, kHeight),
                                        .width = kWidth,
                                        .height = kHeight,
                                        .motion = false});
  REQUIRE(shots);
  CHECK(shots->size() == 4);
  CHECK(backend.warps.empty());
  CHECK(backend.in_place == 0);
  CHECK(backend.copied == 2);
}

TEST_CASE("Verdict passes: DistilDRBA takes the calls that keep images and playback's warp",
          "[app][kernel_verdict]") {
  RecordingBackend backend;
  Engine engine({"pair01", "pair12"}, {"flow", "mask"});
  const RingSlotDesc slot{.width = kWidth, .height = kHeight};
  const auto shots =
      drba_verdict_pass(backend, engine,
                        {.geometry = kernels::rife_geometry(kWidth, kHeight, kernels::kDrbaAlign),
                         .width = kWidth,
                         .height = kHeight,
                         .motion = true,
                         .play = {.slot = &slot}});
  REQUIRE(shots);
  CHECK(engine.times_only == 1);
  CHECK(engine.follows == 1);
  CHECK(backend.in_place == 4);  // two trios
  CHECK(backend.copied == 0);
  // The two instants first (the cross parity's rows), then the instant alone, twice the size, the global
  // motion in the ring.
  REQUIRE(shots->size() == 5);
  CHECK((*shots)[0].what == "t 0.25");
  CHECK((*shots)[1].what == "t 0.75");
  CHECK((*shots)[2].what.find("times only") != std::string::npos);
  CHECK((*shots)[4].clamped);
  CHECK((*shots)[4].reference == 4);
  for (const VerdictShot& shot : *shots)
    CHECK(shot.floors.image_db == (shot.clamped ? kWarpVerdictFloors : kDrbaVerdictFloors).image_db);
  for (const Warped& w : backend.warps) CHECK(w.motion.at_instant);
  check_doubled_frames(backend);
  check_global_motion(backend, "warp_blend_ring", {true});
  // Without SPAN, nothing at twice the size.
  RecordingBackend alone;
  Engine alone_engine({"pair01", "pair12"}, {"flow", "mask"});
  REQUIRE(drba_verdict_pass(alone, alone_engine,
                            {.geometry = kernels::rife_geometry(kWidth, kHeight),
                             .width = kWidth,
                             .height = kHeight,
                             .motion = true,
                             .play = {.doubled = false}}));
  CHECK(std::ranges::all_of(alone.warps, [](const Warped& w) { return w.width == kWidth; }));
}

// Both sides of the verdict as check_chain_kernels plays them, on two backends that agree on every image: a
// shot of one side only is what refuses the network.
TEST_CASE("Verdict passes: with or without SPAN, both sides give the same shots", "[app][kernel_verdict]") {
  const bool span = GENERATE(true, false);
  const bool drba = GENERATE(true, false);
  const bool ring = GENERATE(true, false);
  CAPTURE(span, drba, ring);
  ChainEngines chain;
  if (span) chain.engine = std::make_unique<Engine>(std::vector<std::string>{}, std::vector<std::string>{});
  chain.drba_motion = drba;
  if (!drba)
    chain.rife_motion = std::make_unique<Engine>(std::vector<std::string>{}, std::vector<std::string>{});
  const WarpPlay play = played_warp(chain, PlaySettings{});
  const auto pass = [&](const WarpPlay& side) {
    RecordingBackend backend;
    Engine engine(drba ? std::vector<std::string>{"pair01", "pair12"} : std::vector<std::string>{"input"},
                  {"flow", "mask"});
    const kernels::RifeGeometry geometry = kernels::rife_geometry(kWidth, kHeight);
    return drba
               ? drba_verdict_pass(
                     backend, engine,
                     {.geometry = geometry, .width = kWidth, .height = kHeight, .motion = true, .play = side})
               : rife_verdict_pass(backend, engine,
                                   {.geometry = geometry,
                                    .width = kWidth,
                                    .height = kHeight,
                                    .motion = true,
                                    .play = side});
  };
  const RingSlotDesc slot{.width = kWidth, .height = kHeight};
  const VerdictRuns runs{
      .reference = [&](std::span<const std::size_t>)
          -> std::expected<std::vector<std::expected<VerdictShots, Refusal>>, Refusal> {
        std::vector<std::expected<VerdictShots, Refusal>> shots;
        shots.push_back(pass(play));
        return shots;
      },
      .native = [&](std::size_t) { return pass(cuda_side(play, ring ? &slot : nullptr)); }};
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-verdict-sides.tsv";
  std::filesystem::remove(file);
  const std::vector<VerdictNetwork> networks{{.key = {}, .label = "motion"}};
  const ChainJudgement judged = judge_networks(file, networks, true, runs);
  std::filesystem::remove(file);
  REQUIRE(judged.networks.size() == 1);
  INFO(judged.networks[0].reason);
  CHECK(judged.networks[0].outcome == NetworkOutcome::Passed);
  CHECK_FALSE(moves_to_vulkan(judged));
}

// An engine called on another lane than its own moves to that lane's activation area, and the area it leaves
// stays allocated for the whole playback (gpu/nvidia/sched/lanes.cpp).
TEST_CASE("Verdict passes: the motion networks run on the lane where the chain plays them",
          "[app][kernel_verdict]") {
  const gpu::Lane lane = GENERATE(gpu::Lane::Upscale, gpu::Lane::Interpolate);
  const auto on_lane = [&](const RecordingBackend& backend) {
    return !backend.ran.empty() &&
           std::ranges::all_of(backend.ran, [&](gpu::Lane ran) { return ran == lane; });
  };
  RecordingBackend rife;
  Engine rife_engine({"input"}, {"flow", "mask"});
  REQUIRE(rife_verdict_pass(rife, rife_engine,
                            {.geometry = kernels::rife_geometry(kWidth, kHeight),
                             .width = kWidth,
                             .height = kHeight,
                             .lane = lane}));
  CHECK(on_lane(rife));
  RecordingBackend drba;
  Engine drba_engine({"pair01", "pair12"}, {"flow", "mask"});
  REQUIRE(drba_verdict_pass(drba, drba_engine,
                            {.geometry = kernels::rife_geometry(kWidth, kHeight, kernels::kDrbaAlign),
                             .width = kWidth,
                             .height = kHeight,
                             .lane = lane}));
  CHECK(on_lane(drba));
}

TEST_CASE("Verdict passes: GMFSS judges the next pair, which takes over the first one's features",
          "[app][kernel_verdict]") {
  const bool splats_itself = GENERATE(false, true);  // the fusion, or the backend
  const bool one_lane = GENERATE(true, false);       // as in playback, or with --gmfss-lanes
  CAPTURE(splats_itself, one_lane);
  const gpu::Lane pair_lane = played_lane(gpu::Lane::Pair, one_lane);
  const gpu::Lane fusion_lane = played_lane(gpu::Lane::Interpolate, one_lane);
  RecordingBackend backend;
  std::vector<std::string> pair_outputs;
  std::vector<std::string> fusion_inputs;
  for (int side = 0; side < 2; ++side) {
    pair_outputs.push_back(std::format("half{}", side));
    pair_outputs.push_back(std::format("feature{}_1", side));
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      if (level > 1) pair_outputs.push_back(std::format("source{}_{}", side, level));
      pair_outputs.push_back(std::format("motion{}_{}", side, level));
      fusion_inputs.push_back(std::format("warped{}_{}", side, level));
    }
  }
  fusion_inputs.emplace_back("time");
  Engine pair({"frames"}, pair_outputs);
  Engine fusion(splats_itself ? pair_outputs : fusion_inputs, {"output"});
  fusion.takes_instants = splats_itself;
  const auto shots =
      gmfss_verdict_pass(backend, pair, fusion,
                         {.geometry = kernels::rife_geometry(kWidth, kHeight, kernels::kGmfssAlign),
                          .width = kWidth,
                          .height = kHeight,
                          .pair_lane = pair_lane,
                          .fusion_lane = fusion_lane});
  INFO((shots ? "" : shots.error().detail));
  REQUIRE(shots);
  CHECK(pair.pairs == std::vector<bool>{false, true});
  CHECK(backend.ran == std::vector{pair_lane, fusion_lane, fusion_lane, pair_lane, fusion_lane});
  REQUIRE(shots->size() == 3);
  CHECK((*shots)[0].what == "t 0.25");
  CHECK((*shots)[1].what == "t 0.50");
  CHECK((*shots)[2].what == "pair 1 t 0.25");
  CHECK((splats_itself ? fusion.instants : backend.splats) == std::vector<float>{0.25F, 0.5F, 0.25F});
  CHECK((splats_itself ? backend.splats : fusion.instants).empty());
  // The second pair keeps its poses from the motion of the first one, which it left in place.
  CHECK(backend.posed == std::vector<float>{0.25F});
  REQUIRE(backend.rated.size() == 1);
  CHECK(backend.rated[0].first != 0);
  CHECK(backend.rated[0].first != backend.rated[0].second);
  for (const VerdictShot& shot : *shots)
    CHECK(shot.floors.line_db == gmfss_verdict_floors(kWidth, kHeight).line_db);
}

TEST_CASE("Verdict passes: the ingestion reads host frames of the source's colour with playback's spec",
          "[app][kernel_verdict]") {
  for (const bool fused : {true, false}) {
    RecordingBackend backend;
    backend.fused_deband = fused;
    const IngestProbe probe{.width = 2 * kWidth,
                            .height = 2 * kHeight,
                            .color = {.matrix = ColorMatrix::Bt2020Ncl, .range = ColorRange::Full},
                            .out_width = kWidth,
                            .out_height = kHeight,
                            .spec = {.reduce = {.kind = gpu::ReduceKind::Spline36}},
                            .deband = true};
    const auto shots = ingest_verdict_pass(backend, probe);
    INFO((shots ? "" : shots.error().detail));
    REQUIRE(shots);
    REQUIRE(shots->size() == 2);
    REQUIRE(backend.ingested.size() == 2);
    CHECK(backend.ingested[0].format == PixelFormat::Nv12);
    CHECK(backend.ingested[1].format == PixelFormat::P010);
    for (std::size_t i = 0; i < 2; ++i) {
      const DecodedFrame& frame = backend.ingested[i];
      CHECK(frame.width == 2 * kWidth);
      CHECK(frame.color.matrix == ColorMatrix::Bt2020Ncl);
      CHECK(frame.color.range == ColorRange::Full);
      REQUIRE(frame.data);
      CHECK(frame.data->memory() == FrameMemory::Host);
      CHECK(frame.data->plane_count() == 2);
      // P010: two bytes a sample, luma rows of at least the width.
      CHECK(frame.data->host_stride(0) >= static_cast<std::size_t>(2 * kWidth) * (i == 0 ? 1U : 2U));
      CHECK(backend.specs[i].reduce.kind == gpu::ReduceKind::Spline36);
      CHECK(backend.specs[i].deband == fused);
    }
    // Without the fused debanding, the debanding follows the ingestion, like playback.
    CHECK(backend.debanded == (fused ? 0 : 2));
  }
}

TEST_CASE("Verdict passes: the ingestion of a source NVDEC does not take is judged in its planar format",
          "[app][kernel_verdict]") {
  for (const PixelFormat planar : {PixelFormat::Yuv420p10, PixelFormat::Yuv444p16}) {
    const bool whole_chroma = planar == PixelFormat::Yuv444p16;
    RecordingBackend backend;
    const auto shots = ingest_verdict_pass(
        backend,
        {.width = kWidth, .height = kHeight, .out_width = kWidth, .out_height = kHeight, .planar = planar});
    INFO((shots ? "" : shots.error().detail));
    REQUIRE(shots);
    REQUIRE(shots->size() == 3);
    CHECK((*shots)[2].reference == 2);
    REQUIRE(backend.ingested.size() == 3);
    const DecodedFrame& frame = backend.ingested[2];
    CHECK(frame.format == planar);
    REQUIRE(frame.data);
    REQUIRE(frame.data->plane_count() == 3);
    const auto chroma_width = static_cast<std::size_t>(whole_chroma ? kWidth : kWidth / 2);
    const auto chroma_height = static_cast<std::size_t>(whole_chroma ? kHeight : kHeight / 2);
    for (int plane = 1; plane < 3; ++plane) {
      CHECK(frame.data->host_stride(plane) >= 2 * chroma_width);
      CHECK(frame.data->host_plane(plane).size() == frame.data->host_stride(plane) * chroma_height);
    }
    // Cb and Cr each in their plane: the scene is not gray.
    CHECK_FALSE(std::ranges::equal(frame.data->host_plane(1), frame.data->host_plane(2)));
  }
}

}  // namespace
}  // namespace kirari::app::play
