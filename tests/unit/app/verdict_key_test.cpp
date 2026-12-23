// What replays a kernel verdict (app/play/engines/kernel_verdict.h, verdict_key_text): the trial bits that
// the network's CUDA kernels read, and the bench variables that change them (player/bench_env.h).
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/engines/kernel_verdict.h"
#include "app/play/player/bench_env.h"
#include "app/play/player/trial_options.h"
#include "gpu/gmfss_trials.h"
#include "gpu/rife_trials.h"

namespace kirari::app::play {
namespace {

struct Model {
  std::filesystem::path dir;
  std::filesystem::path path;
  explicit Model(const std::string& name)
      : dir(kirari::test::scratch_root() / ("kirari-verdict-key-" + name)), path(dir / "model.onnx") {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::ofstream(path) << "model";
  }
  ~Model() { std::filesystem::remove_all(dir); }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
};

KernelVerdictKey key_of(const std::string& network, const std::filesystem::path& model,
                        std::uint32_t trials = 0) {
  return {.network = network,
          .card = "RTX 4070 Ti",
          .driver = "CUDA 13.0 · 590.1",
          .module = "libkirari_backend_cuda.so:10:1",
          .model = model,
          .width = 1920,
          .height = 1088,
          .trials = trials};
}

TEST_CASE("Verdict key: \"Speed over precision\" replays the networks whose CUDA kernels read it",
          "[app][kernel_verdict]") {
  const Model model("strict");
  // The CUDA backend turns fast GMFlow off (gpu/backend.h): the verdict of the other kernels does not hold
  // for GMFSS.
  CHECK(verdict_key_text(key_of("gmfss", model.path, gpu::kStrictPrecision)) !=
        verdict_key_text(key_of("gmfss", model.path)));
  // SPAN, TemporalFix, RIFE and DistilDRBA (its dedicated tail sums in f32 either way) do not read it.
  for (const std::string network :
       {"span", "temporalfix-half", "rife-motion", "rife-image", "drba-motion", "drba-image"}) {
    INFO(network);
    CHECK(verdict_key_text(key_of(network, model.path, gpu::kStrictPrecision)) ==
          verdict_key_text(key_of(network, model.path)));
  }
}

TEST_CASE("Verdict key: each trial bit replays only the networks that read it", "[app][kernel_verdict]") {
  const Model model("bits");
  const auto changes = [&](const std::string& network, std::uint32_t bits) {
    return verdict_key_text(key_of(network, model.path, bits)) !=
           verdict_key_text(key_of(network, model.path));
  };
  CHECK(changes("span", gpu::kDisableSharp1Winograd));
  CHECK_FALSE(changes("span", gpu::kTrialPackedWarp | gpu::kPoseField | gpu::kTrialGmfssDirectSplats));
  CHECK(changes("rife-motion", gpu::kTrialPackedWarp));
  CHECK(changes("rife-motion-cubic", gpu::kPoseField));
  CHECK(changes("drba-motion", gpu::kTrialPackedWarp));
  CHECK(changes("gmfss", gpu::kTrialGmfssDirectSplats));
  CHECK_FALSE(changes("gmfss", gpu::kTrialPackedWarp | gpu::kDisableSharp1Winograd));
  // TemporalFix reads none of them: the interpolation bits no longer replay its verdict.
  CHECK_FALSE(changes("temporalfix-full", gpu::kTrialPackedWarp | gpu::kPoseField |
                                              gpu::kTrialGmfssDirectSplats | gpu::kDisableSharp1Winograd |
                                              gpu::kStrictPrecision));
  // The Vulkan-only bits replay nothing; a bit placed nowhere stays in every key.
  CHECK_FALSE(changes("drba-motion", gpu::kTrialVkNoMatrix | gpu::kReferenceKernels | gpu::kTrialVkAutotune));
  CHECK(changes("temporalfix-full", 1U << 30U));
  // The crash key names no network of the list: every bit stays in it.
  CHECK(changes("crash", gpu::kStrictPrecision));
}

TEST_CASE("Verdict key: a bench variable of the CUDA kernels has its own verdict", "[app][kernel_verdict]") {
  const Model model("bench");
  const std::filesystem::path file = model.dir / "kernel-verdicts.tsv";
  const KernelVerdictKey plain = key_of("temporalfix-half", model.path);
  KernelVerdictKey bench = plain;
  bench.bench = bench_text(std::array{BenchVariable{"KIRARI_AB_TFIX_SUMS", "f32"}});
  CHECK(bench.bench == "KIRARI_AB_TFIX_SUMS=f32");
  CHECK(verdict_key_text(bench) != verdict_key_text(plain));
  // A refusal written during the bench does not send playback without the variable to Vulkan, and the
  // default kernels' verdict does not pass the bench's.
  REQUIRE(keep_verdict(file, bench, {.state = VerdictState::Refused, .psnr_db = 20.0}));
  CHECK_FALSE(cached_verdict(file, plain));
  REQUIRE(keep_verdict(file, plain, {.state = VerdictState::Passed, .psnr_db = 45.0}));
  KernelVerdictKey other = plain;
  other.bench = "KIRARI_AB_TFIX_SUMS=mixed";
  CHECK_FALSE(cached_verdict(file, other));
  REQUIRE(cached_verdict(file, bench));
  CHECK(cached_verdict(file, bench)->state == VerdictState::Refused);
  // Outside a bench, the key text is the one of the lines already kept.
  KernelVerdictKey empty = plain;
  empty.bench = bench_text(std::array{BenchVariable{"KIRARI_AB_TFIX_SUMS", nullptr}});
  CHECK(verdict_key_text(empty) == verdict_key_text(plain));
}

TEST_CASE("Verdict key: the bench variables are those of the trial registry", "[app][kernel_verdict]") {
  const auto variables = cuda_bench_variables();
  REQUIRE_FALSE(variables.empty());
  for (const BenchVariable& variable : variables) {
    INFO(variable.name);
    CHECK(variable.name.starts_with("KIRARI_AB_"));
    CHECK(std::ranges::find(kTrialEnv, variable.name, &TrialOption::name) != std::ranges::end(kTrialEnv));
  }
  // The log and the report give them all: a line of the registry left out would go unsaid.
  std::vector<std::string_view> all;
  for (const auto& known : {variables, other_bench_variables()})
    for (const BenchVariable& variable : known) all.push_back(variable.name);
  std::vector<std::string_view> registered;
  for (const TrialOption& entry : kTrialEnv) registered.push_back(entry.name);
  std::ranges::sort(all);
  std::ranges::sort(registered);
  CHECK(all == registered);
  CHECK(bench_text(std::array{BenchVariable{"KIRARI_AB_A", "1"}, BenchVariable{"KIRARI_AB_B", nullptr},
                              BenchVariable{"KIRARI_AB_C", "f32"}}) == "KIRARI_AB_A=1,KIRARI_AB_C=f32");
}

}  // namespace
}  // namespace kirari::app::play
