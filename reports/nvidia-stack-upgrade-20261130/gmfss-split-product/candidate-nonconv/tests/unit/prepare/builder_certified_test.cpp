#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "bench.h"
#include "prepare/cache.h"
#include "prepare/gmfss_fusion_certified.h"
#include "prepare/gmfss_split115.h"

using namespace kirari::prepare;
using kirari::RefusalCode;
using namespace kirari::prepare::test_bench;

namespace {
void raw(TrtexecConfig& config) {
  config.raw_vendor = true;
  // Le faux constructeur commun annonce 11.3 b99 ; l'éligibilité réelle 11.5 est testée séparément.
  config.prebuilt_runtime_build = 99;
  config.raw_runtime_dir = config.trtexec.parent_path();
  config.trtexec_sha256 = sha256_file(config.trtexec).value();
  config.prebuilt_builder_sha256 = config.trtexec_sha256;
}
}  // namespace

TEST_CASE("Certificat GMFSS 11.5 : classe et politique exactes", "[prepare][builder][certified115]") {
  TrtexecConfig config;
  config.raw_vendor = true;
  config.runtime = {.major = 11, .minor = 5, .headers_build = 63, .cuda_runtime = 13050};
  config.prebuilt_runtime_build = 63;
  config.prebuilt_builder_sha256 = "af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85";
  config.device = {.name = "NVIDIA GeForce RTX 4070 Ti", .sm_major = 8, .sm_minor = 9};
  const kirari::gpu::ModelSpec model{.sha256 = std::string(kGmfssFusion1080T2Sha),
                                     .precision = kirari::gpu::TensorType::F16,
                                     .tuned = false};
  const auto shape = fixed(3, 576, 960);
  CHECK(certified_115_raw_identity(config));
#if defined(__linux__) && defined(__x86_64__)
  CHECK(gmfss_fusion_requires_certified(model, config, shape));
#else
  CHECK_FALSE(gmfss_fusion_requires_certified(model, config, shape));
#endif
  CHECK_FALSE(gmfss_fusion_requires_certified(model, config, kHd));
  auto other = model;
  other.tuned = true;
  CHECK_FALSE(gmfss_fusion_requires_certified(other, config, shape));
  other = model;
  other.sha256[0] = '0';
  CHECK_FALSE(gmfss_fusion_requires_certified(other, config, shape));
  auto bad = config;
  bad.device.name = "NVIDIA GeForce RTX 4080";
  CHECK_FALSE(gmfss_fusion_requires_certified(model, bad, shape));
  bad = config;
  bad.runtime.cuda_runtime = 13040;
  CHECK_FALSE(certified_115_raw_identity(bad));
  CHECK(gmfss_fusion_requires_certified(model, bad, shape) ==
        gmfss_fusion_requires_certified(model, config, shape));
  bad = config;
  bad.prebuilt_runtime_build = 99;
  CHECK_FALSE(certified_115_raw_identity(bad));
  CHECK(gmfss_fusion_requires_certified(model, bad, shape) ==
        gmfss_fusion_requires_certified(model, config, shape));
  bad = config;
  bad.prebuilt_builder_sha256[0] = '0';
  CHECK_FALSE(certified_115_raw_identity(bad));
  CHECK(gmfss_fusion_requires_certified(model, bad, shape) ==
        gmfss_fusion_requires_certified(model, config, shape));
  bad = config;
  bad.raw_vendor = false;
  CHECK_FALSE(certified_115_raw_identity(bad));
  CHECK(gmfss_fusion_requires_certified(model, bad, shape) ==
        gmfss_fusion_requires_certified(model, config, shape));
  bad = config;
  bad.runtime.minor = 3;
  CHECK_FALSE(certified_115_raw_identity(bad));
  CHECK_FALSE(gmfss_fusion_requires_certified(model, bad, shape));
  bad = config;
  bad.hwc8_output = true;
  CHECK_FALSE(gmfss_fusion_requires_certified(model, bad, shape));
  const auto certified = gmfss_certified_config(config);
  CHECK(certified.cache_only);
  CHECK(certified.certified_recipe == CertifiedRecipe::GmfssFusion115);
}

TEST_CASE("GMFSS séparé : route froide distincte et cache seul conservé",
          "[prepare][builder][certified115]") {
  TrtexecConfig config;
  config.raw_vendor = true;
  config.runtime = {.major = 11, .minor = 5, .headers_build = 63, .cuda_runtime = 13050};
  config.prebuilt_runtime_build = 63;
  config.prebuilt_builder_sha256 = "af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85";
  config.device.name = "NVIDIA GeForce RTX 4070 Ti";
  config.device.sm_major = 8;
  config.device.sm_minor = 9;
  config.cache_only = true;
  config.prewarm_cache = true;
  const auto cold = gmfss_split115_config(config);
  CHECK(cold.cache_only);
  CHECK_FALSE(cold.prewarm_cache);
  CHECK_FALSE(cold.prebuilt_plans);
  CHECK(cold.maximum_build_attempts() == 1);
  CHECK(cold.certified_recipe == CertifiedRecipe::GmfssSplit115);
  CHECK(recipe_timing_cache(cold) != recipe_timing_cache(config));
  const auto args = trtexec_arguments(
      {.onnx = "source.onnx", .engine = "out.engine", .timing_cache = {}, .layer_info = "layers.json"},
      kGmfssSplit115Settings, 0);
  CHECK(std::ranges::find(args, "--builderOptimizationLevel=3") != args.end());
  CHECK(std::ranges::find(args, "--tilingOptimizationLevel=0") != args.end());
  CHECK(std::ranges::find(args, "--noCompilationCache") != args.end());
  CHECK(std::ranges::find(args, "--noTF32") != args.end());
  CHECK(std::ranges::none_of(args, [](const auto& a) { return a.starts_with("--timingCacheFile="); }));
}

TEST_CASE("Certificat : identité distincte et pas de reprise d'un plan froid homonyme",
          "[prepare][builder][certified115]") {
  Bench bench("ok");
  raw(bench.config);
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  const auto historical = bench.plan(kHd);
  const auto timing = recipe_timing_cache(bench.config);
  bench.config.certified_recipe = CertifiedRecipe::GmfssFusion115;
  bench.config.cache_only = true;
  const auto certified = bench.plan(kHd);
  CHECK(certified.engine != historical.engine);
  CHECK(certified.prebuilt_file != historical.prebuilt_file);
  CHECK(recipe_timing_cache(bench.config) != timing);
  auto drba = bench.config;
  drba.certified_recipe = CertifiedRecipe::Drba4k115;
  CHECK(plan_build(drba, bench.model, read_model(bench.model, "input").value(), kHd).value().engine !=
        certified.engine);
  CHECK(recipe_timing_cache(drba) != recipe_timing_cache(bench.config));
  const EngineCheck guard = [](const auto&) -> std::expected<void, kirari::Refusal> { return {}; };
  CHECK(test::refusal(TrtexecBuilder(bench.config, {}, guard).build(bench.model, kHd, progress)) ==
        RefusalCode::FieldMissing);
  CHECK(bench.builder_calls() == 1);
}

TEST_CASE("Certificat : import signé simulé, reçu et garde sur chaque reprise",
          "[prepare][builder][certified115]") {
  Bench bench("ok");
  raw(bench.config);
  bench.config = gmfss_certified_config(bench.config);
  // Le fournisseur du plan est l'instance autorisée par le lecteur, pas un fichier choisi par le cache.
  bench.config.certified_recipe = CertifiedRecipe::GmfssFusion115;
  bench.config.cache_only = true;
  const auto plan = bench.plan(kHd);
  const auto package = bench.dir_ / "paquet/prebuilt" / plan.prebuilt_file;
  constexpr std::string_view bytes = "plan certifié";
  test::write_file(package, bytes);
  bench.config.prebuilt_plans =
      std::make_shared<const std::vector<kirari::gpu::PrebuiltPlan>>(std::vector<kirari::gpu::PrebuiltPlan>{
          {.name = plan.prebuilt_file, .path = package, .size = bytes.size(), .sha256 = sha256_hex(bytes)}});
  int checked = 0;
  bool accepted = true;
  const EngineCheck guard = [&](const auto&) -> std::expected<void, kirari::Refusal> {
    ++checked;
    if (!accepted) return kirari::refuse(RefusalCode::ModelMismatch, "tactique refusée");
    return {};
  };
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config, {}, guard).build(bench.model, kHd, progress));
  CHECK(checked == 1);
  bench.config.prebuilt_plans.reset();
  auto reused = TrtexecBuilder(bench.config, {}, guard).build(bench.model, kHd, progress);
  REQUIRE(reused);
  CHECK(reused->reused);
  CHECK(checked == 2);
  accepted = false;
  CHECK(test::refusal(TrtexecBuilder(bench.config, {}, guard).build(bench.model, kHd, progress)) ==
        RefusalCode::ModelMismatch);
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::FieldMissing);
  CHECK(bench.builder_calls() == 0);
}

TEST_CASE("Certificat : production privée refusée ne publie ni plan ni timing",
          "[prepare][builder][certified115]") {
  Bench bench("prewarm-needed");
  raw(bench.config);
  bench.config.certified_recipe = CertifiedRecipe::GmfssFusion115;
  bench.config.prewarm_cache = true;
  const auto plan = bench.plan(kHd);
  int checked = 0;
  const EngineCheck guard = [&](const auto&) -> std::expected<void, kirari::Refusal> {
    ++checked;
    return kirari::refuse(RefusalCode::ModelMismatch, "tactique refusée");
  };
  Steps steps;
  auto progress = steps.progress();
  CHECK(test::refusal(TrtexecBuilder(bench.config, {}, guard).build(bench.model, kHd, progress)) ==
        RefusalCode::ModelMismatch);
  CHECK(checked == 1);
  CHECK(bench.builder_calls() == 2);
  CHECK_FALSE(test::fs::exists(plan.engine));
  CHECK_FALSE(test::fs::exists(recipe_timing_cache(bench.config)));
}

TEST_CASE("Certificat GMFSS : aucun plan vide ou au-delà de 64 Mio", "[prepare][builder][certified115]") {
  test::TempDir dir;
  const auto plan = dir / "fusion.engine";
  CHECK(test::refusal(gmfss_certified_plan_size(plan)) == RefusalCode::ModelMismatch);
  test::write_file(plan, "");
  CHECK(test::refusal(gmfss_certified_plan_size(plan)) == RefusalCode::ModelMismatch);
  test::write_file(plan, "x");
  CHECK(gmfss_certified_plan_size(plan));
  test::fs::resize_file(plan, (std::uintmax_t{64} << 20U) + 1);
  CHECK(test::refusal(gmfss_certified_plan_size(plan)) == RefusalCode::ModelMismatch);
}
