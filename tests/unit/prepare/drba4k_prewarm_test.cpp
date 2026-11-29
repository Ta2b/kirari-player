#include "prepare/drba4k_prewarm.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "bench.h"
#include "support.h"

using namespace kirari::prepare;
using kirari::RefusalCode;
using kirari::gpu::TensorType;
using namespace kirari::prepare::test_bench;

TEST_CASE("DistilDRBA 4K : recette classique réservée au graphe et à l'appareil qualifiés",
          "[prepare][builder][prewarm]") {
  TrtexecConfig cfg;
  cfg.runtime = {.major = 11, .minor = 3, .patch = 0, .headers_build = 99};
  cfg.prebuilt_runtime_build = 99;
  cfg.device = {.name = "NVIDIA GeForce RTX 4070 Ti", .sm_major = 8, .sm_minor = 9};
  kirari::gpu::ModelSpec model{.sha256 = "33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648"};
  const auto shape = fixed(7, 2176, 3840);
#if defined(__linux__)
  CHECK(drba4k_prefers_classic(model, cfg, shape));
#else
  CHECK_FALSE(drba4k_prefers_classic(model, cfg, shape));
#endif
  CHECK_FALSE(drba4k_prefers_classic(model, cfg, fixed(7, 1088, 1920)));
  auto dynamic = shape;
  dynamic.min.dims[2] = 1088;
  CHECK_FALSE(drba4k_prefers_classic(model, cfg, dynamic));
  auto other = model;
  other.sha256[0] = '0';
  CHECK_FALSE(drba4k_prefers_classic(other, cfg, shape));
  other = model;
  other.tuned = false;
  CHECK_FALSE(drba4k_prefers_classic(other, cfg, shape));
  other = model;
  other.precision = TensorType::F32;
  CHECK_FALSE(drba4k_prefers_classic(other, cfg, shape));
  auto bad = cfg;
  bad.hwc8_io = true;
  CHECK_FALSE(drba4k_prefers_classic(model, bad, shape));
  bad = cfg;
  bad.hwc8_output = true;
  CHECK_FALSE(drba4k_prefers_classic(model, bad, shape));
  bad = cfg;
  bad.runtime.minor = 5;
  CHECK_FALSE(drba4k_prefers_classic(model, bad, shape));
  bad = cfg;
  bad.prebuilt_runtime_build = 63;
  CHECK_FALSE(drba4k_prefers_classic(model, bad, shape));
  bad = cfg;
  bad.device.sm_minor = 6;
  CHECK_FALSE(drba4k_prefers_classic(model, bad, shape));
}

#if defined(__linux__)
TEST_CASE("Recette classique : clé distincte, cache de tactiques isolé, deux passes sans plan froid",
          "[prepare][builder][prewarm]") {
  Bench bench("prewarm-needed", {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  bench.config.prebuilt_builder_sha256 = std::string(64, 'a');
  bench.config.prebuilt_runtime_build = 99;
  const auto shape = fixed(7, 2176, 3840);
  const auto old = bench.plan(shape);
  test::write_file(device_timing_cache(bench.config), "historique\n");
  Steps steps;
  auto progress = steps.progress();
  const auto made = build_preferred_classic(bench.config, bench.model, shape, progress, {});
  REQUIRE(made);
  CHECK(bench.builder_calls() == 2);
  CHECK(made->path != old.engine);
  CHECK_FALSE(test::fs::exists(old.engine));
  CHECK(bench.timing_cache() == std::vector<std::string>{"historique"});
  auto classic = bench.config;
  classic.classic_prewarm = classic.prewarm_cache = true;
  const auto plan = plan_build(classic, bench.model, read_model(bench.model, "input").value(), shape).value();
  CHECK(made->path == plan.engine);
  CHECK(plan.settings.find("--builderOptimizationLevel=3") != std::string::npos);
  CHECK(plan.settings.find("--tilingOptimizationLevel=0") != std::string::npos);
  CHECK(plan.settings.find("--builderOptimizationLevel=5") == std::string::npos);
  REQUIRE_FALSE(plan.prebuilt_file.empty());
  CHECK(plan.prebuilt_file != old.prebuilt_file);
  CHECK(recipe_timing_cache(classic) != device_timing_cache(classic));
  CHECK(test::fs::exists(recipe_timing_cache(classic)));
}

TEST_CASE("Recette classique : le plan historique valide reste réutilisable sans construction",
          "[prepare][builder][prewarm]") {
  Bench bench("ok", {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  const auto shape = fixed(7, 2176, 3840);
  Steps steps;
  auto progress = steps.progress();
  const auto old = TrtexecBuilder(bench.config).build(bench.model, shape, progress);
  REQUIRE(old);
  bench.config.cache_only = true;
  auto again = steps.progress();
  const auto reused = build_preferred_classic(bench.config, bench.model, shape, again, {});
  REQUIRE(reused);
  CHECK(reused->path == old->path);
  CHECK(reused->reused);
  CHECK(bench.builder_calls() == 1);
}

TEST_CASE("Recette classique : cache seul sans plan, et rapport de préchauffage absent, refusent",
          "[prepare][builder][prewarm]") {
  const auto mode = GENERATE("no-layers", "prewarm-changed-inspector", "classic-too-large");
  Bench bench(mode, {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  const auto shape = fixed(7, 2176, 3840);
  bench.config.cache_only = true;
  Steps steps;
  auto progress = steps.progress();
  CHECK(test::refusal(build_preferred_classic(bench.config, bench.model, shape, progress, {})) ==
        RefusalCode::FieldMissing);
  CHECK(bench.builder_calls() == 0);
  bench.config.cache_only = false;
  auto again = steps.progress();
  CHECK(test::refusal(build_preferred_classic(bench.config, bench.model, shape, again, {})) ==
        RefusalCode::BuilderFailed);
  CHECK(bench.builder_calls() == 2);
  CHECK_FALSE(test::fs::exists(bench.plan(shape).engine));
  auto classic = bench.config;
  classic.classic_prewarm = classic.prewarm_cache = true;
  const auto plan = plan_build(classic, bench.model, read_model(bench.model, "input").value(), shape).value();
  CHECK_FALSE(test::fs::exists(plan.engine));
  CHECK_FALSE(test::fs::exists(recipe_timing_cache(classic)));
  CHECK(test::stage_count(bench.cache()) == 0);
}
#endif
