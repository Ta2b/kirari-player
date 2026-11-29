#include "prepare/drba4k_prewarm.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "bench.h"
#include "prepare/cache.h"
#include "prepare/prebuilt_plan.h"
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
TEST_CASE("Recette classique : un plan compact v1 non qualifié ne peut pas être repris",
          "[prepare][builder][prewarm][drba4k-guard]") {
  Bench bench("ok", {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  bench.config.prebuilt_builder_sha256 = std::string(64, 'a');
  bench.config.prebuilt_runtime_build = 99;
  bench.config.cache_only = true;
  const auto shape = fixed(7, 2176, 3840);
  auto classic = bench.config;
  classic.classic_prewarm = classic.prewarm_cache = true;
  const auto source = read_model(bench.model, "input").value();
  const auto plan = plan_build(classic, bench.model, source, shape).value();
  const EngineIdentity previous{.content = source.content_key,
                                .settings = plan.settings,
                                .runtime = classic.runtime.token(),
                                .device = classic.device.token(),
                                .build_environment = command_line_version()};
  const auto old = classic.cache_dir / engine_name(previous).value();
  REQUIRE(produce_once({.destination = old}, [](const auto& path) -> std::expected<void, kirari::Refusal> {
    test::write_file(path, "plan compact v1 non qualifié");
    return {};
  }));
  Steps steps;
  auto progress = steps.progress();
  const auto result = build_preferred_classic(bench.config, bench.model, shape, progress, {}, {});
  CHECK_FALSE(result);
  if (!result) CHECK(result.error().code == RefusalCode::FieldMissing);
  CHECK(bench.builder_calls() == 0);
  CHECK(test::fs::exists(old));
  CHECK(plan.engine != old);
  const auto old_portable =
      prebuilt_engine_name(previous, classic.device, prebuilt_platform(), classic.prebuilt_builder_sha256,
                           classic.prebuilt_runtime_build)
          .value();
  CHECK(plan.prebuilt_file != old_portable);
}

TEST_CASE("Recette classique : un plan compact sans reçu n'est pas une qualification",
          "[prepare][builder][prewarm][drba4k-receipt]") {
  Bench bench("ok", {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  const auto shape = fixed(7, 2176, 3840);
  auto classic = bench.config;
  classic.classic_prewarm = classic.prewarm_cache = true;
  const auto plan = plan_build(classic, bench.model, read_model(bench.model, "input").value(), shape).value();
  test::write_file(plan.engine, "plan copié sans reçu");
  bench.config.cache_only = true;
  Steps steps;
  auto progress = steps.progress();
  const auto result = build_preferred_classic(bench.config, bench.model, shape, progress, {}, {});
  CHECK_FALSE(result);
  if (!result) CHECK(result.error().code == RefusalCode::FieldMissing);
  CHECK(bench.builder_calls() == 0);
  CHECK_FALSE(test::fs::exists(CacheEntry{.destination = plan.engine}.digest_file()));
}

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
  const auto made = build_preferred_classic(bench.config, bench.model, shape, progress, {}, {});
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
  const auto reused = build_preferred_classic(bench.config, bench.model, shape, again, {}, {});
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
  CHECK(test::refusal(build_preferred_classic(bench.config, bench.model, shape, progress, {}, {})) ==
        RefusalCode::FieldMissing);
  CHECK(bench.builder_calls() == 0);
  bench.config.cache_only = false;
  auto again = steps.progress();
  CHECK(test::refusal(build_preferred_classic(bench.config, bench.model, shape, again, {}, {})) ==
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

TEST_CASE("Recette classique : un contrôle numérique refusé ne publie ni plan ni tactiques",
          "[prepare][builder][prewarm][drba4k-guard]") {
  Bench bench("prewarm-needed", {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  const auto shape = fixed(7, 2176, 3840);
  auto classic = bench.config;
  classic.classic_prewarm = classic.prewarm_cache = true;
  const auto plan = plan_build(classic, bench.model, read_model(bench.model, "input").value(), shape).value();
  int compact_checks = 0, legacy_checks = 0;
  Steps steps;
  auto progress = steps.progress();
  const auto result = build_preferred_classic(
      bench.config, bench.model, shape, progress,
      [&](const auto&) -> std::expected<void, kirari::Refusal> {
        ++legacy_checks;
        return {};
      },
      [&](const auto&) -> std::expected<void, kirari::Refusal> {
        ++compact_checks;
        return kirari::refuse(RefusalCode::ModelMismatch, "mire différente");
      });
  CHECK(test::refusal(result) == RefusalCode::ModelMismatch);
  CHECK(compact_checks == 1);
  CHECK(legacy_checks == 0);
  CHECK(bench.builder_calls() == 2);
  CHECK_FALSE(test::fs::exists(plan.engine));
  CHECK_FALSE(test::fs::exists(recipe_timing_cache(classic)));
  CHECK(test::stage_count(bench.cache()) == 0);
}

namespace {

const auto kCompactShape = fixed(7, 2176, 3840);
const test::FakeModel kCompactGraph{.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}};

BuildPlan compact_plan(const Bench& bench, TrtexecConfig config) {
  config.classic_prewarm = config.prewarm_cache = true;
  return plan_build(config, bench.model, read_model(bench.model, "input").value(), kCompactShape).value();
}

void publish_compact(const BuildPlan& plan) {
  REQUIRE(produce_once({.destination = plan.engine, .require_digest = true},
                       [](const auto& path) -> std::expected<void, kirari::Refusal> {
                         test::write_file(path, "plan compact local qualifié");
                         return {};
                       }));
}

void raw_builder(Bench& bench) {
  bench.config.raw_vendor = true;
  bench.config.raw_runtime_dir = bench.config.trtexec.parent_path();
  bench.config.trtexec_sha256 = sha256_file(bench.config.trtexec).value();
  bench.config.prebuilt_builder_sha256 = bench.config.trtexec_sha256;
  bench.config.prebuilt_runtime_build = 99;
}

}  // namespace

TEST_CASE("Recette brute : le compact local historique est repris sous sa propre clé après garde",
          "[prepare][builder][prewarm][drba4k-legacy]") {
  Bench bench("prewarm-needed", kCompactGraph);
  const auto old = compact_plan(bench, bench.config);
  publish_compact(old);
  const auto receipt = CacheEntry{.destination = old.engine}.digest_file();
  const auto bytes = test::read_lines(receipt);
  raw_builder(bench);
  bench.config.cache_only = GENERATE(true, false);
  if (bench.config.cache_only) {
    bench.config.trtexec.clear();
    bench.config.trtexec_sha256.clear();
  }
  const auto raw = compact_plan(bench, bench.config);
  int checks = 0;
  Steps steps;
  auto progress = steps.progress();
  const auto reused =
      build_preferred_classic(bench.config, bench.model, kCompactShape, progress, {},
                              [&](const auto& path) -> std::expected<void, kirari::Refusal> {
                                ++checks;
                                if (path != old.engine)
                                  return kirari::refuse(RefusalCode::ModelMismatch, "mauvaise provenance");
                                return {};
                              });
  REQUIRE(reused);
  CHECK(reused->path == old.engine);
  CHECK(reused->cache_key == old.engine_file);
  CHECK(reused->reused);
  CHECK(checks == 1);
  CHECK(bench.builder_calls() == 0);
  CHECK_FALSE(test::fs::exists(raw.engine));
  CHECK(test::read_lines(receipt) == bytes);
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("Recette brute : le compact historique refusé ne se substitue pas à une construction qualifiée",
          "[prepare][builder][prewarm][drba4k-legacy]") {
  Bench bench("prewarm-needed", kCompactGraph);
  const auto old = compact_plan(bench, bench.config);
  publish_compact(old);
  raw_builder(bench);
  const auto raw = compact_plan(bench, bench.config);
  int old_checks = 0, raw_checks = 0;
  Steps steps;
  auto progress = steps.progress();
  auto result = build_preferred_classic(bench.config, bench.model, kCompactShape, progress, {},
                                        [&](const auto& path) -> std::expected<void, kirari::Refusal> {
                                          if (path == old.engine) {
                                            ++old_checks;
                                            return kirari::refuse(RefusalCode::ModelMismatch,
                                                                  "mire historique différente");
                                          }
                                          ++raw_checks;
                                          return {};
                                        });
  REQUIRE(result);
  CHECK(result->path == raw.engine);
  CHECK_FALSE(result->reused);
  CHECK(old_checks == 1);
  CHECK(raw_checks == 1);
  CHECK(bench.builder_calls() == 2);
  CHECK(test::fs::exists(old.engine));
}

TEST_CASE("Recette brute : le refus fatal de la garde historique interdit toute tentative suivante",
          "[prepare][builder][prewarm][drba4k-legacy]") {
  const auto error = GENERATE(RefusalCode::DeviceLost, RefusalCode::Cancelled);
  Bench bench("prewarm-needed", kCompactGraph);
  const auto old = compact_plan(bench, bench.config);
  publish_compact(old);
  raw_builder(bench);
  const auto raw = compact_plan(bench, bench.config);
  Steps steps;
  auto progress = steps.progress();
  int checks = 0;
  const auto result = build_preferred_classic(bench.config, bench.model, kCompactShape, progress, {},
                                              [&](const auto& path) -> std::expected<void, kirari::Refusal> {
                                                CHECK(path == old.engine);
                                                ++checks;
                                                return kirari::refuse(error, "garde interrompue");
                                              });
  CHECK(test::refusal(result) == error);
  CHECK(checks == 1);
  CHECK(bench.builder_calls() == 0);
  CHECK_FALSE(test::fs::exists(raw.engine));
  CHECK(test::fs::exists(old.engine));
}

TEST_CASE("Recette brute : l'exception historique exige reçu intact et garde compacte",
          "[prepare][builder][prewarm][drba4k-legacy]") {
  const auto mode = GENERATE("sans reçu", "corrompu", "sans garde");
  Bench bench("ok", kCompactGraph);
  const auto old = compact_plan(bench, bench.config);
  if (std::string_view(mode) == "sans reçu") {
    test::write_file(old.engine, "plan sans reçu");
  } else {
    publish_compact(old);
    if (std::string_view(mode) == "corrompu") test::write_file(old.engine, "plan différent");
  }
  raw_builder(bench);
  bench.config.cache_only = true;
  Steps steps;
  auto progress = steps.progress();
  int checks = 0;
  EngineCheck check;
  if (std::string_view(mode) != "sans garde")
    check = [&](const auto&) -> std::expected<void, kirari::Refusal> {
      ++checks;
      return {};
    };
  const auto result = build_preferred_classic(bench.config, bench.model, kCompactShape, progress, {}, check);
  CHECK(test::refusal(result) == RefusalCode::FieldMissing);
  CHECK(checks == 0);
  CHECK(bench.builder_calls() == 0);
  CHECK(test::fs::exists(old.engine));
}

TEST_CASE("Recette brute : le repli compact historique n'importe pas un plan portable d'une autre clé",
          "[prepare][builder][prewarm][drba4k-legacy]") {
  Bench bench("ok", kCompactGraph);
  raw_builder(bench);
  auto historical = bench.config;
  historical.raw_vendor = false;
  const auto old = compact_plan(bench, historical);
  REQUIRE_FALSE(old.prebuilt_file.empty());
  constexpr std::string_view kBytes = "plan signé de la voie historique";
  const auto package = bench.dir_ / "paquet/prebuilt" / old.prebuilt_file;
  test::write_file(package, kBytes);
  bench.config.prebuilt_plans =
      std::make_shared<const std::vector<kirari::gpu::PrebuiltPlan>>(std::vector<kirari::gpu::PrebuiltPlan>{
          {.name = old.prebuilt_file, .path = package, .size = kBytes.size(), .sha256 = sha256_hex(kBytes)}});
  bench.config.cache_only = true;
  Steps steps;
  auto progress = steps.progress();
  int checks = 0;
  const auto result = build_preferred_classic(bench.config, bench.model, kCompactShape, progress, {},
                                              [&](const auto&) -> std::expected<void, kirari::Refusal> {
                                                ++checks;
                                                return {};
                                              });
  CHECK(test::refusal(result) == RefusalCode::FieldMissing);
  CHECK(checks == 0);
  CHECK_FALSE(test::fs::exists(old.engine));
  CHECK(bench.builder_calls() == 0);
}
#endif
