#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "bench.h"
#include "gpu/prebuilt_plan.h"
#include "prepare/builder.h"
#include "prepare/cache.h"
#include "prepare/inspector_report.h"
#include "prepare/key_lock.h"
#include "support.h"

using namespace kirari::prepare;
using kirari::RefusalCode;
using namespace kirari::prepare::test_bench;

TEST_CASE("Constructeur historique : les clés locales restent stables", "[prepare][builder][vendor]") {
  Bench bench("ok");
  bench.config.prebuilt_builder_sha256 = std::string(64, 'a');
  bench.config.prebuilt_runtime_build = 99;
  const auto first = bench.plan(kHd);
  REQUIRE_FALSE(first.prebuilt_file.empty());
  const auto timing = device_timing_cache(bench.config);
  bench.config.prebuilt_builder_sha256 = std::string(64, 'b');
  CHECK(bench.plan(kHd).engine == first.engine);
  CHECK(bench.plan(kHd).prebuilt_file != first.prebuilt_file);
  CHECK(device_timing_cache(bench.config) == timing);
}

#if defined(__linux__)
namespace {

void raw_config(Bench& bench) {
  bench.config.raw_vendor = true;
  bench.config.raw_runtime_dir = bench.config.trtexec.parent_path();
  bench.config.trtexec_sha256 = sha256_file(bench.config.trtexec).value();
  bench.config.prebuilt_builder_sha256 = bench.config.trtexec_sha256;
  bench.config.prebuilt_runtime_build = 99;
}

struct RestoreLibraryPath {
  std::optional<std::string> previous;
  RestoreLibraryPath() {
    if (const char* value = std::getenv("LD_LIBRARY_PATH")) previous = value;
  }
  ~RestoreLibraryPath() {
    if (previous)
      ::setenv("LD_LIBRARY_PATH", previous->c_str(), 1);
    else
      ::unsetenv("LD_LIBRARY_PATH");
  }
};

}  // namespace

TEST_CASE("Constructeur brut : clés distinctes, identité scellée même sans constructeur",
          "[prepare][builder][vendor]") {
  Bench bench("ok");
  const auto historical = bench.plan(kHd);
  const auto historical_timing = device_timing_cache(bench.config);
  auto classic = bench.config;
  classic.classic_prewarm = true;
  const auto historical_recipe = recipe_timing_cache(classic);
  raw_config(bench);
  const auto raw = bench.plan(kHd);
  const auto raw_timing = device_timing_cache(bench.config);
  CHECK(raw.engine != historical.engine);
  CHECK(raw_timing != historical_timing);
  classic = bench.config;
  classic.classic_prewarm = true;
  const auto raw_recipe = recipe_timing_cache(classic);
  CHECK(raw_recipe != historical_recipe);
  CHECK(raw_recipe != raw_timing);

  bench.config.cache_only = true;
  bench.config.trtexec.clear();
  bench.config.trtexec_sha256.clear();
  CHECK(bench.plan(kHd).engine == raw.engine);
  CHECK(device_timing_cache(bench.config) == raw_timing);
  CHECK(bench.plan(kHd).prebuilt_file == raw.prebuilt_file);
  bench.config.prebuilt_builder_sha256 = std::string(64, 'b');
  CHECK(bench.plan(kHd).engine != raw.engine);
  CHECK(bench.plan(kHd).prebuilt_file != raw.prebuilt_file);
  CHECK(device_timing_cache(bench.config) != raw_timing);
  classic = bench.config;
  classic.classic_prewarm = true;
  CHECK(recipe_timing_cache(classic) != raw_recipe);
}

TEST_CASE("Constructeur brut : cache seul ne réutilise pas un plan historique",
          "[prepare][builder][vendor]") {
  Bench bench("ok");
  Steps steps;
  auto progress = steps.progress();
  auto historical = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  REQUIRE(historical);
  raw_config(bench);
  bench.config.cache_only = true;
  auto raw = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK(test::refusal(raw) == RefusalCode::FieldMissing);
  CHECK(bench.builder_calls() == 1);
  CHECK(test::fs::exists(historical->path));
  bench.config.cache_only = false;
  raw = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  REQUIRE(raw);
  CHECK(raw->path != historical->path);
  bench.config.cache_only = true;
  bench.config.trtexec.clear();
  bench.config.trtexec_sha256.clear();
  auto cached = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  REQUIRE(cached);
  CHECK(cached->reused);
  CHECK(cached->path == raw->path);
  CHECK(bench.builder_calls() == 2);
}

TEST_CASE("Constructeur brut : le verrou du GPU historique reste commun", "[prepare][builder][vendor]") {
  Bench bench("ok");
  test::fs::create_directories(bench.cache());
  auto lock_file = device_timing_cache(bench.config);
  lock_file += ".build-lock";
  raw_config(bench);
  std::stop_source stop;
  kirari::gpu::Progress progress{.report =
                                     [&](float, const auto& stage) {
                                       if (stage == "Waiting for another build on this GPU")
                                         stop.request_stop();
                                     },
                                 .stop = stop.get_token()};
  auto lock = KeyLock::acquire(lock_file);
  REQUIRE(lock);
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::Cancelled);
  CHECK(bench.builder_calls() == 0);
}

TEST_CASE("Constructeur brut : les deux enfants ont le seul dossier runtime authentifié",
          "[prepare][builder][vendor]") {
  RestoreLibraryPath restore;
  REQUIRE(::setenv("LD_LIBRARY_PATH", "/ambient/other/runtime", 1) == 0);
  Bench bench("vendor-env");
  raw_config(bench);
  bench.config.prewarm_cache = true;
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  const auto path = bench.config.raw_runtime_dir.string();
  CHECK(test::read_lines(bench.model.onnx_path.string() + ".ld-path") ==
        std::vector<std::string>{path, path});
  REQUIRE(std::getenv("LD_LIBRARY_PATH"));
  CHECK(std::string(std::getenv("LD_LIBRARY_PATH")) == "/ambient/other/runtime");

  Bench historical("vendor-env");
  REQUIRE(TrtexecBuilder(historical.config).build(historical.model, kHd, progress));
  CHECK(test::read_lines(historical.model.onnx_path.string() + ".ld-path") ==
        std::vector<std::string>{"/ambient/other/runtime"});
}

TEST_CASE("Constructeur brut : l'empreinte scellée interdit le remplacement ou le mauvais fichier",
          "[prepare][builder][vendor]") {
  Bench bench("ok");
  raw_config(bench);
  bench.config.prebuilt_builder_sha256 = std::string(64, 'b');
  Steps steps;
  auto progress = steps.progress();
  auto wrong = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK_FALSE(wrong);
  CHECK(bench.builder_calls() == 0);

  raw_config(bench);
  std::ofstream(bench.config.trtexec, std::ios::app | std::ios::binary) << "remplacement";
  auto changed = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK_FALSE(changed);
  CHECK(bench.builder_calls() == 0);
}

TEST_CASE("Constructeur brut : le remplacement entre deux tentatives interdit le second lancement",
          "[prepare][builder][vendor]") {
  const bool prewarm = GENERATE(true, false);
  Bench bench(prewarm ? "prewarm-needed" : "bad-cache");
  raw_config(bench);
  bench.config.prewarm_cache = prewarm;
  if (!prewarm) test::write_file(device_timing_cache(bench.config), "ancien\n");
  bool replaced = false;
  kirari::gpu::Progress progress{.report =
                                     [&](float, const auto& stage) {
                                       // Cette étape est aussi émise avant le premier lancement, encore sans
                                       // appel.
                                       if (!replaced && stage == "Preparing" && bench.builder_calls() == 1) {
                                         std::ofstream out(bench.config.trtexec,
                                                           std::ios::app | std::ios::binary);
                                         out << "remplacement";
                                         out.close();
                                         replaced = out.good();
                                       }
                                     },
                                 .stop = {}};
  const auto result = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK(replaced);
  CHECK(test::refusal(result) == RefusalCode::FieldMissing);
  CHECK(bench.builder_calls() == 1);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
  if (!prewarm) CHECK(bench.timing_cache() == std::vector<std::string>{"ancien"});
}

TEST_CASE("Constructeur brut : un dossier runtime invalide ne lance aucun constructeur",
          "[prepare][builder][vendor]") {
  Bench bench("ok");
  raw_config(bench);
  const std::vector<test::fs::path> unsafe_dirs{bench.dir_ / "runtime:autre", bench.dir_ / "runtime;autre",
                                                bench.dir_ / "$ORIGIN"};
  for (const auto& path : unsafe_dirs) test::fs::create_directory(path);
  auto paths = unsafe_dirs;
  paths.emplace_back("runtime-relatif");
  paths.push_back(bench.dir_ / "runtime-absent");
  Steps steps;
  auto progress = steps.progress();
  for (const auto& path : paths) {
    CAPTURE(path);
    bench.config.raw_runtime_dir = path;
    CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
          RefusalCode::FieldOutOfRange);
    CHECK(bench.builder_calls() == 0);
  }
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
}

TEST_CASE("Constructeur brut : erreur de journal, construction refusée sans nouvel essai",
          "[prepare][builder][receipts]") {
  Bench bench("bad-cache");
  raw_config(bench);
  const auto plan = bench.plan(kHd);
  test::write_file(device_timing_cache(bench.config), "ancien\n");
  const bool during = GENERATE(true, false);
  if (during)
    test::fs::create_symlink("/dev/full", plan.log_file);
  else
    test::fs::create_directory(plan.log_file);
  Steps steps;
  auto progress = steps.progress();
  const auto result = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK(test::refusal(result) == RefusalCode::FileUnwritable);
  CHECK(bench.builder_calls() == (during ? 1 : 0));
  CHECK_FALSE(test::fs::exists(plan.engine));
  CHECK(bench.timing_cache() == std::vector<std::string>{"ancien"});
}

TEST_CASE("Constructeur brut : nouveau plan sans Inspector complet refusé", "[prepare][builder][receipts]") {
  const auto mode =
      GENERATE("no-layers", "empty-layers", "malformed-layers", "empty-layers-array", "empty-io-array", "ok");
  Bench bench(mode);
  raw_config(bench);
  const auto plan = bench.plan(kHd);
  if (std::string_view(mode) == "ok") test::fs::create_directories(plan.layer_info);
  Steps steps;
  auto progress = steps.progress();
  const auto result = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CAPTURE(mode);
  CHECK_FALSE(result);
  CHECK(bench.builder_calls() == 1);
  CHECK_FALSE(test::fs::exists(plan.engine));
  CHECK_FALSE(test::fs::exists(CacheEntry{.destination = plan.engine}.digest_file()));
}

TEST_CASE("Constructeur brut : annulation prioritaire malgré un journal illisible",
          "[prepare][builder][receipts]") {
  Bench bench("hang");
  raw_config(bench);
  const auto plan = bench.plan(kHd);
  test::fs::create_directories(plan.log_file.parent_path());
  test::fs::create_symlink("/dev/full", plan.log_file);
  std::stop_source stop;
  kirari::gpu::Progress progress{.report =
                                     [&](float, const std::string& stage) {
                                       if (stage == "Choosing tactics") stop.request_stop();
                                     },
                                 .stop = stop.get_token()};
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::Cancelled);
  CHECK(bench.builder_calls() == 1);
  CHECK_FALSE(test::fs::exists(plan.engine));
}

TEST_CASE("Constructeur brut : réussite sans preuve de version ou de fin refusée",
          "[prepare][builder][receipts]") {
  const auto mode = GENERATE("no-running", "no-passed");
  Bench bench(mode);
  raw_config(bench);
  test::write_file(device_timing_cache(bench.config), "ancien\n");
  Steps steps;
  auto progress = steps.progress();
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::FileUnwritable);
  CHECK(bench.builder_calls() == 1);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
  CHECK(bench.timing_cache() == std::vector<std::string>{"ancien"});
}

TEST_CASE("Constructeur brut : nouvel essai ne reprend pas les restes du précédent",
          "[prepare][builder][receipts]") {
  const auto mode = GENERATE("stale-engine", "stale-inspector");
  Bench bench(mode);
  raw_config(bench);
  test::write_file(device_timing_cache(bench.config), "ancien\n");
  Steps steps;
  auto progress = steps.progress();
  const auto result = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CAPTURE(mode);
  CHECK_FALSE(result);
  CHECK(bench.builder_calls() == 2);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
}

TEST_CASE("Constructeur brut : aucune réattestation d'un plan sans empreinte",
          "[prepare][builder][receipts]") {
  Bench bench("ok");
  raw_config(bench);
  const auto plan = bench.plan(kHd);
  const auto digest = CacheEntry{.destination = plan.engine}.digest_file();
  Steps steps;
  auto progress = steps.progress();
  const bool failed_publish = GENERATE(true, false);
  if (failed_publish) {
    test::fs::create_directories(digest);
    CHECK_FALSE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
    REQUIRE(test::fs::is_directory(digest));
    test::fs::remove(digest);
  } else {
    REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
    REQUIRE(test::fs::remove(digest));
  }
  bench.config.cache_only = true;
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::FieldMissing);
  CHECK_FALSE(test::fs::exists(digest));
  CHECK(bench.builder_calls() == 1);
  bench.config.cache_only = false;
  const auto rebuilt = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  REQUIRE(rebuilt);
  CHECK_FALSE(rebuilt->reused);
  CHECK(bench.builder_calls() == 2);
  CHECK(test::fs::is_regular_file(digest));
  bench.config.cache_only = true;
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  CHECK(bench.builder_calls() == 2);
}

TEST_CASE("Constructeur brut : import autorisé demeure exploitable sans Inspector local",
          "[prepare][builder][receipts]") {
  Bench bench("ok");
  raw_config(bench);
  const auto plan = bench.plan(kHd);
  REQUIRE_FALSE(plan.prebuilt_file.empty());
  const std::string bytes = "plan autorisé";
  const auto supplied = bench.dir_ / "paquet" / plan.prebuilt_file;
  test::write_file(supplied, bytes);
  bench.config.prebuilt_plans =
      std::make_shared<const std::vector<kirari::gpu::PrebuiltPlan>>(std::vector<kirari::gpu::PrebuiltPlan>{
          {.name = plan.prebuilt_file, .path = supplied, .size = bytes.size(), .sha256 = sha256_hex(bytes)}});
  bench.config.cache_only = true;
  const EngineCheck guard = [&](const auto& file) -> std::expected<void, kirari::Refusal> {
    CHECK(test::read_file(file) == bytes);
    return {};
  };
  Steps steps;
  auto progress = steps.progress();
  const TrtexecBuilder builder(bench.config, {}, guard);
  REQUIRE(builder.build(bench.model, kHd, progress));
  CHECK_FALSE(test::fs::exists(plan.layer_info));
  CHECK(test::fs::exists(CacheEntry{.destination = plan.engine}.digest_file()));
  const auto hit = builder.build(bench.model, kHd, progress);
  REQUIRE(hit);
  CHECK(hit->reused);
  CHECK(bench.builder_calls() == 0);
}

TEST_CASE("Inspector : document entier, échappements, imbrication et deux listes",
          "[prepare][builder][receipts]") {
  CHECK(complete_inspector_report(
      R"j({"Layers":[{"LayerType":"Conv\"\\","nested":[[true,null,-1.5e+2],{"x":"\u00e9"}]}],"I/O Tensors":[{"Name":"input"}]})j"));
  CHECK_FALSE(complete_inspector_report(
      R"j({"Layers":[{"LayerType":"Conv"}],"I/O Tensors":[{"Name":"input"}]} trailing)j"));
  CHECK_FALSE(complete_inspector_report(R"j({"Layers":[{"nested":{"I/O Tensors":[{"Name":"input"}]}}]})j"));
  CHECK_FALSE(
      complete_inspector_report(R"j({"Layers":[{"LayerType":"Conv\q"}],"I/O Tensors":[{"Name":"input"}]})j"));
  CHECK_FALSE(complete_inspector_report(R"j({"Layers":[{"x":01}],"I/O Tensors":[{"Name":"input"}]})j"));
  CHECK_FALSE(complete_inspector_report(R"j({"Layers":[1],"I/O Tensors":[{"Name":"input"}]})j"));
  CHECK_FALSE(complete_inspector_report(R"j({"Layers":[{}],"Layers":[{}],"I/O Tensors":[{}]})j"));
  CHECK_FALSE(complete_inspector_report(R"j({"Layers":[{}],"I/O Tensors":[{}]})j"));
  CHECK_FALSE(complete_inspector_report(R"j({"Layers":[{"LayerType":"Conv"}],"I/O Tensors":[{}]})j"));
  CHECK_FALSE(complete_inspector_report(
      R"j({"Layers":[{"nested":{"LayerType":"Conv"}}],"I/O Tensors":[{"Name":"input"}]})j"));
  CHECK_FALSE(
      complete_inspector_report(R"j({"Layers":[{"LayerType":""}],"I/O Tensors":[{"Name":"input"}]})j"));
  CHECK_FALSE(
      complete_inspector_report(R"j({"Layers":[{"LayerType":"Conv"}],"I/O Tensors":[{"Name":""}]})j"));
  CHECK_FALSE(complete_inspector_report("{\"Layers\":[{\"x\":" + std::string(100, '[') + "null" +
                                        std::string(100, ']') + "}],\"I/O Tensors\":[{}]}"));
}
#endif
