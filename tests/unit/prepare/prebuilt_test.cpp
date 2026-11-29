#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "bench.h"
#include "gpu/prebuilt_plan.h"
#include "prepare/builder.h"
#include "prepare/drba4k_prewarm.h"
#include "prepare/prebuilt_plan.h"
#include "prepare/sha256.h"
#include "support.h"

using namespace kirari;
using namespace kirari::prepare;
using namespace kirari::prepare::test_bench;

namespace {

constexpr std::string_view kBytes = "plan preconstruit";

void eligible(TrtexecConfig& config) {
  config.prebuilt_builder_sha256 = std::string(64, 'a');
  config.prebuilt_runtime_build = 99;
}

gpu::PrebuiltPlan plan_in_package(Bench& bench, const BuildPlan& plan) {
  REQUIRE_FALSE(plan.prebuilt_file.empty());
  const auto path = bench.dir_ / "paquet/prebuilt" / plan.prebuilt_file;
  test::write_file(path, kBytes);
  return {.name = plan.prebuilt_file, .path = path, .size = kBytes.size(), .sha256 = sha256_hex(kBytes)};
}

void allow(TrtexecConfig& config, gpu::PrebuiltPlan entry) {
  config.prebuilt_plans = std::make_shared<const std::vector<gpu::PrebuiltPlan>>(
      std::vector<gpu::PrebuiltPlan>{std::move(entry)});
}

}  // namespace

#if defined(__linux__)
TEST_CASE("Recette classique : le plan historique signé reste admissible, sauf refus fatal",
          "[prepare][prebuilt][prewarm]") {
  Bench bench("ok", {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  eligible(bench.config);
  const auto shape = fixed(7, 2176, 3840);
  const auto legacy = bench.plan(shape);
  allow(bench.config, plan_in_package(bench, legacy));
  bench.config.cache_only = true;
  bool fatal = false;
  SECTION("plan signé valide") {}
  SECTION("appareil perdu") {
    fatal = true;
  }
  int checked = 0;
  gpu::Progress progress;
  const auto result = build_preferred_classic(
      bench.config, bench.model, shape, progress,
      [&](const auto&) -> std::expected<void, Refusal> {
        ++checked;
        if (fatal) return refuse(RefusalCode::DeviceLost, "appareil perdu");
        return {};
      },
      [](const auto&) -> std::expected<void, Refusal> {
        return refuse(RefusalCode::ModelMismatch, "contrôle compact interdit");
      });
  CHECK(checked == 1);
  CHECK(bench.builder_calls() == 0);
  if (fatal) {
    CHECK(test::refusal(result) == RefusalCode::DeviceLost);
    CHECK_FALSE(test::fs::exists(legacy.engine));
  } else {
    REQUIRE(result);
    CHECK(result->path == legacy.engine);
    CHECK(test::fs::exists(legacy.engine));
  }
}

TEST_CASE("Recette classique : un plan compact signé doit réussir sa garde spécifique",
          "[prepare][prebuilt][prewarm][drba4k-guard]") {
  Bench bench("ok", {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  eligible(bench.config);
  const auto shape = fixed(7, 2176, 3840);
  auto classic = bench.config;
  classic.classic_prewarm = classic.prewarm_cache = true;
  const auto plan = plan_build(classic, bench.model, read_model(bench.model, "input").value(), shape).value();
  allow(bench.config, plan_in_package(bench, plan));
  bench.config.cache_only = true;
  bool qualified = true;
  SECTION("tactiques qualifiées") {}
  SECTION("tactiques refusées") {
    qualified = false;
  }
  int checked = 0;
  gpu::Progress progress;
  const auto result = build_preferred_classic(
      bench.config, bench.model, shape, progress,
      [](const auto&) -> std::expected<void, Refusal> {
        return refuse(RefusalCode::DeviceLost, "garde historique interdite");
      },
      [&](const auto&) -> std::expected<void, Refusal> {
        ++checked;
        if (!qualified) return refuse(RefusalCode::ModelMismatch, "tactiques différentes");
        return {};
      });
  CHECK(checked == 1);
  CHECK(bench.builder_calls() == 0);
  if (qualified) {
    REQUIRE(result);
    CHECK(result->path == plan.engine);
  } else {
    CHECK(test::refusal(result) == RefusalCode::ModelMismatch);
    CHECK_FALSE(test::fs::exists(plan.engine));
  }
}

TEST_CASE("Recette classique : le plan historique signé reste disponible si le compact est refusé",
          "[prepare][prebuilt][prewarm][certified-cache]") {
  Bench bench("ok", {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  eligible(bench.config);
  const auto shape = fixed(7, 2176, 3840);
  const auto legacy = bench.plan(shape);
  auto classic = bench.config;
  classic.classic_prewarm = classic.prewarm_cache = true;
  const auto compact =
      plan_build(classic, bench.model, read_model(bench.model, "input").value(), shape).value();
  bench.config.prebuilt_plans = std::make_shared<const std::vector<gpu::PrebuiltPlan>>(
      std::vector<gpu::PrebuiltPlan>{plan_in_package(bench, compact), plan_in_package(bench, legacy)});
  bench.config.cache_only = true;
  gpu::Progress progress;
  const auto result = build_preferred_classic(
      bench.config, bench.model, shape, progress,
      [](const auto&) -> std::expected<void, Refusal> { return {}; },
      [](const auto&) -> std::expected<void, Refusal> {
        return refuse(RefusalCode::ModelMismatch, "tactiques différentes");
      });
  REQUIRE(result);
  CHECK(result->path == legacy.engine);
  CHECK_FALSE(test::fs::exists(compact.engine));
  CHECK(bench.builder_calls() == 0);
}

TEST_CASE("Recette classique : une annulation pendant la garde interdit le repli historique",
          "[prepare][prebuilt][prewarm][certified-cancel]") {
  Bench bench("ok", {.inputs = {{.dims = {1, 7, 2176, 3840}}}, .ops = {"Conv", "GridSample"}});
  eligible(bench.config);
  const auto shape = fixed(7, 2176, 3840);
  const auto legacy = bench.plan(shape);
  gpu::Progress first;
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, shape, first));
  auto classic = bench.config;
  classic.classic_prewarm = classic.prewarm_cache = true;
  const auto compact =
      plan_build(classic, bench.model, read_model(bench.model, "input").value(), shape).value();
  allow(bench.config, plan_in_package(bench, compact));
  bench.config.cache_only = true;
  std::stop_source stop;
  gpu::Progress progress{.stop = stop.get_token()};
  const auto result = build_preferred_classic(
      bench.config, bench.model, shape, progress,
      [](const auto&) -> std::expected<void, Refusal> { return {}; },
      [&](const auto&) -> std::expected<void, Refusal> {
        stop.request_stop();
        return refuse(RefusalCode::ModelMismatch, "tactiques différentes");
      });
  CHECK(test::refusal(result) == RefusalCode::Cancelled);
  CHECK(test::fs::exists(legacy.engine));
  CHECK(bench.builder_calls() == 1);
}
#endif

TEST_CASE("Plan préconstruit : la classe remplace l'UUID, sans modifier la clé locale",
          "[prepare][prebuilt]") {
  Bench bench("ok");
  const BuildPlan local = bench.plan(kHd);
  eligible(bench.config);
  const BuildPlan producer = bench.plan(kHd);
  CHECK(producer.engine_file == local.engine_file);
  REQUIRE_FALSE(producer.prebuilt_file.empty());
  CHECK(producer.prebuilt_file.starts_with("kirari-prebuilt-v1-"));
  bench.config.device.uuid[0] = 88;
  const BuildPlan same_class = bench.plan(kHd);
  CHECK(same_class.engine_file != producer.engine_file);
  CHECK(same_class.prebuilt_file == producer.prebuilt_file);
  SECTION("nom de GPU") {
    bench.config.device.name = "RTX autre";
  }
  SECTION("SM") {
    bench.config.device.sm_minor = 6;
  }
  SECTION("runtime") {
    bench.config.runtime.patch += 1;
  }
  SECTION("build exact de la bibliothèque TensorRT") {
    bench.config.prebuilt_runtime_build += 1;
  }
  SECTION("constructeur") {
    bench.config.prebuilt_builder_sha256 = std::string(64, 'b');
  }
  SECTION("format d'IO") {
    bench.config.hwc8_io = true;
  }
  SECTION("réglages") {
    bench.model.tuned = false;
  }
  CHECK(bench.plan(kHd).prebuilt_file != producer.prebuilt_file);
  CHECK(bench.plan(fixed(3, 720, 1280)).prebuilt_file != producer.prebuilt_file);
}

TEST_CASE("Plan préconstruit : l'OS hôte fait partie de la classe", "[prepare][prebuilt]") {
  const EngineIdentity identity{.content = std::string(64, 'a'),
                                .settings = "profil statique",
                                .runtime = "11.3.0",
                                .build_environment = "trtexec-command-v2"};
  const CudaDevice device{.name = "RTX de test", .sm_major = 8, .sm_minor = 9};
  const std::string builder(64, 'b');
  const auto linux_x64 = prebuilt_engine_name(identity, device, "linux-x64", builder, 99);
  const auto windows = prebuilt_engine_name(identity, device, "windows-x64", builder, 99);
  const auto arm = prebuilt_engine_name(identity, device, "linux-arm64", builder, 99);
  REQUIRE(linux_x64);
  REQUIRE(windows);
  REQUIRE(arm);
  CHECK(*linux_x64 != *windows);
  CHECK(*linux_x64 != *arm);
  CHECK_FALSE(prebuilt_engine_name(identity, device, "", builder, 99));
  CHECK_FALSE(prebuilt_engine_name(identity, device, "linux-x64", builder, 0));
}

TEST_CASE("Plan préconstruit : un appareil perdu interdit aussi la construction locale",
          "[prepare][prebuilt]") {
  Bench bench("ok");
  eligible(bench.config);
  const auto plan = bench.plan(kHd);
  allow(bench.config, plan_in_package(bench, plan));
  gpu::Progress progress;
  const auto result = TrtexecBuilder(bench.config, {}, [](const auto&) -> std::expected<void, Refusal> {
                        return refuse(RefusalCode::DeviceLost, "appareil perdu");
                      }).build(bench.model, kHd, progress);
  REQUIRE_FALSE(result);
  CHECK(result.error().code == RefusalCode::DeviceLost);
  CHECK(bench.builder_calls() == 0);
  CHECK_FALSE(std::filesystem::exists(plan.engine));
}

TEST_CASE("Plan préconstruit : la vérification de construction locale n'autorise pas son import",
          "[prepare][prebuilt]") {
  Bench bench("ok");
  eligible(bench.config);
  const auto plan = bench.plan(kHd);
  allow(bench.config, plan_in_package(bench, plan));
  SECTION("cache seul") {
    bench.config.cache_only = true;
  }
  SECTION("construction locale permise") {}
  int checked = 0;
  gpu::Progress progress;
  // Le callback historique des réseaux fractionnés vérifie la désérialisation, pas le contrat
  // de ce sous-plan. Il ne doit jamais voir les octets importés, même s'ils sont signés.
  const TrtexecBuilder builder(bench.config, [&](const auto& path) -> std::expected<void, Refusal> {
    ++checked;
    CHECK(test::read_file(path) != kBytes);
    return {};
  });
  const auto result = builder.build(bench.model, kHd, progress);
  if (bench.config.cache_only) {
    CHECK_FALSE(result);
    CHECK(checked == 0);
    CHECK(bench.builder_calls() == 0);
    CHECK_FALSE(test::fs::exists(plan.engine));
  } else {
    REQUIRE(result);
    CHECK(checked == 1);
    CHECK(bench.builder_calls() == 1);
    CHECK(test::read_file(result->path) != kBytes);
  }
}

TEST_CASE("Plan préconstruit : une version de runtime inconnue laisse seulement la clé locale",
          "[prepare][prebuilt]") {
  Bench bench("ok");
  eligible(bench.config);
  REQUIRE_FALSE(bench.plan(kHd).prebuilt_file.empty());
  bench.config.runtime.cuda_runtime = 0;
  const auto plan = bench.plan(kHd);
  CHECK(plan.prebuilt_file.empty());
  CHECK_FALSE(plan.engine_file.empty());
}

TEST_CASE("Plan préconstruit : cache seul, désérialisation avant publication locale", "[prepare][prebuilt]") {
  Bench bench("ok");
  eligible(bench.config);
  const BuildPlan producer = bench.plan(kHd);
  const auto prebuilt = plan_in_package(bench, producer);
  allow(bench.config, prebuilt);
  bench.config.device.uuid[0] = 88;
  bench.config.trtexec.clear();
  bench.config.cache_only = true;
  const BuildPlan consumer = bench.plan(kHd);
  REQUIRE(consumer.engine != producer.engine);
  int checked = 0;
  const TrtexecBuilder builder(bench.config, {}, [&](const auto& staged) -> std::expected<void, Refusal> {
    ++checked;
    CHECK_FALSE(test::fs::exists(consumer.engine));
    CHECK(test::read_file(staged) == kBytes);
    CHECK(staged != prebuilt.path);
    return {};
  });
  Steps steps;
  auto progress = steps.progress();
  const auto imported = builder.build(bench.model, kHd, progress);
  REQUIRE(imported);
  CHECK(imported->path == consumer.engine);
  CHECK(test::read_file(consumer.engine) == kBytes);
  CHECK(test::read_file(prebuilt.path) == kBytes);
  CHECK(bench.builder_calls() == 0);
  CHECK(checked == 1);
  REQUIRE(builder.build(bench.model, kHd, progress));
  CHECK(checked == 1);
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("Plan préconstruit : une autorisation n'est pas une preuve d'intégrité", "[prepare][prebuilt]") {
  Bench bench("ok");
  eligible(bench.config);
  const BuildPlan plan = bench.plan(kHd);
  auto prebuilt = plan_in_package(bench, plan);
  bool check_available = true;
  bool check_rejects = false;
  bool expected_check = false;
  bool authorized = true;
  SECTION("taille fausse") {
    ++prebuilt.size;
  }
  SECTION("taille hors borne runtime") {
    prebuilt.size = gpu::kMaxPrebuiltPlanBytes + 1;
  }
  SECTION("hachage faux, taille correcte") {
    prebuilt.sha256 = std::string(64, 'b');
  }
  SECTION("fichier absent") {
    test::fs::remove(prebuilt.path);
  }
  SECTION("classe différente") {
    bench.config.device.name = "autre carte";
  }
  SECTION("aucune autorisation") {
    authorized = false;
  }
  SECTION("sans vérification moteur") {
    check_available = false;
  }
  SECTION("moteur incompatible") {
    check_rejects = true;
    expected_check = true;
  }
  SECTION("lien symbolique de fichier") {
    const auto original = bench.dir_ / "a-cote.engine";
    test::fs::rename(prebuilt.path, original);
    std::error_code ec;
    test::fs::create_symlink(original, prebuilt.path, ec);
    if (ec) SKIP("liens symboliques indisponibles");
  }
  SECTION("lien symbolique du dossier") {
    const auto original = bench.dir_ / "en-dehors";
    const auto parent = prebuilt.path.parent_path();
    test::fs::rename(parent, original);
    std::error_code ec;
    test::fs::create_directory_symlink(original, parent, ec);
    if (ec) SKIP("liens symboliques indisponibles");
  }
  if (authorized) allow(bench.config, std::move(prebuilt));
  bench.config.cache_only = true;  // même avec un trtexec disponible
  Steps steps;
  auto progress = steps.progress();
  int checked = 0;
  EngineCheck check;
  if (check_available)
    check = [&](const auto&) -> std::expected<void, Refusal> {
      ++checked;
      return check_rejects ? refuse(RefusalCode::BuilderFailed, "désérialisation refusée")
                           : std::expected<void, Refusal>{};
    };
  CHECK_FALSE(TrtexecBuilder(bench.config, {}, check).build(bench.model, kHd, progress));
  CHECK(checked == (expected_check ? 1 : 0));
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
  CHECK(bench.builder_calls() == 0);
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("Plan préconstruit : garder le plan local et autoriser le repli du constructeur",
          "[prepare][prebuilt]") {
  Bench bench("ok");
  eligible(bench.config);
  const BuildPlan plan = bench.plan(kHd);
  auto prebuilt = plan_in_package(bench, plan);
  Steps steps;
  auto progress = steps.progress();
  SECTION("cache existant prioritaire") {
    REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
    bench.config.cache_only = true;
  }
  SECTION("plan importé invalide, optimisation locale explicitement permise") {
    prebuilt.sha256 = std::string(64, 'b');
  }
  allow(bench.config, std::move(prebuilt));
  const auto built = TrtexecBuilder(bench.config, {}, [](const auto&) -> std::expected<void, Refusal> {
                       FAIL("aucun plan importé ne doit arriver à la désérialisation");
                       return {};
                     }).build(bench.model, kHd, progress);
  REQUIRE(built);
  CHECK(test::read_file(built->path) == "moteur factice pour " + bench.model.onnx_path.string());
  CHECK(bench.builder_calls() == 1);
}
