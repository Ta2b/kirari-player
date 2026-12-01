// Construction par un faux trtexec (helper.cpp copié en « trtexec-<mode> ») :
// ligne de commande réelle, progression, cache, et chaque façon d'échouer.
#include "prepare/builder.h"

#include <algorithm>
#include <array>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "bench.h"
#include "prepare/gmfss_fused.h"
#include "prepare/key_lock.h"
#include "prepare/rife_prewarm.h"
#include "prepare/sha256.h"
#include "support.h"

using namespace kirari::prepare;
using kirari::RefusalCode;
using kirari::gpu::ShapeSet;
using kirari::gpu::TensorType;
using namespace std::chrono_literals;

using namespace kirari::prepare::test_bench;

TEST_CASE("TrtexecBuilder : préchauffage réservé à la fusion GMFSS qualifiée",
          "[prepare][builder][prewarm]") {
  const TrtRuntime runtime{.major = 11, .minor = 3, .patch = 0, .headers_build = 99};
  const CudaDevice device{.name = "NVIDIA GeForce RTX 4070 Ti", .sm_major = 8, .sm_minor = 9};
#if defined(__linux__)
  CHECK(gmfss_fusion_needs_prewarm(kGmfssFusion1080T2Sha, runtime, device, 99));
#else
  CHECK_FALSE(gmfss_fusion_needs_prewarm(kGmfssFusion1080T2Sha, runtime, device, 99));
#endif
  CHECK_FALSE(gmfss_fusion_needs_prewarm("76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9d",
                                         runtime, device, 99));
  CHECK_FALSE(gmfss_fusion_needs_prewarm("", runtime, device, 99));
  CHECK_FALSE(gmfss_fusion_needs_prewarm("rife_v4.25", runtime, device, 99));
  CHECK_FALSE(gmfss_fusion_needs_prewarm(kGmfssFusion1080T2Sha, runtime, device, 63));
  auto other_runtime = runtime;
  other_runtime.minor = 5;
  CHECK_FALSE(gmfss_fusion_needs_prewarm(kGmfssFusion1080T2Sha, other_runtime, device, 99));
  auto other_device = device;
  other_device.name = "NVIDIA GeForce RTX 4090";
  CHECK_FALSE(gmfss_fusion_needs_prewarm(kGmfssFusion1080T2Sha, runtime, other_device, 99));
  other_device = device;
  other_device.sm_minor = 6;
  CHECK_FALSE(gmfss_fusion_needs_prewarm(kGmfssFusion1080T2Sha, runtime, other_device, 99));
}

TEST_CASE("TrtexecBuilder : deux encodeurs RIFE préchauffés seulement dans leur recette qualifiée",
          "[prepare][builder][prewarm]") {
  TrtexecConfig base;
  base.runtime = {.major = 11, .minor = 3, .patch = 0, .headers_build = 99};
  base.device = {.name = "NVIDIA GeForce RTX 4070 Ti", .sm_major = 8, .sm_minor = 9};
  base.prebuilt_runtime_build = 99;
  const kirari::gpu::ModelSpec encoder{
      .sha256 = "259e83faeffe18555ddbb522e3efe68a4d95410bce5da3e699332a5b421ac774"};
  const kirari::gpu::ModelSpec body{
      .sha256 = "bf6af8a55c7d53b70c9ef9eeea2c088bd1218516afdaf2965bde257f491c4f09", .tuned = false};
  auto body_config = base;
  body_config.hwc8_output = true;
#if defined(__linux__)
  CHECK(rife_encoder_needs_prewarm(encoder, base));
  CHECK(rife_encoder_needs_prewarm(body, body_config));
#else
  CHECK_FALSE(rife_encoder_needs_prewarm(encoder, base));
  CHECK_FALSE(rife_encoder_needs_prewarm(body, body_config));
#endif
  CHECK_FALSE(rife_encoder_needs_prewarm(encoder, body_config));
  CHECK_FALSE(rife_encoder_needs_prewarm(body, base));
  auto bad_config = body_config;
  bad_config.hwc8_io = true;
  CHECK_FALSE(rife_encoder_needs_prewarm(body, bad_config));
  bad_config = base;
  bad_config.hwc8_io = true;
  CHECK_FALSE(rife_encoder_needs_prewarm(encoder, bad_config));
  auto other = encoder;
  other.sha256[0] = '0';
  CHECK_FALSE(rife_encoder_needs_prewarm(other, base));
  other = encoder;
  other.tuned = false;
  CHECK_FALSE(rife_encoder_needs_prewarm(other, base));
  other = body;
  other.tuned = true;
  CHECK_FALSE(rife_encoder_needs_prewarm(other, body_config));
  other = encoder;
  other.precision = TensorType::F32;
  CHECK_FALSE(rife_encoder_needs_prewarm(other, base));
  bad_config = base;
  bad_config.runtime.minor = 5;
  CHECK_FALSE(rife_encoder_needs_prewarm(encoder, bad_config));
  bad_config = base;
  bad_config.runtime.headers_build = 63;
  CHECK_FALSE(rife_encoder_needs_prewarm(encoder, bad_config));
  bad_config = body_config;
  bad_config.prebuilt_runtime_build = 63;
  CHECK_FALSE(rife_encoder_needs_prewarm(body, bad_config));
  bad_config = base;
  bad_config.device.name = "NVIDIA GeForce RTX 4090";
  CHECK_FALSE(rife_encoder_needs_prewarm(encoder, bad_config));
  bad_config = base;
  bad_config.device.sm_minor = 6;
  CHECK_FALSE(rife_encoder_needs_prewarm(encoder, bad_config));
}

TEST_CASE("TrtexecBuilder : candidat 11.5.0.63 CUDA 13.5, préchauffage strictement borné",
          "[prepare][builder][prewarm]") {
  TrtexecConfig config;
  config.runtime = {.major = 11, .minor = 5, .patch = 0, .headers_build = 63, .cuda_runtime = 13050};
  config.device = {.name = "NVIDIA GeForce RTX 4070 Ti", .sm_major = 8, .sm_minor = 9};
  config.prebuilt_runtime_build = 63;
  const kirari::gpu::ModelSpec encoder{
      .sha256 = "259e83faeffe18555ddbb522e3efe68a4d95410bce5da3e699332a5b421ac774"};
  const kirari::gpu::ModelSpec body{
      .sha256 = "bf6af8a55c7d53b70c9ef9eeea2c088bd1218516afdaf2965bde257f491c4f09", .tuned = false};
  const auto check = [&](TrtexecConfig candidate, bool expected) {
    CHECK(gmfss_fusion_needs_prewarm(kGmfssFusion1080T2Sha, candidate.runtime, candidate.device,
                                     candidate.prebuilt_runtime_build) == expected);
    CHECK(rife_encoder_needs_prewarm(encoder, candidate) == expected);
    candidate.hwc8_output = true;
    CHECK(rife_encoder_needs_prewarm(body, candidate) == expected);
  };
#if defined(__linux__)
  check(config, true);
#else
  check(config, false);
#endif
  auto other = config;
  other.runtime.patch = 1;
  check(other, false);
  other = config;
  other.runtime.headers_build = 99;
  check(other, false);
  other = config;
  other.prebuilt_runtime_build = 99;
  check(other, false);
  other = config;
  other.runtime.cuda_runtime = 13040;
  check(other, false);
  other = config;
  other.device.name = "NVIDIA GeForce RTX 4090";
  check(other, false);
}

TEST_CASE("TrtexecBuilder : préchauffe sans écrire le plan froid", "[prepare][builder][prewarm]") {
  Bench bench("prewarm-needed");
  bench.config.prewarm_cache = true;
  Steps steps;
  auto progress = steps.progress();
  auto artifact = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  REQUIRE(artifact);
  CHECK(bench.builder_calls() == 2);
  CHECK(test::fs::exists(artifact->path));
  CHECK(bench.timing_cache() == std::vector<std::string>{"passe", "passe"});
  const auto args = bench.logged_args(kHd);
  CHECK(std::ranges::count_if(args, [](const auto& a) { return a.starts_with("--saveEngine="); }) == 1);
  CHECK(test::stage_count(bench.cache()) == 0);
  CHECK(std::ranges::is_sorted(steps.seen, {}, &std::pair<float, std::string>::first));
  Steps again;
  auto second = again.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, second));
  CHECK(bench.builder_calls() == 2);  // un plan publié n'est jamais préchauffé de nouveau
}

TEST_CASE("TrtexecBuilder : préchauffage puis échec, aucun plan ni cache incomplet publié",
          "[prepare][builder][prewarm]") {
  const auto mode = GENERATE("prewarm-final-fail", "prewarm-changed-inspector", "prewarm-bloated");
  Bench bench(mode);
  bench.config.prewarm_cache = true;
  test::write_file(device_timing_cache(bench.config), "ancien\n");
  Steps steps;
  auto progress = steps.progress();
  const auto result = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK_FALSE(result);
  CHECK(bench.builder_calls() == 2);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).layer_info));
  CHECK(bench.timing_cache() == std::vector<std::string>{"ancien"});
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : préchauffage sans timing cache, pas de sérialisation froide",
          "[prepare][builder][prewarm]") {
  Bench bench("prewarm-missing-cache");
  bench.config.prewarm_cache = true;
  Steps steps;
  auto progress = steps.progress();
  const auto result = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK(test::refusal(result) == RefusalCode::BuilderFailed);
  CHECK(bench.builder_calls() == 1);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
  CHECK_FALSE(test::fs::exists(device_timing_cache(bench.config)));
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : modèle ou runtime modifié pendant le préchauffage, pas de plan",
          "[prepare][builder][prewarm]") {
  const auto mode = GENERATE("mutate", "old-tensorrt");
  Bench bench(mode);
  bench.config.prewarm_cache = true;
  const auto destination = bench.plan(kHd).engine;
  Steps steps;
  auto progress = steps.progress();
  CHECK_FALSE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  CHECK(bench.builder_calls() == 1);
  CHECK_FALSE(test::fs::exists(destination));
  CHECK_FALSE(test::fs::exists(device_timing_cache(bench.config)));
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : cache corrompu avant préchauffage, nouvelle semence et plan chaud",
          "[prepare][builder][prewarm]") {
  Bench bench("prewarm-bad-cache");
  CHECK(bench.config.maximum_build_attempts() == 2);
  bench.config.prewarm_cache = true;
  CHECK(bench.config.maximum_build_attempts() == 3);
  test::write_file(device_timing_cache(bench.config), "abîmé\n");
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  CHECK(bench.builder_calls() == static_cast<std::size_t>(bench.config.maximum_build_attempts()));
  CHECK(bench.timing_cache() == std::vector<std::string>{"passe", "passe"});
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : rapport de couches absent ne rend pas le plan inutilisable",
          "[prepare][builder][prewarm]") {
  Bench bench("no-layers");
  bench.config.prewarm_cache = true;
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  CHECK(bench.builder_calls() == 2);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).layer_info));
}

TEST_CASE("TrtexecBuilder : annulation entre les deux passes préserve le cache",
          "[prepare][builder][prewarm]") {
  Bench bench("prewarm-needed");
  bench.config.prewarm_cache = true;
  test::write_file(device_timing_cache(bench.config), "ancien\n");
  std::stop_source stop;
  kirari::gpu::Progress progress{.report =
                                     [&](float fraction, const std::string&) {
                                       if (fraction >= 0.85F) stop.request_stop();
                                     },
                                 .stop = stop.get_token()};
  const auto result = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK(test::refusal(result) == RefusalCode::Cancelled);
  CHECK(bench.builder_calls() == 1);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
  CHECK(bench.timing_cache() == std::vector<std::string>{"ancien"});
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : construit, publie, puis réutilise le moteur", "[prepare][builder]") {
  Bench bench("ok");
  const TrtexecBuilder builder(bench.config);
  Steps steps;
  auto progress = steps.progress();
  const auto artifact = builder.build(bench.model, kHd, progress);
  REQUIRE(artifact);
  CHECK(test::read_file(artifact->path) == "moteur factice pour " + bench.model.onnx_path.string());
  CHECK(artifact->path.parent_path() == bench.cache());
  CHECK(test::stage_count(bench.cache()) == 0);

  // Clé du fork : contenu ONNX, réglages exacts, runtime, appareil.
  const auto content = onnx_source_key(test::as_bytes(test::read_file(bench.model.onnx_path)),
                                       bench.model.onnx_path.parent_path(), {});
  const auto expected =
      engine_name({.content = content.value(),
                   .settings = "--builderOptimizationLevel=5 --optShapes=input:1x3x1080x1920 --skipInference",
                   .runtime = bench.config.runtime.token(),
                   .device = bench.config.device.token(),
                   .build_environment = command_line_version()});
  CHECK(artifact->cache_key == expected.value());

  const auto args = bench.logged_args(kHd);
  REQUIRE(args.size() == 9);
  CHECK(args[0] == "--onnx=" + bench.model.onnx_path.string());
  CHECK(args[1].starts_with("--saveEngine=" + (bench.cache() / ".aji-build-").string()));
  CHECK(std::vector(args.begin() + 2, args.end() - 4) ==
        std::vector<std::string>{"--builderOptimizationLevel=5", "--optShapes=input:1x3x1080x1920",
                                 "--skipInference"});
  // Le rapport des couches, écrit dans le dossier de travail puis publié à côté du moteur.
  CHECK(args[5] == "--profilingVerbosity=detailed");
  CHECK(args[6].starts_with("--exportLayerInfo=" + (bench.cache() / ".aji-build-").string()));
  CHECK(args[7] == kTilingOption);
  CHECK(layer_counts(test::read_file(bench.plan(kHd).layer_info)).reformats == 2);
  // trtexec écrit dans une copie du timing cache, publiée après la construction.
  CHECK(args.back().starts_with("--timingCacheFile=" + (bench.cache() / ".aji-build-").string()));
  CHECK(args.back().ends_with("timing.cache"));
  CHECK(bench.timing_cache() == std::vector<std::string>{"passe"});

  REQUIRE_FALSE(steps.seen.empty());
  CHECK(std::ranges::is_sorted(steps.seen, {}, &std::pair<float, std::string>::first));
  CHECK(steps.seen.back() == std::pair<float, std::string>{1.0F, "Done"});

  Steps again;
  auto second = again.progress();
  CHECK(builder.build(bench.model, kHd, second).value().path == artifact->path);
  CHECK(bench.builder_calls() == 1);
  CHECK(again.seen.back().second == "Engine in cache");
}

TEST_CASE("TrtexecBuilder : sans rapport des couches, le moteur est publié quand même",
          "[prepare][builder]") {
  Bench bench("no-layers");
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  CHECK(test::fs::exists(bench.plan(kHd).engine));
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).layer_info));
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : RIFE garde ses îlots FP32, drapeaux TRT 11 retirés", "[prepare][builder]") {
  const test::FakeModel rife{.inputs = {{.dims = {1, 11, -1, -1}}}, .ops = {"Conv", "GridSample"}};
  Bench bench("ok", rife);
  const ShapeSet shapes = fixed(11, 1088, 1920);
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, shapes, progress));
  const auto args = bench.logged_args(shapes);
  // Petit graphe : niveau 5 (kTunedMaxNodes) ; les drapeaux d'E/S et de tactiques retirés.
  CHECK(std::vector(args.begin() + 2, args.end() - 4) ==
        std::vector<std::string>{"--builderOptimizationLevel=5", "--stronglyTyped",
                                 "--optShapes=input:1x11x1088x1920", "--skipInference"});
  CHECK(bench.plan(shapes).command.removed.size() == 3);
}

TEST_CASE("TrtexecBuilder : E/S HWC8 demandées après le nettoyage, et un autre moteur que celui en plans",
          "[prepare][builder]") {
  const test::FakeModel block{.inputs = {{.dims = {1, 28, 768, 1280}}}, .ops = {"Conv"}};
  Bench bench("ok", block);
  const ShapeSet shapes = fixed(28, 768, 1280);
  const BuildPlan planes = bench.plan(shapes);
  bench.config.hwc8_io = true;
  const BuildPlan hwc8 = bench.plan(shapes);
  CHECK(hwc8.engine_file != planes.engine_file);
  CHECK(hwc8.command.kept.ends_with(" --inputIOFormats=hwc8 --outputIOFormats=hwc8"));
  CHECK(hwc8.command.removed == planes.command.removed);
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, shapes, progress));
  const auto args = bench.logged_args(shapes);
  CHECK(std::ranges::find(args, "--inputIOFormats=hwc8") != args.end());
  CHECK(std::ranges::find(args, "--outputIOFormats=hwc8") != args.end());
}

TEST_CASE("TrtexecBuilder : trtexec construit sur la carte du rendu, pas sur l'appareil 0 (C37-01)",
          "[prepare][builder]") {
  Bench bench("ok");
  bench.config.device.name = "Autre RTX";  // la carte du rendu est l'appareil CUDA 1
  Steps steps;
  auto progress = steps.progress();
  // Sans ordinal, trtexec prend l'appareil 0 : le moteur serait celui d'une autre carte, il n'est pas publié.
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::DeviceMismatch);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
  bench.config.cuda_device = 1;
  auto again = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, again));
  const std::vector<std::string> args = bench.logged_args(kHd);
  CHECK(std::ranges::find(args, "--device=1") != args.end());
}

TEST_CASE("TrtexecBuilder : chaque échec de trtexec devient un refus, rien n'est publié",
          "[prepare][builder]") {
  const auto [mode, code, timeout] =
      GENERATE(table<std::string_view, RefusalCode, std::chrono::milliseconds>({
          {"fail", RefusalCode::BuilderFailed, 10s},
          {"crash", RefusalCode::BuilderCrashed, 10s},
          {"hang", RefusalCode::BuilderTimeout, 300ms},
          {"empty", RefusalCode::BuilderFailed, 10s},
      }));
  Bench bench(mode);
  bench.config.timeout = timeout;
  test::write_file(device_timing_cache(bench.config), "ancien\n");
  Steps steps;
  auto progress = steps.progress();
  const auto result = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK(test::refusal(result) == code);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
  CHECK(test::stage_count(bench.cache()) == 0);
  // Un trtexec qui plante en écrivant son timing cache ne touche pas au cache persistant.
  CHECK(bench.timing_cache() == std::vector<std::string>{"ancien"});
  if (mode == "fail") {
    CHECK(result.error().detail.find("fausse erreur de construction") != std::string::npos);
    CHECK(test::read_lines(bench.plan(kHd).log_file).back().starts_with("[kirari] "));
  }
}

TEST_CASE(
    "TrtexecBuilder : un plantage avec le timing cache se refait sans lui, le cache n'est accusé qu'au "
    "deuxième plantage de suite (B05-02, C05-07)",
    "[prepare][builder]") {
  Bench bench("crash-with-cache");
  const auto cache = device_timing_cache(bench.config);
  test::write_file(cache, "abîmé\n");
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  CHECK(bench.builder_calls() == 2);
  CHECK(test::fs::exists(bench.plan(kHd).engine));
  // Un plantage peut venir du pilote, d'un TDR ou de la mémoire : le premier ne coûte pas ses mesures au
  // cache.
  CHECK(bench.timing_cache() == std::vector<std::string>{"abîmé"});
  CHECK_FALSE(test::fs::exists(cache.string() + ".bad"));
  // Le même plantage à la construction suivante : le cache est alors accusé, mis de côté et remplacé.
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, fixed(3, 720, 1280), progress));
  CHECK(bench.timing_cache() == std::vector<std::string>{"passe"});
  CHECK(test::read_lines(cache.string() + ".bad") == std::vector<std::string>{"abîmé"});
}

TEST_CASE("TrtexecBuilder : un échec passager avec le cache ne lui coûte pas ses mesures (B05-03)",
          "[prepare][builder]") {
  Bench bench("fail-with-cache");
  const auto cache = device_timing_cache(bench.config);
  test::write_file(cache, "mesures de tous les modèles\n");
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  CHECK(bench.builder_calls() == 2);
  // Le second essai a réussi sans cache, mais l'échec ne venait pas de lui : l'ancien cache est gardé.
  CHECK(bench.timing_cache() == std::vector<std::string>{"mesures de tous les modèles"});
  CHECK_FALSE(test::fs::exists(cache.string() + ".bad"));
}

TEST_CASE("TrtexecBuilder : un échec qui nomme le timing cache le remplace", "[prepare][builder]") {
  Bench bench("bad-cache");
  const auto cache = device_timing_cache(bench.config);
  test::write_file(cache, "abîmé\n");
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, kHd, progress));
  CHECK(bench.timing_cache() == std::vector<std::string>{"passe"});
  CHECK(test::fs::exists(cache.string() + ".bad"));
}

TEST_CASE("TrtexecBuilder : annulation pendant la construction", "[prepare][builder]") {
  Bench bench("hang");
  std::stop_source stop;
  kirari::gpu::Progress progress{.report =
                                     [&](float, const std::string& stage) {
                                       if (stage == "Choosing tactics") stop.request_stop();
                                     },
                                 .stop = stop.get_token()};
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::Cancelled);
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : le modèle est vérifié avant de lancer trtexec", "[prepare][builder]") {
  Steps steps;
  auto progress = steps.progress();
  SECTION("SHA-256 différent") {
    Bench bench("ok");
    bench.model.sha256 = sha256_hex("autre chose");
    CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
          RefusalCode::ModelMismatch);
  }
  SECTION("précision annoncée différente du graphe") {
    Bench bench("ok", {}, TensorType::F32);
    CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
          RefusalCode::ModelMismatch);
  }
  SECTION("RIFE en FP32") {
    Bench bench("ok", {.inputs = {{.elem_type = 1, .dims = {1, 11, -1, -1}}}, .ops = {"GridSample"}},
                TensorType::F32);
    CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, fixed(11, 64, 64), progress)) ==
          RefusalCode::ModelMismatch);
  }
  SECTION("canaux fixés par le graphe") {
    Bench bench("ok");
    CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, fixed(4, 64, 64), progress)) ==
          RefusalCode::ModelMismatch);
  }
  SECTION("TensorRT 10") {
    Bench bench("ok");
    bench.config.runtime.major = 10;
    CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
          RefusalCode::FieldOutOfRange);
  }
  CHECK(steps.seen.empty());
}

TEST_CASE("TrtexecBuilder : trtexec absent", "[prepare][builder]") {
  Bench bench("ok");
  bench.config.trtexec = bench.dir_ / "absent";
  Steps steps;
  auto progress = steps.progress();
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::BuilderFailed);
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : un plan valide reste chargeable sans constructeur", "[prepare][builder]") {
  Bench bench("ok");
  Steps steps;
  auto progress = steps.progress();
  const auto built = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  REQUIRE(built);
  bench.config.trtexec.clear();
  const auto cached = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  REQUIRE(cached);
  CHECK(cached->reused);
  CHECK(cached->path == built->path);
  CHECK(bench.builder_calls() == 1);
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, fixed(3, 720, 1280), progress)) ==
        RefusalCode::FieldMissing);
  CHECK(bench.builder_calls() == 1);
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : le cache seul interdit un constructeur pourtant disponible",
          "[prepare][builder]") {
  Bench bench("ok");
  Steps steps;
  auto progress = steps.progress();
  bench.config.cache_only = true;
  const auto missing = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  CHECK_FALSE(missing);
  CHECK(bench.builder_calls() == 0);
  if (!missing) {
    CHECK(missing.error().code == RefusalCode::FieldMissing);
    CHECK(missing.error().detail.find("construction locale désactivée") != std::string::npos);
  }
  bench.config.cache_only = false;
  const auto built = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  REQUIRE(built);
  bench.config.cache_only = true;
  const auto cached = TrtexecBuilder(bench.config).build(bench.model, kHd, progress);
  REQUIRE(cached);
  CHECK(cached->reused);
  CHECK(cached->path == built->path);
  CHECK(bench.builder_calls() == 1);
  CHECK(test::stage_count(bench.cache()) == 0);
}

TEST_CASE("TrtexecBuilder : ONNX statique, aucun profil de formes", "[prepare][builder]") {
  Bench bench("ok", {.inputs = {{.dims = {1, 3, 720, 1280}}}});
  const ShapeSet shapes = fixed(3, 720, 1280);
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(TrtexecBuilder(bench.config).build(bench.model, shapes, progress));
  const auto args = bench.logged_args(shapes);
  CHECK(std::vector(args.begin() + 2, args.end() - 4) ==
        std::vector<std::string>{"--builderOptimizationLevel=5", "--skipInference"});
}

TEST_CASE("TrtexecBuilder : graphe statique à plusieurs entrées nommées autrement", "[prepare][builder]") {
  // Un graphe aux tailles fixées (l'ancien graphe « fusion » de GMFSS) : half0, half1, warped…, aucun « input
  // ».
  Steps steps;
  auto progress = steps.progress();
  const ShapeSet shapes = fixed(3, 96, 128);
  SECTION("statique : sa première entrée sert aux formes, aucun profil") {
    Bench bench("ok", {.inputs = {{.name = "half0", .dims = {1, 3, 96, 128}},
                                  {.name = "half1", .dims = {1, 3, 96, 128}}}});
    REQUIRE(TrtexecBuilder(bench.config).build(bench.model, shapes, progress));
    const auto args = bench.logged_args(shapes);
    CHECK(std::vector(args.begin() + 2, args.end() - 4) ==
          std::vector<std::string>{"--builderOptimizationLevel=5", "--skipInference"});
  }
  SECTION("une entrée d'une autre précision est refusée") {
    Bench bench("ok", {.inputs = {{.name = "half0", .dims = {1, 3, 96, 128}},
                                  {.name = "half1", .elem_type = 1, .dims = {1, 3, 96, 128}}}});
    CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, shapes, progress)) ==
          RefusalCode::ModelMismatch);
  }
  SECTION("dynamique : l'entrée doit porter le nom attendu") {
    Bench bench("ok", {.inputs = {{.name = "frames", .dims = {1, 6, -1, -1}}}});
    CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, fixed(6, 64, 64), progress)) ==
          RefusalCode::ModelMismatch);
  }
  SECTION("jumelles libres : la première sert aux formes, toutes reçoivent le profil") {
    Bench bench("ok", {.inputs = {{.name = "input_0", .dims = {1, 3, -1, -1}},
                                  {.name = "input_1", .dims = {1, 3, -1, -1}}}});
    const ShapeSet loose{.min = {{1, 3, 96, 120}}, .opt = {{1, 3, 96, 128}}, .max = {{1, 3, 96, 128}}};
    REQUIRE(TrtexecBuilder(bench.config).build(bench.model, loose, progress));
    const auto args = bench.logged_args(loose);
    CAPTURE(args);
    CHECK(std::ranges::contains(args, "--minShapes=input_0:1x3x96x120,input_1:1x3x96x120"));
    CHECK(std::ranges::contains(args, "--maxShapes=input_0:1x3x96x128,input_1:1x3x96x128"));
  }
}

#ifndef _WIN32
TEST_CASE("TrtexecBuilder : un poids externe qui sort du dossier par un lien symbolique est refusé",
          "[prepare][builder]") {
  Bench bench("ok", {.external = {"poids.bin"}});
  Steps steps;
  auto progress = steps.progress();
  test::TempDir outside;
  test::write_file(outside.path() / "secret.bin", "hors du dossier");
  test::fs::create_symlink(outside.path() / "secret.bin", bench.model.onnx_path.parent_path() / "poids.bin");
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::ModelMismatch);
}

TEST_CASE("TrtexecBuilder : le même lien est refusé pour un modèle nommé sans dossier (A04-05)",
          "[prepare][builder]") {
  Bench bench("ok", {.external = {"poids.bin"}});
  Steps steps;
  auto progress = steps.progress();
  test::TempDir outside;
  test::write_file(outside.path() / "secret.bin", "hors du dossier");
  test::fs::create_symlink(outside.path() / "secret.bin", bench.model.onnx_path.parent_path() / "poids.bin");
  // « --model=modele.onnx » : le chemin n'a pas de dossier, le dossier courant est celui du modèle.
  kirari::gpu::ModelSpec bare = bench.model;
  bare.onnx_path = bench.model.onnx_path.filename();
  const test::fs::path previous = test::fs::current_path();
  test::fs::current_path(bench.model.onnx_path.parent_path());
  const auto built = TrtexecBuilder(bench.config).build(bare, kHd, progress);
  test::fs::current_path(previous);
  CHECK(test::refusal(built) == RefusalCode::ModelMismatch);
}
#endif

TEST_CASE("TrtexecBuilder : la vérification du moteur peut refuser sa publication", "[prepare][builder]") {
  Bench bench("ok");
  const TrtexecBuilder builder(
      bench.config, [](const test::fs::path&) -> std::expected<void, kirari::Refusal> {
        return std::unexpected(kirari::Refusal{RefusalCode::BuilderFailed, "désérialisation impossible"});
      });
  Steps steps;
  auto progress = steps.progress();
  CHECK(test::refusal(builder.build(bench.model, kHd, progress)) == RefusalCode::BuilderFailed);
  CHECK_FALSE(test::fs::exists(bench.plan(kHd).engine));
}

TEST_CASE("TrtexecBuilder : un modèle modifié pendant la construction n'est pas publié",
          "[prepare][builder]") {
  Bench bench("mutate");
  Steps steps;
  auto progress = steps.progress();
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::ModelMismatch);
  CHECK(test::stage_count(bench.cache()) == 0);
  CHECK(std::ranges::none_of(test::fs::directory_iterator(bench.cache()),
                             [](const auto& entry) { return entry.path().extension() == ".engine"; }));
}

TEST_CASE("TrtexecBuilder : un ONNX qui n'est pas un fichier est refusé sans exception",
          "[prepare][builder]") {
  Bench bench("ok");
  test::fs::remove(bench.model.onnx_path);
  test::fs::create_directories(bench.model.onnx_path);  // un dossier à la place du modèle
  Steps steps;
  auto progress = steps.progress();
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::ModelUnreadable);
  test::fs::remove(bench.model.onnx_path);
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::ModelUnreadable);
}

TEST_CASE("TrtexecBuilder : deux demandes simultanées, un seul trtexec", "[prepare][builder]") {
  Bench bench("slow");
  const TrtexecBuilder builder(bench.config);
  std::vector<test::fs::path> paths(2);
  {
    std::vector<std::jthread> threads;
    for (std::size_t i = 0; i < paths.size(); ++i) {
      threads.emplace_back([&, i] {
        Steps steps;
        auto progress = steps.progress();
        if (auto artifact = builder.build(bench.model, kHd, progress)) paths[i] = artifact->path;
      });
    }
  }
  CHECK_FALSE(paths[0].empty());
  CHECK(paths[0] == paths[1]);
  CHECK(bench.builder_calls() == 1);
}

TEST_CASE("TrtexecBuilder : un timing cache par GPU, partagé par les tailles et les modèles",
          "[prepare][builder]") {
  Bench bench("ok");
  const TrtexecBuilder builder(bench.config);
  Steps steps;
  auto progress = steps.progress();
  REQUIRE(builder.build(bench.model, kHd, progress));
  REQUIRE(builder.build(bench.model, fixed(3, 720, 1280), progress));
  // La seconde taille a reçu les temps de la première, puis ajouté les siens.
  CHECK(bench.timing_cache() == std::vector<std::string>{"passe", "passe"});
  const auto cache = device_timing_cache(bench.config);
  CHECK(cache.parent_path() == bench.cache());
  CHECK(cache.filename().string().starts_with("aji-timing-"));
  CHECK(std::ranges::none_of(test::fs::directory_iterator(bench.cache()), [](const auto& entry) {
    return entry.path().string().ends_with(".engine.timing.cache");
  }));

  // Un autre GPU, ou une autre version de TensorRT : un autre cache.
  TrtexecConfig other = bench.config;
  other.device.uuid[0] = 1;
  CHECK(device_timing_cache(other) != cache);
  other = bench.config;
  other.runtime.minor = 4;
  CHECK(device_timing_cache(other) != cache);
}

TEST_CASE("TrtexecBuilder : un trtexec à la fois par GPU, les temps de chacun gardés", "[prepare][builder]") {
  Bench bench("slow");
  test::write_file(bench.dir_ / "modeles/autre.onnx", test::onnx({.ops = {"Conv", "PRelu"}}));
  const kirari::gpu::ModelSpec other{.id = "autre",
                                     .onnx_path = bench.dir_ / "modeles/autre.onnx",
                                     .sha256 = sha256_file(bench.dir_ / "modeles/autre.onnx").value(),
                                     .precision = TensorType::F16};
  const TrtexecBuilder builder(bench.config);
  // Pas de std::vector<bool> : ses éléments partagent un mot, que les deux threads écriraient.
  std::array<bool, 2> built{};
  {
    std::vector<std::jthread> threads;
    for (std::size_t i = 0; i < built.size(); ++i) {
      threads.emplace_back([&, i] {
        Steps steps;
        auto progress = steps.progress();
        built[i] = builder.build(i == 0 ? bench.model : other, kHd, progress).has_value();
      });
    }
  }
  CHECK(built == std::array<bool, 2>{true, true});
  CHECK(test::read_lines(bench.cache() / "trtexec.runs") ==
        std::vector<std::string>{"début", "fin", "début", "fin"});
  CHECK(bench.timing_cache() == std::vector<std::string>{"passe", "passe"});
}

TEST_CASE("TrtexecBuilder : l'attente du GPU se dit et s'annule", "[prepare][builder]") {
  Bench bench("ok");
  test::fs::create_directories(bench.cache());
  test::fs::path lock_file = device_timing_cache(bench.config);
  lock_file += ".build-lock";
  std::stop_source stop;
  std::vector<std::string> stages;
  kirari::gpu::Progress progress{.report =
                                     [&](float, const std::string& stage) {
                                       stages.push_back(stage);
                                       if (stage == "Waiting for another build on this GPU")
                                         stop.request_stop();
                                     },
                                 .stop = stop.get_token()};
  auto held = KeyLock::acquire(lock_file);
  REQUIRE(held);
  CHECK(test::refusal(TrtexecBuilder(bench.config).build(bench.model, kHd, progress)) ==
        RefusalCode::Cancelled);
  CHECK(std::ranges::find(stages, "Waiting for another build on this GPU") != stages.end());
  CHECK(bench.builder_calls() == 0);
  CHECK(test::stage_count(bench.cache()) == 0);
}
