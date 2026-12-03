// Réglages et ligne de commande de trtexec. Les chaînes attendues de
// sanitize_trt11 sortent de sanitize_settings_trt11 (aji_trt.cpp:815-860 du
// fork, commit 118c272) compilée telle quelle sur les mêmes entrées.
#include "prepare/trtexec_command.h"

#include <catch2/catch_test_macros.hpp>

#include "gpu/backend.h"
#include "prepare/model_source.h"
#include "prepare/onnx_scan.h"
#include "prepare/sha256.h"
#include "prepare/trt_build_args.h"
#include "prepare/trtexec_progress.h"
#include "support.h"

using namespace kirari::prepare;
using kirari::RefusalCode;

namespace {

kirari::gpu::ShapeSet fixed(std::int64_t channels, std::int64_t h, std::int64_t w) {
  const kirari::gpu::Shape shape{{1, channels, h, w}};
  return {.min = shape, .opt = shape, .max = shape};
}

}  // namespace

TEST_CASE("engine_settings : chaînes du fork pour SPAN et RIFE", "[prepare][trtexec]") {
  // DEFAULT_TRT_ENGINE_SETTINGS (aji_trt.cpp:206-208), %video_resolution% remplacé.
  CHECK(engine_settings(Recipe::Upscaler, "input", fixed(3, 1080, 1920)) ==
        "--builderOptimizationLevel=5 --optShapes=input:1x3x1080x1920 --skipInference");
  // setup_rife (aji_trt.cpp:1317-1320).
  CHECK(
      engine_settings(Recipe::Fp32Islands, "input", fixed(11, 1088, 1920)) ==
      "--stronglyTyped --optShapes=input:1x11x1088x1920 --inputIOFormats=fp16:chw --outputIOFormats=fp16:chw "
      "--tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT --skipInference");
  // Petit RIFE : le niveau 5 devant, le reste inchangé.
  CHECK(engine_settings(Recipe::Fp32IslandsTuned, "input", fixed(11, 1088, 1920)) ==
        "--builderOptimizationLevel=5 --stronglyTyped --optShapes=input:1x11x1088x1920 "
        "--inputIOFormats=fp16:chw --outputIOFormats=fp16:chw "
        "--tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT --skipInference");
}

TEST_CASE("engine_settings : les entrées jumelles suivent le profil de la première", "[prepare][trtexec]") {
  const kirari::gpu::ShapeSet loose{
      .min = {{1, 3, 1080, 1912}}, .opt = {{1, 3, 1080, 1920}}, .max = {{1, 3, 1080, 1920}}};
  // Les traits gardés de TemporalFix (prepare/onnx_cache.h) : mêmes formes, leurs propres canaux.
  // Des canaux libres (0) suivent ceux de l'entrée nommée.
  const std::vector<ShapeTwin> twins{{.name = "input_1", .channels = 0},
                                     {.name = "features_0", .channels = 4}};
  CHECK(engine_settings(Recipe::Fp32Islands, "input_0", loose, twins) ==
        "--stronglyTyped --minShapes=input_0:1x3x1080x1912,input_1:1x3x1080x1912,features_0:1x4x1080x1912 "
        "--optShapes=input_0:1x3x1080x1920,input_1:1x3x1080x1920,features_0:1x4x1080x1920 "
        "--maxShapes=input_0:1x3x1080x1920,input_1:1x3x1080x1920,features_0:1x4x1080x1920 "
        "--inputIOFormats=fp16:chw --outputIOFormats=fp16:chw --tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT "
        "--skipInference");
}

TEST_CASE("engine_settings : profil dynamique et ONNX statique", "[prepare][trtexec]") {
  const kirari::gpu::ShapeSet dynamic{
      .min = {{1, 3, 360, 640}}, .opt = {{1, 3, 720, 1280}}, .max = {{1, 3, 1080, 1920}}};
  CHECK(engine_settings(Recipe::Upscaler, "input", dynamic) ==
        "--builderOptimizationLevel=5 --skipInference --minShapes=input:1x3x360x640 "
        "--optShapes=input:1x3x720x1280 --maxShapes=input:1x3x1080x1920");
  // Préréglage « Dynamic » du Manager (MainWindowViewModel.cs:1606-1610) appliqué
  // au réglage par défaut, octet pour octet : la clé du moteur du fork est reprise.
  const kirari::gpu::ShapeSet manager_dynamic{
      .min = {{1, 3, 8, 8}}, .opt = {{1, 3, 1080, 1920}}, .max = {{1, 3, 1080, 1920}}};
  CHECK(engine_settings(Recipe::Upscaler, "input", manager_dynamic) ==
        "--builderOptimizationLevel=5 --skipInference --minShapes=input:1x3x8x8 "
        "--optShapes=input:1x3x1080x1920 --maxShapes=input:1x3x1080x1920");
  // Préréglage « Static ONNX » du Manager : aucun profil (RemoveShapeArgs).
  CHECK(engine_settings(Recipe::Upscaler, "input", std::nullopt) ==
        "--builderOptimizationLevel=5 --skipInference");
  CHECK(shapes_label(dynamic) == "640x360-1920x1080");
  CHECK(shapes_label(fixed(3, 1080, 1920)) == "1920x1080");
}

TEST_CASE("sanitize_trt11 : parité avec le fork", "[prepare][trtexec]") {
  CHECK(sanitize_trt11("--stronglyTyped --optShapes=input:1x3x1080x1920 --inputIOFormats=fp16:chw "
                       "--outputIOFormats=fp16:chw --builderOptimizationLevel=5 "
                       "--tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT --skipInference")
            .kept ==
        "--stronglyTyped --optShapes=input:1x3x1080x1920 --builderOptimizationLevel=5 --skipInference");
  CHECK(sanitize_trt11("--stronglyTyped --optShapes=input:1x11x1088x1920 --inputIOFormats=fp16:chw "
                       "--outputIOFormats=fp16:chw --tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT --skipInference")
            .kept == "--stronglyTyped --optShapes=input:1x11x1088x1920 --skipInference");
  CHECK(sanitize_trt11("--fp16 --workspace=4096 --best --fp16x --int8").kept ==
        "--memPoolSize=workspace:4096M --fp16x ");
  CHECK(sanitize_trt11(
            "--optShapes=input:1x3x720x1280 --fp16 --tacticSources=-CUDNN --workspace=2048 --buildOnly")
            .kept == "--optShapes=input:1x3x720x1280 --memPoolSize=workspace:2048M ");
  CHECK(sanitize_trt11("--bf16  --int8   --skipInference --outputIOFormats=fp16:chw").kept ==
        "--skipInference ");
  // Bords du fork, gardés tels quels : seul le bord droit d'un drapeau est vérifié,
  // et seul le premier --workspace est réécrit.
  CHECK(sanitize_trt11("x--fp16 --int8").kept == "x");
  CHECK(sanitize_trt11("--workspace=1 --workspace=2").kept == "--memPoolSize=workspace:1M --workspace=2");
  CHECK(sanitize_trt11("--tacticSources=-CUDNN").kept.empty());
}

TEST_CASE("sanitize_trt11 : chaque drapeau retiré est nommé", "[prepare][trtexec]") {
  const auto result = sanitize_trt11("--fp16 --inputIOFormats=fp16:chw --workspace=64 --skipInference");
  CHECK(result.removed == std::vector<std::string>{"--fp16", "--inputIOFormats=fp16:chw",
                                                   "--workspace=64 → --memPoolSize=workspace:64M"});
  CHECK(sanitize_trt11("--builderOptimizationLevel=5 --skipInference").removed.empty());
}

TEST_CASE("trtexec_arguments : chemins sans guillemets, timing cache en dernier", "[prepare][trtexec]") {
  const TrtexecPaths paths{.onnx = "/modèles/span.onnx",
                           .engine = "/cache/.aji-build-1/model.engine",
                           .timing_cache = "/cache/.aji-build-1/timing.cache"};
  CHECK(trtexec_arguments(paths, "--stronglyTyped  --skipInference ") ==
        std::vector<std::string>{"--onnx=/modèles/span.onnx", "--saveEngine=/cache/.aji-build-1/model.engine",
                                 "--stronglyTyped", "--skipInference", "--tilingOptimizationLevel=3",
                                 "--timingCacheFile=/cache/.aji-build-1/timing.cache"});
}

TEST_CASE("Constructeur dans le processus : il lit tout ce que trtexec_arguments écrit",
          "[prepare][trtexec]") {
  const TrtexecPaths paths{.onnx = "/m/span.onnx",
                           .engine = "/c/e.engine",
                           .timing_cache = "/c/timing.cache",
                           .layer_info = "/c/e.layers.json"};
  // Ce que le constructeur reçoit : les réglages nettoyés pour TensorRT 11 (BuildPlan::command).
  const std::string settings =
      sanitize_trt11(engine_settings(Recipe::Fp32IslandsTuned, "input", fixed(11, 1088, 1920)) +
                     " --workspace=2048")
          .kept;
  const auto args = parse_trt_build_args(trtexec_arguments(paths, settings, 1));
  REQUIRE(args);
  CHECK(args->onnx == "/m/span.onnx");
  CHECK(args->engine == "/c/e.engine");
  CHECK(args->layer_info == "/c/e.layers.json");
  CHECK(args->timing_cache == "/c/timing.cache");
  CHECK(args->device == 1);
  CHECK(args->optimization_level == 5);
  CHECK(args->tiling_level == 3);
  CHECK(args->strongly_typed);
  CHECK(args->detailed);
  CHECK(args->workspace_mib == 2048);
  const std::vector<NamedShape> shape{{.name = "input", .dims = {1, 11, 1088, 1920}}};
  CHECK(args->opt == shape);
  CHECK(args->min == shape);
  CHECK(args->max == shape);
  // Un argument qu'il ne suit pas laisse trtexec seul juge.
  CHECK_FALSE(parse_trt_build_args(std::vector<std::string>{"--onnx=/m.onnx", "--fp16"}));
  CHECK_FALSE(parse_trt_build_args(std::vector<std::string>{"--optShapes=input:1x3x0x8", "--onnx=/m.onnx"}));
  CHECK_FALSE(parse_trt_build_args(std::vector<std::string>{"--saveEngine=/e"}));
}

TEST_CASE("Constructeur dans le processus : chaque étape du moniteur fait avancer la barre",
          "[prepare][trtexec]") {
  TrtexecProgress progress;
  CHECK(progress.feed("[I] Finished parsing network model.")->fraction == 0.10F);
  const auto step = progress.feed("&&&& PROGRESS 0.5000 Tactic Selection");
  REQUIRE(step);
  CHECK(step->stage == "Choosing tactics");
  CHECK(step->fraction > 0.49F);
  CHECK(step->fraction < 0.51F);
  CHECK_FALSE(progress.feed("&&&& PROGRESS 0.4000 Tactic Selection"));  // jamais en arrière
  CHECK_FALSE(progress.feed("&&&& PROGRESS 1.5 Tactic Selection"));     // hors de [0, 1]
  CHECK_FALSE(progress.feed("&&&& PROGRESS abc"));
  CHECK(TrtexecProgress::monitored("&&&& PROGRESS 1.0000 Serializing")->stage == "Serializing the engine");
}

TEST_CASE("trtexec_arguments : un pavage L2 demandé par les réglages remplace celui d'office",
          "[prepare][trtexec]") {
  // La paire GMFSS (gpu::ModelSpec::tuned faux) : plan_build ajoute le niveau 0 aux réglages hachés.
  const TrtexecPaths paths{
      .onnx = "/m/pair.onnx", .engine = "/c/e.engine", .timing_cache = "/c/timing.cache"};
  CHECK(trtexec_arguments(paths, "--skipInference --tilingOptimizationLevel=0") ==
        std::vector<std::string>{"--onnx=/m/pair.onnx", "--saveEngine=/c/e.engine", "--skipInference",
                                 "--tilingOptimizationLevel=0", "--timingCacheFile=/c/timing.cache"});
}

TEST_CASE("trtexec_arguments : rapport des couches détaillé, hors de la clé", "[prepare][trtexec]") {
  const TrtexecPaths paths{.onnx = "/m/span.onnx",
                           .engine = "/cache/.aji-build-1/model.engine",
                           .timing_cache = "/cache/.aji-build-1/timing.cache",
                           .layer_info = "/cache/.aji-build-1/layers.json"};
  CHECK(trtexec_arguments(paths, "--skipInference") ==
        std::vector<std::string>{
            "--onnx=/m/span.onnx", "--saveEngine=/cache/.aji-build-1/model.engine", "--skipInference",
            "--profilingVerbosity=detailed", "--exportLayerInfo=/cache/.aji-build-1/layers.json",
            "--tilingOptimizationLevel=3", "--timingCacheFile=/cache/.aji-build-1/timing.cache"});
  CHECK(layer_info_for("/cache/aji-v3-x.engine") == "/cache/aji-v3-x.engine.layers.json");
}

TEST_CASE("layer_counts : couches et reformatages du rapport de trtexec", "[prepare][trtexec]") {
  const std::string json = R"j({"Layers": [
    {"Name": "Reformatting CopyNode for Input Tensor 0 to /conv1/Conv", "LayerType": "Reformat"},
    {"Name": "/conv1/Conv + PWN(/act/PRelu)", "LayerType" :"CaskConvolution"},
    {"Name": "/up/Resize", "LayerType":
       "Reformat"},
    {"Name": "{ForeignNode[/a.../b]}", "LayerType": "Myelin"}],
  "Bindings": ["input", "output"]})j";
  const LayerCounts counts = layer_counts(json);
  CHECK(counts.layers == 4);
  CHECK(counts.reformats == 2);
  CHECK(layer_counts("").layers == 0);
  CHECK(layer_counts(R"({"Layers": []})").reformats == 0);
}

TEST_CASE("check_shapes : dimensions positives et ordonnées", "[prepare][trtexec]") {
  CHECK(check_shapes(fixed(3, 720, 1280)));
  CHECK(test::refusal(check_shapes(fixed(3, 0, 1280))) == RefusalCode::FieldOutOfRange);
  const kirari::gpu::ShapeSet reversed{
      .min = {{1, 3, 1080, 1920}}, .opt = {{1, 3, 720, 1280}}, .max = {{1, 3, 1080, 1920}}};
  CHECK(test::refusal(check_shapes(reversed)) == RefusalCode::FieldOutOfRange);
}

TEST_CASE("TrtexecProgress : repères dans l'ordre, jamais de recul", "[prepare][trtexec]") {
  TrtexecProgress progress;
  CHECK(progress.feed("&&&& RUNNING TensorRT.trtexec [TensorRT v110300]")->fraction == 0.02F);
  CHECK_FALSE(progress.feed("[I] === Model Options ==="));
  const auto parsing =
      progress.feed("[10/18/2026-15:29:26] [I] Finished parsing network model. Parse time: 0.02");
  REQUIRE(parsing);
  CHECK(parsing->stage == "Choosing tactics");
  CHECK_FALSE(progress.feed("[I] Start parsing network model."));  // repère antérieur : ignoré
  CHECK_FALSE(progress.passed());
  CHECK(progress.feed("&&&& PASSED TensorRT.trtexec")->fraction == 1.0F);
  CHECK(progress.passed());
}

TEST_CASE("TrtexecProgress : dernière erreur et échec", "[prepare][trtexec]") {
  TrtexecProgress progress;
  progress.feed("[E] Error[1]: première");
  progress.feed("  [10/18/2026] [E] Error[4]: seconde  ");
  progress.feed("&&&& FAILED TensorRT.trtexec");
  CHECK(progress.failed());
  CHECK(progress.last_error() == "[10/18/2026] [E] Error[4]: seconde");
}

TEST_CASE("trtexec : celui du paquet seulement s'il a l'empreinte relevée à la construction", "[trtexec]") {
  const test::TempDir dir;
  const auto beside = dir.path() / "trtexec";
  test::write_file(beside, "trtexec");
  const std::string good = sha256_hex("trtexec");
  CHECK(pick_trtexec(beside, good, {}) == beside);
  CHECK(pick_trtexec(beside, std::string(64, '0'), {}).empty());
  CHECK(pick_trtexec(beside, "", "/opt/trtexec") == "/opt/trtexec");
  CHECK(pick_trtexec(dir.path() / "absent", good, {}).empty());
}

TEST_CASE("trtexec_arguments : l'ordinal CUDA de la carte du rendu (C37-01)", "[prepare][trtexec]") {
  const TrtexecPaths paths{
      .onnx = "/m/span.onnx", .engine = "/c/model.engine", .timing_cache = "/c/timing.cache"};
  CHECK(trtexec_arguments(paths, "--skipInference", 1) ==
        std::vector<std::string>{"--onnx=/m/span.onnx", "--saveEngine=/c/model.engine", "--device=1",
                                 "--skipInference", "--tilingOptimizationLevel=3",
                                 "--timingCacheFile=/c/timing.cache"});
  CHECK(trtexec_selected_device("[11/12/2026-10:00:00] [I] Selected Device: NVIDIA GeForce RTX 3060\r") ==
        "NVIDIA GeForce RTX 3060");
  CHECK_FALSE(trtexec_selected_device("[I] Selected Device ID: 1"));
  CHECK_FALSE(trtexec_selected_device("[I] Device 0: \"NVIDIA GeForce RTX 4070\""));
}

// C05-09 : ni le nettoyage de TensorRT 11 ni les arguments ajoutés par trtexec_arguments n'entrent dans la
// clé du moteur. Cette ligne est donc figée ici : qui la change doit monter kCommandLineVersion
// (trtexec_command.h), sinon les moteurs déjà en cache, construits avec l'ancienne ligne, seraient repris
// tels quels.
TEST_CASE("La ligne de commande de trtexec est figée par la version de la clé", "[prepare][trtexec]") {
  const kirari::gpu::Shape shape{{1, 3, 1080, 1920}};
  const kirari::gpu::ShapeSet shapes{.min = shape, .opt = shape, .max = shape};
  std::string all;
  for (const Recipe recipe : {Recipe::Upscaler, Recipe::Fp32Islands, Recipe::Fp32IslandsTuned}) {
    const auto settings = sanitize_trt11(engine_settings(recipe, "input", shapes));
    for (const std::string& arg : trtexec_arguments(
             {.onnx = "m.onnx", .engine = "e.engine", .timing_cache = "t.cache", .layer_info = "l.json"},
             settings.kept))
      all += arg + '\n';
    all += "--\n";
  }
  INFO("kCommandLineVersion = " << kCommandLineVersion
                                << " : la ligne a changé, monter la version puis ce condensé");
  CHECK(sha256_hex(all) == "5decb1ced627bd0ec7ec99f8b667b84e825ca36166e2793a1d6f802eca4dd981");
  CHECK(kCommandLineVersion == 2);
}

TEST_CASE("recipe_for : un petit graphe à GridSample au niveau 5, sauf ModelSpec::tuned faux (GMFSS)",
          "[prepare][trtexec]") {
  const OnnxSummary small{.grid_samples = 4, .nodes = 900};
  kirari::gpu::ModelSpec model{.id = "fusion", .precision = kirari::gpu::TensorType::F16};
  CHECK(recipe_for(model, small) == Recipe::Fp32IslandsTuned);
  model.tuned = false;
  CHECK(recipe_for(model, small) == Recipe::Fp32Islands);
  const OnnxSummary large{.grid_samples = 4, .nodes = kTunedMaxNodes + 1};
  model.tuned = true;
  CHECK(recipe_for(model, large) == Recipe::Fp32Islands);
}
