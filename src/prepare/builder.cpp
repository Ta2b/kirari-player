// Repris de animejanai-inference-rtx@118c272 src/aji_trt.cpp:542-582, 691-806
// et 862-890 : clé du moteur, journal de construction à côté du moteur, code
// de sortie et place libre dans le refus, aucun moteur incomplet publié.
#include "prepare/builder.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <spdlog/logger.h>

#include "core/file_sync.h"
#include "core/text.h"
#include "prepare/cache.h"
#include "prepare/cache_io.h"
#include "prepare/key_lock.h"
#include "prepare/log.h"
#include "prepare/prebuilt_plan.h"
#include "prepare/process.h"
#include "prepare/sha256.h"
#include "prepare/trt_build_args.h"
#include "prepare/trtexec_progress.h"
#include "prepare/utf8.h"

namespace kirari::prepare {
namespace {

namespace fs = std::filesystem;

void report(gpu::Progress& progress, float fraction, const std::string& stage) {
  if (progress.report) progress.report(fraction, stage);
}

std::string free_space(const fs::path& folder) {
  std::error_code error;
  const auto space = fs::space(folder, error);
  return error ? "inconnue" : std::format("{} octets", space.available);
}

// Sous ce seuil de place libre, un moteur ne s'écrit pas : l'échec de trtexec est un disque plein (A39-10).
constexpr std::uintmax_t kMinFreeBytes = std::uintmax_t{512} * 1024 * 1024;

bool disk_nearly_full(const fs::path& folder) {
  std::error_code error;
  const auto space = fs::space(folder, error);
  return !error && space.available < kMinFreeBytes;
}

// Traduit la fin de trtexec en refus ; rien quand il a réussi.
std::expected<void, Refusal> judge(const ProcessExit& exit, const TrtexecProgress& parsed,
                                   const BuildPlan& plan, std::chrono::milliseconds timeout) {
  const std::string error = parsed.last_error().empty() ? "" : " ; dernière erreur : " + parsed.last_error();
  const std::string where = " ; journal : " + utf8_path(plan.log_file);
  switch (exit.kind) {
    case ExitKind::Cancelled:
      return std::unexpected(Refusal{RefusalCode::Cancelled, "construction annulée de " + plan.engine_file});
    case ExitKind::TimedOut:
      return std::unexpected(
          Refusal{RefusalCode::BuilderTimeout,
                  std::format("trtexec a dépassé son délai de {:.1f} s{}{}",
                              std::chrono::duration<double>(timeout).count(), error, where)});
    case ExitKind::Crashed:
      return std::unexpected(
          Refusal{RefusalCode::BuilderCrashed, "trtexec : " + describe(exit) + error + where});
    case ExitKind::Exited:
      break;
  }
  if ((exit.code != 0 || parsed.failed()) && disk_nearly_full(plan.engine.parent_path())) {
    return std::unexpected(Refusal{
        RefusalCode::InsufficientSpace,
        std::format(
            "trtexec a échoué faute de place : {} libres dans le dossier du moteur, il en faut au moins "
            "512 Mo{}{}",
            free_space(plan.engine.parent_path()), error, where)});
  }
  if (exit.code != 0 || parsed.failed()) {
    return std::unexpected(Refusal{
        RefusalCode::BuilderFailed,
        std::format(
            "trtexec : {}{}{} ; place libre du cache : {}. Vérifiez la place, les droits du cache et le "
            "journal, puis rouvrez la vidéo.",
            describe(exit), error, where, free_space(plan.engine.parent_path()))});
  }
  return {};
}

// Sous Windows, trtexec relit sa ligne de commande dans la page ANSI du système : un chemin qu'elle ne sait
// pas écrire et qui n'a pas de nom court 8.3 (volume sans 8.3) y deviendrait « ? ». On le sait avant de
// lancer : le refus dit quoi déplacer au lieu d'envoyer vers la place libre (B05-06). Toujours vide hors de
// Windows.
std::string unreachable_by_trtexec(const std::vector<fs::path>& paths) {
  for (const fs::path& path : paths) {
    if (!ansi_command_path(path)) return utf8_path(path);
  }
  return {};
}

// Le verrou du GPU (device_timing_cache), sans attendre s'il est libre ; sinon l'OSD dit
// pourquoi la construction ne démarre pas, et l'attente reste annulable.
std::expected<KeyLock, Refusal> lock_device(const fs::path& timing_cache, gpu::Progress& progress) {
  fs::path lock_file = timing_cache;
  lock_file += ".build-lock";
  auto held = KeyLock::acquire(lock_file, progress.stop, LockWait::TryOnly);
  if (held || held.error().code != RefusalCode::CacheBusy) return held;
  report(progress, 0.0F, "Waiting for another build on this GPU");
  return KeyLock::acquire(lock_file, progress.stop);
}

// Cette ligne d'erreur de trtexec parle-t-elle du timing cache ?
bool mentions_cache(std::string_view line) {
  const std::string lower = core::ascii_lower(line);
  return lower.find("timing cache") != std::string::npos || lower.find("timingcache") != std::string::npos ||
         lower.find("timing-cache") != std::string::npos;
}

// Un échec ou un plantage avec le cache se refait sans lui ; pas un délai (le refaire doublerait l'attente),
// pas un disque plein, pas une annulation.
bool retries_without_cache(RefusalCode code) {
  return code == RefusalCode::BuilderFailed || code == RefusalCode::BuilderCrashed;
}

// Le cache accusé est mis de côté (« .bad ») : il ne gêne plus, et reste pour qui voudra le regarder.
void set_aside_bad_cache(const fs::path& persistent, spdlog::logger& log) {
  fs::path bad = persistent;
  bad += ".bad";
  if (const std::error_code error = core::rename_retrying(persistent, bad)) {
    log.warn("timing cache fautif {} non mis de côté : {}", utf8_path(persistent.filename()),
             error.message());
  }
}

// trtexec réécrit son timing cache sur place, sans temporaire : tué pendant
// cette écriture, il laisserait un cache corrompu que chaque construction
// suivante refuserait. Il travaille donc sur une copie du dossier de travail,
// publiée par renommage après une construction réussie, sous le verrou du GPU.
// Le fork lui passait le cache persistant (aji_trt.cpp:876-889) ; la clé du
// moteur n'en dépend pas.
// Rend vrai quand la copie est faite.
bool stage_timing_cache(const fs::path& persistent, const fs::path& staged, spdlog::logger& log) {
  std::error_code error;
  if (!fs::exists(persistent, error)) return false;
  fs::copy_file(persistent, staged, error);
  if (!error) return true;
  log.warn("timing cache {} illisible ({}), construction sans lui", utf8_path(persistent.filename()),
           error.message());
  fs::remove(staged, error);
  return false;
}

void keep_timing_cache(const fs::path& staged, const fs::path& persistent, spdlog::logger& log) {
  std::error_code error;
  if (!fs::exists(staged, error)) return;
  if (auto kept = publish_file(staged, persistent); !kept) {
    log.warn("timing cache non gardé : {}", kept.error().detail);  // la construction suivante sera plus lente
  }
}

// Le rapport des couches publié à côté du moteur, et son résumé au journal : un reformatage hors
// des E/S est une fusion manquée, à corriger dans l'export ONNX (tools/trt/layer_report.py).
void keep_layer_info(const fs::path& staged, const BuildPlan& plan, std::string_view model,
                     spdlog::logger& log) {
  std::ifstream in(staged, std::ios::binary);
  if (!in) {
    log.warn("{} {} : trtexec n'a pas écrit de rapport des couches", model, plan.label);
    return;
  }
  const std::string json{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  in.close();
  const LayerCounts counts = layer_counts(json);
  if (auto kept = publish_file(staged, plan.layer_info); !kept) {
    log.warn("{} {} : rapport des couches non gardé : {}", model, plan.label, kept.error().detail);
    return;
  }
  log.info("{} {} : {} couches dont {} reformatages ; rapport {}", model, plan.label, counts.layers,
           counts.reformats, utf8_path(plan.layer_info.filename()));
}

// Le marqueur du premier plantage « sans plainte » : le cache n'est écarté que s'il revient (C05-07).
fs::path strike_file(const fs::path& timing_cache) {
  fs::path strike = timing_cache;
  strike += ".suspect";
  return strike;
}

// Premier plantage : le marqueur est posé et le cache gardé (faux) ; le deuxième de suite l'accuse (vrai).
bool second_strike(const fs::path& timing_cache) {
  std::error_code error;
  const fs::path strike = strike_file(timing_cache);
  if (fs::exists(strike, error)) {
    fs::remove(strike, error);
    return true;
  }
  std::ofstream(strike) << "plantage avec le timing cache, sans plainte\n";
  return false;
}

void clear_strike(const fs::path& timing_cache) {
  std::error_code error;
  fs::remove(strike_file(timing_cache), error);
}

// Seule la nouvelle voie Linux change les clés locales. L'empreinte attendue est disponible même sans
// constructeur installé, contrairement à celle relevée à l'ouverture.
std::string builder_namespace(const TrtexecConfig& config) {
  std::string result = config.raw_vendor ? "\nraw-vendor:" + config.prebuilt_builder_sha256 : "";
  if (config.certified_recipe == CertifiedRecipe::GmfssFusion115) result += "\ngmfss-fusion115-certified-v1";
  if (config.certified_recipe == CertifiedRecipe::Drba4k115) result += "\ndrba4k115-certified-v1";
  return result;
}

std::filesystem::path timing_cache_for(const TrtexecConfig& config, std::string_view suffix) {
  const std::string id =
      sha256_hex(config.runtime.token() + "\n" + config.device.token() + std::string(suffix)).substr(0, 16);
  return config.cache_dir / std::format("aji-timing-{}.cache", id);
}

}  // namespace

std::filesystem::path device_timing_cache(const TrtexecConfig& config) {
  return timing_cache_for(config, builder_namespace(config));
}

std::filesystem::path recipe_timing_cache(const TrtexecConfig& config) {
  if (!config.classic_prewarm) return device_timing_cache(config);
  return timing_cache_for(config, "\nDRBA4K classic 2" + builder_namespace(config));
}

std::expected<BuildPlan, Refusal> plan_build(const TrtexecConfig& config, const gpu::ModelSpec& model,
                                             const ModelSource& source, const gpu::ShapeSet& shapes) {
  if (config.raw_vendor && !is_sha256_hex(config.prebuilt_builder_sha256))
    return std::unexpected(
        Refusal{RefusalCode::FieldMissing, "empreinte du constructeur TensorRT brut absente"});
  auto recipe = recipe_for(model, source.summary);
  if (!recipe) return std::unexpected(recipe.error());
  if (config.classic_prewarm) {
    if (!config.prewarm_cache || source.summary.grid_samples == 0 ||
        !source.summary.external_locations.empty() || model.precision != gpu::TensorType::F16)
      return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "recette classique incompatible"});
    recipe = Recipe::Fp32Islands;
  }
  auto profile = profile_shapes(source.input, shapes);
  if (!profile) return std::unexpected(profile.error());
  BuildPlan plan;
  plan.settings = engine_settings(*recipe, source.input.name, *profile, source.twins);
  plan.label = shapes_label(shapes);
  plan.command = sanitize_trt11(plan.settings);
  if (config.classic_prewarm) {
    constexpr std::string_view kLevel = " --builderOptimizationLevel=3";
    plan.settings += kLevel;
    plan.command.kept += kLevel;
  }
  if (!model.tuned || config.classic_prewarm) {
    // Haché dans la clé : un moteur pavé ne sert pas à sa place. trtexec_arguments n'ajoute alors pas
    // kTilingOption.
    constexpr std::string_view kNoTiling = " --tilingOptimizationLevel=0";
    plan.settings += kNoTiling;
    plan.command.kept += kNoTiling;
  }
  if (config.hwc8_io || config.hwc8_output) {
    // Après le nettoyage, qui retire les --inputIOFormats des réglages du fork (typage faible) : trtexec 11.3
    // prend « hwc8 » seul, le type restant celui du graphe fortement typé.
    constexpr std::string_view kHwc8 = " --inputIOFormats=hwc8 --outputIOFormats=hwc8";
    const std::string_view format = config.hwc8_io ? kHwc8 : " --inputIOFormats=chw --outputIOFormats=hwc8";
    plan.settings += format;
    plan.command.kept += format;
  }
  // Les plans compacts v1 n'avaient pas de garde de tactiques et de sortie numérique. Ne jamais les
  // reprendre sous la nouvelle recette, même si leur reçu local est valide. Les autres clés restent.
  const std::string environment = command_line_version() +
                                  (config.classic_prewarm ? "+drba4k-certified-v2" : "") +
                                  builder_namespace(config);
  const EngineIdentity identity{.content = source.content_key,
                                .settings = plan.settings,
                                .runtime = config.runtime.token(),
                                .device = config.device.token(),
                                .build_environment = environment};
  auto name = engine_name(identity);
  if (!name) return std::unexpected(name.error());
  plan.engine_file = std::move(*name);
  // Une identité portable incomplète ne gêne jamais le cache historique ou la construction locale.
  if (config.runtime.cuda_runtime > 0 && config.runtime.headers_build > 0) {
    if (auto portable = prebuilt_engine_name(identity, config.device, prebuilt_platform(),
                                             config.prebuilt_builder_sha256, config.prebuilt_runtime_build))
      plan.prebuilt_file = std::move(*portable);
  }
  plan.engine = config.cache_dir / plan.engine_file;
  plan.log_file = plan.engine;
  plan.log_file += ".build.log";
  plan.layer_info = layer_info_for(plan.engine);
  return plan;
}

TrtexecBuilder::TrtexecBuilder(TrtexecConfig config, EngineCheck check, EngineCheck import_check)
    : config_(std::move(config)),
      check_(std::move(check)),
      import_check_(std::move(import_check)),
      log_(make_logger()) {}

namespace {

// Vrai : un plan signé compatible a été copié et validé ; faux : la construction locale peut prendre la
// suite. Un refus fatal ou en cache seul ne doit jamais provoquer une construction.
std::expected<bool, Refusal> import_prebuilt(const TrtexecConfig& config, const EngineCheck& check,
                                             const BuildPlan& plan, const gpu::ModelSpec& model,
                                             const ModelSource& source, const fs::path& output,
                                             gpu::Progress& progress, spdlog::logger& log) {
  // La vérification historique de construction locale ne suffit pas à valider un plan importé.
  // En particulier, les sous-moteurs fusionnés ne doivent pas publier un plan de forme inconnue.
  if (!check || !config.prebuilt_plans || plan.prebuilt_file.empty()) return false;
  for (const auto& prebuilt : *config.prebuilt_plans) {
    if (prebuilt.name != plan.prebuilt_file) continue;
    auto imported = [&]() -> std::expected<void, Refusal> {
      if (auto copied = copy_prebuilt_plan(prebuilt, output, progress.stop); !copied) return copied;
      if (auto loaded = check(output); !loaded) return loaded;
      auto after = read_model(model, config.input_name);
      if (!after) return std::unexpected(after.error());
      if (after->content_key != source.content_key)
        return refuse(RefusalCode::ModelMismatch, "modèle modifié pendant l'import du plan");
      return {};
    }();
    if (imported) {
      log.info("{} {} : plan préconstruit {} validé", model.id, plan.label, prebuilt.name);
      report(progress, 1.0F, "Done");
      return true;
    }
    log.warn("{} {} : plan préconstruit refusé : {}", model.id, plan.label, imported.error().detail);
    if (config.cache_only || imported.error().code == RefusalCode::Cancelled ||
        imported.error().code == RefusalCode::DeviceLost)
      return std::unexpected(std::move(imported.error()));
    std::error_code error;
    fs::remove(output, error);
    if (error) return std::unexpected(io_refusal("retrait du plan préconstruit refusé", output, error));
    break;  // le manifeste refuse les doublons ; le constructeur est le seul autre candidat
  }
  return false;
}

}  // namespace

std::expected<gpu::Artifact, Refusal> TrtexecBuilder::build(const gpu::ModelSpec& model,
                                                            const gpu::ShapeSet& shapes,
                                                            gpu::Progress& progress) const {
  const bool certified = config_.certified_recipe != CertifiedRecipe::None;
  if (certified && !import_check_)
    return refuse(RefusalCode::FieldMissing, "recette certifiée : garde d'import absente");
  if (config_.runtime.major < 11) {
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange,
                                   "TensorRT " + config_.runtime.token() + " : trtexec 11 ou plus attendu"});
  }
  auto source = read_model(model, config_.input_name);
  if (!source) return std::unexpected(source.error());
  auto plan = plan_build(config_, model, *source, shapes);
  if (!plan) return std::unexpected(plan.error());
  for (const std::string& flag : plan->command.removed) {
    log_->info("{} : « {} » retiré de la ligne de commande (TensorRT 11)", model.id, flag);
  }

  report(progress, 0.0F, "Preparing");
  // Le détenteur de la clé attend le GPU (kMaxLockWait au plus) puis lance trtexec : un nouvel essai
  // sans timing cache et éventuellement une sérialisation chaude. Une minute de plus pour la vérification
  // et la publication (A05-02, B05-07).
  const CacheEntry entry{
      .destination = plan->engine,
      .max_wait = std::chrono::duration_cast<std::chrono::milliseconds>(
          kMaxLockWait + config_.maximum_build_attempts() * config_.timeout + std::chrono::minutes(1)),
      .on_wait = [&progress] { report(progress, 0.0F, "Waiting for another build of this engine"); },
      .require_digest = config_.classic_prewarm || certified};
  bool built_locally = false;
  auto produced = produce_once(
      entry,
      [&](const fs::path& output) -> std::expected<void, Refusal> {
        // Le cache local prime : ce producteur n'est appelé que si sa clé locale n'est pas réutilisable.
        auto imported =
            import_prebuilt(config_, import_check_, *plan, model, *source, output, progress, *log_);
        if (!imported) return std::unexpected(std::move(imported.error()));
        if (*imported) return {};
        // La désérialisation d'un plan déjà présent n'a pas besoin du constructeur. En revanche une
        // absence ou une empreinte de plan invalide ne doit jamais lancer un constructeur interdit.
        if (config_.cache_only)
          return std::unexpected(
              Refusal{RefusalCode::FieldMissing,
                      "plan TensorRT absent ou invalide ; construction locale désactivée"});
        if (config_.trtexec.empty())
          return std::unexpected(Refusal{RefusalCode::FieldMissing,
                                         "plan TensorRT indisponible ; trtexec absent du dossier du moteur, "
                                         "ou d'empreinte inattendue"});
        auto built = run(*plan, model, *source, output, progress);
        built_locally = built.has_value();
        return built;
      },
      progress.stop);
  if (!produced) {
    log_->warn("{} {} : {} ({})", model.id, plan->label, produced.error().detail,
               name(produced.error().code));
    return std::unexpected(produced.error());
  }
  if (*produced == Production::Reused) {
    if (certified) {
      if (auto checked = import_check_(plan->engine); !checked)
        return std::unexpected(std::move(checked.error()));
    }
    log_->info("{} {} : moteur en cache {}", model.id, plan->label, plan->engine_file);
    report(progress, 1.0F, "Engine in cache");
  }
  // Sous le nom réellement publié et seulement après une construction neuve avec le trtexec prévu par le
  // module. Le fabricant peut reprendre cette association après qualification (jamais signer un simple
  // cache).
  if (built_locally && import_check_ && !plan->prebuilt_file.empty() &&
      config_.trtexec_sha256 == config_.prebuilt_builder_sha256)
    log_->info("plan portable : {} = {}", plan->prebuilt_file, utf8_path(plan->engine));
  return gpu::Artifact{
      .cache_key = plan->engine_file, .path = plan->engine, .reused = *produced == Production::Reused};
}

namespace {

// trtexec changé depuis l'ouverture du moteur : son empreinte n'est plus celle qu'on a vérifiée.
std::optional<Refusal> trtexec_replaced(const TrtexecConfig& config) {
  const auto& expected = config.raw_vendor ? config.prebuilt_builder_sha256 : config.trtexec_sha256;
  if (expected.empty() && !config.raw_vendor) return std::nullopt;
  const auto now = config.raw_vendor ? sha256_file(config.trtexec) : sha256_file_known(config.trtexec);
  if (now && *now == expected && (config.trtexec_sha256.empty() || *now == config.trtexec_sha256))
    return std::nullopt;
  return Refusal{
      RefusalCode::FieldMissing,
      "trtexec remplacé depuis l'ouverture du moteur : réinstallez le moteur TensorRT, puis rouvrez "
      "la vidéo"};
}

std::expected<std::vector<std::string>, Refusal> builder_environment(const TrtexecConfig& config) {
  if (!config.raw_vendor) return std::vector<std::string>{};
  const std::string runtime_dir = utf8_path(config.raw_runtime_dir);
  std::error_code error;
  // Le chargeur Linux interprète ces séparateurs et jetons ; refuser plutôt que chercher ailleurs.
  if (!config.raw_runtime_dir.is_absolute() || runtime_dir.find_first_of(":;$") != std::string::npos ||
      !fs::is_directory(config.raw_runtime_dir, error))
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, "dossier du runtime TensorRT brut invalide"});
  return std::vector<std::string>{"LD_LIBRARY_PATH=" + runtime_dir};
}

// C37-01 : un moteur construit sur une autre carte que celle du rendu serait refusé au chargement, et son
// cache de temps prendrait les tactiques de l'autre carte. trtexec nomme la sienne ; elle doit être la bonne.
std::optional<Refusal> wrong_device(const std::optional<std::string>& selected, const std::string& wanted) {
  if (!selected || wanted.empty() || *selected == wanted) return std::nullopt;
  return Refusal{
      RefusalCode::DeviceMismatch,
      std::format("trtexec a construit sur {} au lieu de la carte du rendu, {}", *selected, wanted)};
}

// Ce qu'une ligne de trtexec met à jour pendant un essai de construction.
struct TrtexecLineState {
  std::ofstream& log_file;
  TrtexecProgress& parsed;
  std::optional<std::string>& selected;  // la carte où trtexec dit construire
  bool& cache_complaint;                 // une ligne d'erreur qui parle du cache (B05-03)
  std::string& reported_version;         // « v110300 » de la ligne RUNNING (C05-10)
  gpu::Progress& progress;
};

void read_trtexec_line(std::string_view line, const TrtexecLineState& state) {
  state.log_file << line << '\n';
  if (!state.selected) state.selected = trtexec_selected_device(line);
  if (line.find("[E]") != std::string_view::npos && mentions_cache(line)) state.cache_complaint = true;
  if (auto step = state.parsed.feed(line)) report(state.progress, step->fraction, step->stage);
  if (state.reported_version.empty()) state.reported_version = TrtexecProgress::reported_version(line);
}

// Un chemin que trtexec ne sait pas lire sous Windows (hors de la page ANSI, sans nom court) : le refus qui
// le dit ; rien sinon.
std::optional<Refusal> unreachable_refusal(const std::vector<fs::path>& paths) {
  const std::string bad = unreachable_by_trtexec(paths);
  if (bad.empty()) return std::nullopt;
  return Refusal{RefusalCode::CacheIo,
                 "trtexec ne sait pas lire ce chemin (nom hors de la page ANSI de Windows, pas de nom court "
                 "8.3 sur ce "
                 "volume) : " +
                     bad +
                     ". Placez les modèles et le dossier des moteurs dans un chemin en lettres latines, "
                     "ou activez « Utiliser Unicode UTF-8 » dans les paramètres régionaux de Windows."};
}

// Le TensorRT que trtexec dit avoir chargé (« v110300 » de sa ligne RUNNING), s'il n'est pas celui du
// lecteur.
std::optional<Refusal> runtime_mismatch(const std::string& reported_version, const TrtRuntime& runtime,
                                        const fs::path& log_file) {
  if (reported_version.empty()) return std::nullopt;
  int number = 0;
  const auto digits = std::string_view(reported_version).substr(1);
  if (std::from_chars(digits.data(), digits.data() + digits.size(), number).ec != std::errc{})
    return std::nullopt;
  const TrtRuntime seen = decode_infer_lib_version(number);
  if (seen.major == runtime.major && seen.minor == runtime.minor && seen.patch == runtime.patch)
    return std::nullopt;
  return Refusal{RefusalCode::BuilderFailed,
                 std::format("trtexec a chargé TensorRT {}.{}.{} au lieu de {}.{}.{} du lecteur : une autre "
                             "bibliothèque passe devant celle du moteur installé (LD_LIBRARY_PATH, PATH) ; "
                             "journal : {}",
                             seen.major, seen.minor, seen.patch, runtime.major, runtime.minor, runtime.patch,
                             utf8_path(log_file))};
}

// Après une construction réussie : le moteur est écrit, et le modèle n'a pas changé depuis son hachage.
std::optional<Refusal> built_mismatch(const fs::path& output, const gpu::ModelSpec& model,
                                      const ModelSource& source, const std::string& input_name,
                                      const fs::path& log_file, bool engine_expected = true) {
  if (engine_expected && !is_published(output))
    return Refusal{RefusalCode::BuilderFailed,
                   "trtexec a réussi sans écrire de moteur ; journal : " + utf8_path(log_file)};
  auto after = read_model(model, input_name);
  if (!after) return after.error();
  if (after->content_key != source.content_key)
    return Refusal{RefusalCode::ModelMismatch,
                   utf8_path(model.onnx_path) + " a changé pendant la construction"};
  return std::nullopt;
}

// Un plan anormalement grand et presque entièrement nul ressemble au gonflement du plan à cache froid.
// N'inspecter que quelques blocs régulièrement espacés : la garde n'ajoute pas une relecture de plusieurs
// Gio.
bool disproportionate_zero_plan(const fs::path& path, const gpu::ModelSpec& model,
                                const ModelSource& source) {
  std::error_code error;
  const auto size = fs::file_size(path, error);
  constexpr std::uintmax_t kLargePlan = std::uintmax_t{512} << 20U;
  if (error || size < kLargePlan) return false;
  std::uintmax_t source_bytes = source.graph.size();
  for (const auto& location : source.summary.external_locations) {
    const auto bytes = fs::file_size(model.onnx_path.parent_path() / path_from_utf8(location), error);
    if (error || bytes > std::numeric_limits<std::uintmax_t>::max() - source_bytes) return false;
    source_bytes += bytes;
  }
  if (size / 4 <= source_bytes) return false;
  std::ifstream file(path, std::ios::binary);
  if (!file) return false;
  constexpr std::size_t kSamples = 16, kBytes = std::size_t{64} * 1024U;
  std::array<char, kBytes> block{};
  std::size_t zeros = 0;
  for (std::size_t i = 0; i < kSamples; ++i) {
    const auto offset = (size - kBytes) / (kSamples + 1) * (i + 1);
    file.seekg(static_cast<std::streamoff>(offset));
    if (!file.read(block.data(), static_cast<std::streamsize>(block.size()))) return false;
    zeros += static_cast<std::size_t>(std::ranges::count(block, '\0'));
  }
  return zeros * 100 >= kSamples * kBytes * 90;
}

std::optional<std::string> layer_report(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  return text.empty() ? std::nullopt : std::make_optional(std::move(text));
}

struct AttemptState {
  bool cache_complaint = false;
  std::string reported_version;
  bool in_process_used = false;  // une passe au moins a tourné dans le processus
  bool trtexec_only = false;     // repli : les passes suivantes passent par trtexec
};

// Le refus de check_warm_plan quand le plan final n'a pas les tactiques du préchauffage.
constexpr std::string_view kWarmDrift = "TensorRT : tactiques ou formats modifiés après préchauffage";

std::expected<void, Refusal> run_attempt(const ProcessSpec& spec, const BuildPlan& plan,
                                         const TrtexecConfig& config, gpu::Progress& progress,
                                         spdlog::logger& log, AttemptState& state, std::ios::openmode mode,
                                         bool final_pass) {
  // Même un nouvel essai après un cache fautif ne doit jamais lancer un constructeur remplacé.
  if (auto replaced = trtexec_replaced(config)) return std::unexpected(std::move(*replaced));
  std::ofstream log_file(plan.log_file, mode);
  state.reported_version.clear();  // chaque processus doit annoncer son propre runtime
  TrtexecProgress parsed;
  std::optional<std::string> selected;  // la carte où trtexec dit construire
  gpu::Progress phase{.report =
                          [&](float fraction, const std::string& stage) {
                            const float mapped = !config.prewarm_cache ? fraction
                                                 : final_pass          ? 0.85F + 0.15F * fraction
                                                                       : 0.85F * fraction;
                            report(progress, mapped, stage);
                          },
                      .stop = progress.stop};
  if (config.prewarm_cache)
    log_file << (final_pass ? "[kirari] sérialisation à cache chaud\n"
                            : "[kirari] préchauffage sans écrire de moteur\n");
  // Le constructeur dans le processus ne suit pas toutes les options de trtexec (formats d'E/S HWC8 des blocs
  // du RIFE fusionné, par exemple) : une ligne qu'il ne lit pas entière repasse par trtexec, comme avant lui.
  const bool in_process = !state.trtexec_only && config.in_process && !config.raw_vendor &&
                          config.certified_recipe == CertifiedRecipe::None &&
                          parse_trt_build_args(spec.args).has_value();
  state.in_process_used = state.in_process_used || in_process;
  const auto run = in_process ? config.in_process : InProcessRun(run_process);
  auto exit = run(
      spec,
      [&](std::string_view line) {
        read_trtexec_line(line, {.log_file = log_file,
                                 .parsed = parsed,
                                 .selected = selected,
                                 .cache_complaint = state.cache_complaint,
                                 .reported_version = state.reported_version,
                                 .progress = phase});
      },
      progress.stop);
  if (!exit) {
    log_file << "[kirari] " << exit.error().detail << '\n';
    return std::unexpected(exit.error());
  }
  log_file << "[kirari] trtexec : " << describe(*exit) << '\n';
  log_file.flush();
  if (!log_file)
    log.warn("journal {} illisible ou incomplet (droits ou disque plein, voir la place libre)",
             utf8_path(plan.log_file.filename()));
  if (auto wrong = wrong_device(selected, config.device.name)) {
    log_file << "[kirari] " << wrong->detail << '\n';
    return std::unexpected(std::move(*wrong));
  }
  auto verdict = judge(*exit, parsed, plan, config.timeout);
  if (!verdict) log_file << "[kirari] " << verdict.error().detail << '\n';
  return verdict;
}

std::expected<void, Refusal> check_warm_plan(const fs::path& output, const fs::path& prewarm_layers,
                                             const fs::path& staged_layers, const gpu::ModelSpec& model,
                                             const ModelSource& source, const BuildPlan& plan,
                                             spdlog::logger& log, bool classic) {
  const auto first = layer_report(prewarm_layers), second = layer_report(staged_layers);
  if (classic) {
    std::error_code error;
    const auto size = fs::file_size(output, error);
    if (!first || !second || error || size > 24'000'000 || layer_counts(*first).layers == 0)
      return std::unexpected(
          Refusal{RefusalCode::BuilderFailed, "TensorRT : plan classique non qualifiable"});
  }
  if (first && second && *first != *second)
    return std::unexpected(Refusal{RefusalCode::BuilderFailed, std::string(kWarmDrift)});
  if (!first || !second) log.warn("{} {} : rapport de préchauffage incomplet", model.id, plan.label);
  if (disproportionate_zero_plan(output, model, source))
    return std::unexpected(
        Refusal{RefusalCode::BuilderFailed, "TensorRT : plan disproportionné malgré le timing cache chaud"});
  return {};
}

std::expected<void, Refusal> serialize_warm(const ProcessSpec& spec, const BuildPlan& plan,
                                            const TrtexecConfig& config, const gpu::ModelSpec& model,
                                            const ModelSource& source, const fs::path& output,
                                            const fs::path& staged_cache, const fs::path& prewarm_layers,
                                            const fs::path& staged_layers, gpu::Progress& progress,
                                            spdlog::logger& log, AttemptState& state) {
  if (progress.stop.stop_requested())
    return std::unexpected(Refusal{RefusalCode::Cancelled, "construction annulée après préchauffage"});
  if (!is_published(staged_cache))
    return std::unexpected(Refusal{RefusalCode::BuilderFailed, "préchauffage TensorRT sans timing cache"});
  report(progress, 0.85F, "Preparing");
  if (progress.stop.stop_requested())
    return std::unexpected(Refusal{RefusalCode::Cancelled, "construction annulée après préchauffage"});
  auto built = run_attempt(spec, plan, config, progress, log, state, std::ios::app, true);
  if (!built) return built;  // ne jamais relancer la sérialisation sans cache
  if (auto other = runtime_mismatch(state.reported_version, config.runtime, plan.log_file))
    return std::unexpected(std::move(*other));
  if (auto changed = built_mismatch(output, model, source, config.input_name, plan.log_file))
    return std::unexpected(std::move(*changed));
  return check_warm_plan(output, prewarm_layers, staged_layers, model, source, plan, log,
                         config.classic_prewarm);
}

// Le constructeur dans le processus peut finir sur d'autres tactiques que son préchauffage (ArtCNN et le RIFE
// entier sur RTX 4070 Ti, TensorRT 11.5) : la construction, préchauffage compris, se refait alors par
// trtexec, qui garde les mêmes d'une passe à l'autre, comme avant le constructeur dans le processus.
std::expected<void, Refusal> serialize_warm_or_trtexec(
    const ProcessSpec& spec, const BuildPlan& plan, const TrtexecConfig& config, const gpu::ModelSpec& model,
    const ModelSource& source, const fs::path& output, const fs::path& staged_cache,
    const fs::path& prewarm_layers, const fs::path& staged_layers, gpu::Progress& progress,
    spdlog::logger& log, AttemptState& state, const std::function<std::expected<void, Refusal>()>& rewarm) {
  const auto serialize = [&] {
    return serialize_warm(spec, plan, config, model, source, output, staged_cache, prewarm_layers,
                          staged_layers, progress, log, state);
  };
  auto warm = serialize();
  if (warm || warm.error().detail != kWarmDrift || !state.in_process_used || state.trtexec_only) return warm;
  log.warn(
      "{} {} : tactiques changées après préchauffage dans le processus, nouvelle construction par trtexec",
      model.id, plan.label);
  state.trtexec_only = true;
  if (auto again = rewarm(); !again) return again;
  return serialize();
}

// Après validation du moteur seulement : garder la nouvelle copie, ou préserver le cache historique.
void finish_timing_cache(const fs::path& timing_cache, const fs::path& staged_cache, bool cached,
                         bool cache_suspect, bool replace_cache, std::string_view model,
                         const BuildPlan& plan, spdlog::logger& log) {
  if (cached && !cache_suspect && replace_cache) clear_strike(timing_cache);
  if (replace_cache) {
    if (cache_suspect) set_aside_bad_cache(timing_cache, log);
    keep_timing_cache(staged_cache, timing_cache, log);
  } else {
    log.info("{} {} : l'échec avec le timing cache venait d'ailleurs (aucune mention du cache) : cache gardé",
             model, plan.label);
  }
}

}  // namespace

std::expected<void, Refusal> TrtexecBuilder::run(const BuildPlan& plan, const gpu::ModelSpec& model,
                                                 const ModelSource& source, const fs::path& output,
                                                 gpu::Progress& progress) const {
  const fs::path timing_cache = recipe_timing_cache(config_);
  // Le verrou n'a volontairement aucun espace de noms de constructeur : anciens et nouveaux builds
  // chronomètrent sur le même GPU, jamais en concurrence.
  auto device = lock_device(timing_cache_for(config_, ""), progress);
  if (!device) return std::unexpected(std::move(device.error()));
  const auto extra_env = builder_environment(config_);
  if (!extra_env) return std::unexpected(extra_env.error());
  const fs::path staged_cache = output.parent_path() / "timing.cache";
  const fs::path staged_layers = output.parent_path() / "layers.json";
  const fs::path prewarm_layers = output.parent_path() / "prewarm.layers.json";
  if (auto unreachable =
          unreachable_refusal({model.onnx_path, output, staged_layers, staged_cache, prewarm_layers}))
    return std::unexpected(std::move(*unreachable));
  const bool cached = stage_timing_cache(timing_cache, staged_cache, *log_);
  // Un cache persistant qu'on n'a pas pu copier (fichier tenu par un antivirus) n'est pas remplacé par celui
  // de cette seule construction : il garde les mesures de tous les modèles et de toutes les tailles (C05-07).
  const bool persistent_exists = [&] {
    std::error_code error;
    return fs::exists(timing_cache, error);
  }();
  const ProcessSpec spec{
      .program = config_.trtexec,
      .args = trtexec_arguments({.onnx = model.onnx_path,
                                 .engine = output,
                                 .timing_cache = staged_cache,
                                 .layer_info = staged_layers},
                                plan.command.kept, config_.cuda_device),
      .timeout = config_.timeout,
      .extra_env = *extra_env,
      .max_file_bytes = config_.classic_prewarm ? (std::uint64_t{64} << 20U) : 0,
  };
  const ProcessSpec prewarm_spec{
      .program = config_.trtexec,
      .args = trtexec_arguments(
          {.onnx = model.onnx_path, .engine = {}, .timing_cache = staged_cache, .layer_info = prewarm_layers},
          plan.command.kept, config_.cuda_device),
      .timeout = config_.timeout,
      .extra_env = *extra_env,
      .max_file_bytes = config_.classic_prewarm ? (std::uint64_t{64} << 20U) : 0,
  };
  const bool prewarm = config_.prewarm_cache;
  const ProcessSpec& first_spec = prewarm ? prewarm_spec : spec;
  log_->info("{} {} : construction de {}", model.id, plan.label, plan.engine_file);
  AttemptState state;
  const auto attempt = [&](const ProcessSpec& attempt_spec, std::ios::openmode mode,
                           bool final_pass) -> std::expected<void, Refusal> {
    return run_attempt(attempt_spec, plan, config_, progress, *log_, state, mode, final_pass);
  };
  auto built = attempt(first_spec, std::ios::trunc, false);
  // Le timing cache persistant n'est remplacé qu'après une réussite : s'il fait échouer ou planter trtexec
  // (abîmé, écrit par un autre build), chaque construction sur ce GPU échouerait. Un échec ou un plantage
  // avec lui se refait une fois sans lui, sur les deux systèmes (sous Windows un abort() sort en code 3, sous
  // Linux c'est un signal : B05-02). Le cache neuf ne remplace l'ancien que si l'on a de quoi croire l'ancien
  // fautif (B05-03).
  bool replace_cache = cached || !persistent_exists;
  bool cache_suspect = false;
  if (!built && cached && retries_without_cache(built.error().code)) {
    const RefusalCode first = built.error().code;
    // Une plainte qui nomme le cache l'accuse tout de suite ; un plantage seul peut venir du pilote, d'un TDR
    // ou de la mémoire : le cache n'est écarté qu'au deuxième plantage de suite (C05-07).
    cache_suspect =
        state.cache_complaint || (first == RefusalCode::BuilderCrashed && second_strike(timing_cache));
    log_->warn("{} {} : trtexec a échoué avec le timing cache {} ({}), nouvel essai sans lui", model.id,
               plan.label, utf8_path(timing_cache.filename()), name(first));
    std::error_code removed;
    fs::remove(staged_cache, removed);
    // Ne jamais utiliser le rapport laissé par le préchauffage en échec comme témoin du nouvel essai.
    if (prewarm) {
      if (!removed) fs::remove(prewarm_layers, removed);
      if (removed)
        return std::unexpected(
            Refusal{RefusalCode::FileUnwritable, "TensorRT : impossible de nettoyer le préchauffage échoué"});
    }
    report(progress, 0.0F, "Preparing");
    built = attempt(first_spec, std::ios::app, false);
    // Réussite sans le cache : un plantage ou une plainte sur le cache l'accuse ; un échec d'une autre sorte
    // (mémoire du GPU, pilote) est passager, et l'ancien cache, riche de toutes les mesures, reste.
    replace_cache = cache_suspect;
  }
  if (!built) return built;
  // trtexec peut charger un autre libnvinfer que le lecteur (LD_LIBRARY_PATH d'un autre outil CUDA, TensorRT
  // du système) : son plan serait refusé au chargement, à chaque ouverture, sans dire pourquoi (C05-10).
  if (auto other = runtime_mismatch(state.reported_version, config_.runtime, plan.log_file))
    return std::unexpected(std::move(*other));
  if (auto changed = built_mismatch(output, model, source, config_.input_name, plan.log_file, !prewarm))
    return std::unexpected(std::move(*changed));
  if (prewarm) {
    if (auto warm = serialize_warm_or_trtexec(spec, plan, config_, model, source, output, staged_cache,
                                              prewarm_layers, staged_layers, progress, *log_, state,
                                              [&] { return attempt(first_spec, std::ios::app, false); });
        !warm)
      return warm;
  }
  const auto& guard = config_.certified_recipe == CertifiedRecipe::None ? check_ : import_check_;
  if (guard) {
    if (auto usable = guard(output); !usable) return usable;
  }
  finish_timing_cache(timing_cache, staged_cache, cached, cache_suspect, replace_cache, model.id, plan,
                      *log_);
  keep_layer_info(staged_layers, plan, model.id, *log_);
  return {};
}

}  // namespace kirari::prepare
