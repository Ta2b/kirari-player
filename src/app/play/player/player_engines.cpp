// Les moteurs d'une lecture : le contrat est dans player_engines.h ; ici, l'attente d'une construction avec
// la fenêtre vivante, le chargement et ses replis, et la préparation de SPAN FP8, RIFE fusionné et
// DistilDRBA.
#include "app/play/player/player_engines.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <format>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_timer.h>

#include "app/play/engines/derived_model.h"
#include "app/play/engines/engine_build.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_setup.h"
#include "app/play/player/crash_dump.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/session/input.h"
#include "app/play/session/loop_wait.h"
#include "app/play/session/resume.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/build_history.h"
#include "app/play/ui/build_progress.h"
#include "app/play/ui/chain_notices.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/home_screen.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/fused_choice.h"
#include "chain/plan/hdr_output.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "gpu/gmfss_trials.h"
#include "gpu/rife_trials.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/rife.h"
#include "prepare/cache.h"
#include "prepare/drba_split.h"
#include "prepare/identity.h"
#include "prepare/rife_split.h"
#include "prepare/sha256.h"
#include "prepare/utf8.h"

namespace kirari::app::play {

// --- Attente d'une construction ---

namespace {

// Une perte de précision mesurée à ce PSNR ou plus contre le calcul en float ne se voit pas : moins d'un
// demi-pas d'un code 8 bits en moyenne.
constexpr double kInvisibleLossDb = 60.0;

// Une construction plus courte ne montre rien : un moteur du cache revient tout de suite.
constexpr std::int64_t kQuietBuildUs = 250'000;
// Pendant une construction, la superposition est redessinée 10 fois par seconde au plus : le GPU
// sert à mesurer les tactiques.
constexpr std::int32_t kBuildFrameMs = 100;

// Une vidéo glissée pendant une préparation : gardée pour la lecture, qui passe à elle (A08-08). Vrai si c'en
// est une ; des sous-titres ou autre chose sont écartés au journal, la chaîne n'est pas encore ouverte.
bool keep_drop(const SDL_Event& event, std::optional<std::filesystem::path>& dropped_video,
               const std::filesystem::path& current) {
  const std::optional<Dropped> drop = dropped(event);
  if (!drop) return false;
  // La vidéo déjà en préparation (un second double-clic impatient) : rien à changer, la construction
  // en cours, minutes de travail, ne doit pas être détruite pour recommencer sur le même fichier.
  if (drop->kind == DropKind::Video && same_video_file(drop->path, current)) {
    log_channel("app")->info("vidéo glissée déjà en préparation, ignorée : {}",
                             prepare::utf8_path(drop->path.filename()));
    return false;
  }
  if (drop->kind != DropKind::Video) {
    log_channel("app")->info("fichier glissé pendant une construction, écarté : {}",
                             prepare::utf8_path(drop->path.filename()));
    return false;
  }
  log_channel("app")->info("vidéo glissée pendant une construction : {}",
                           prepare::utf8_path(drop->path.filename()));
  dropped_video = drop->path;
  return true;
}

// Une préparation plus courte n'est pas mesurée : un moteur repris tel quel, dont la durée ne dirait rien
// de la prochaine construction.
constexpr double kMeasuredBuildS = 3.0;

// Le titre de l'écran de préparation, avec un décompte (BuildProgress::remaining_seconds) : il se corrige
// sur la vitesse observée quand TensorRT dit ses étapes. Décompte épuisé : « finalisation » si les étapes
// avancent encore, sinon le temps écoulé plutôt qu'un chiffre inventé.
i18n::Translated preparation_text(const EngineLabel& engine, const BuildProgress& progress,
                                  std::int64_t now) {
  const auto clock = [](std::int64_t s) { return format_clock(s * 1'000'000, 0); };
  const std::int64_t left = shown_remaining_seconds(progress.remaining_seconds(now));
  if (left <= 0 && progress.stepped())
    return i18n::ui_tr_format("Preparing engine {} · finishing", engine.name);
  if (left <= 0)
    return i18n::ui_tr_format("Preparing engine {} · taking longer than usual, {} elapsed", engine.name,
                              clock(static_cast<std::int64_t>(progress.elapsed_seconds(now))));
  if (!engine.expected_known)
    return i18n::ui_tr_format("Preparing engine {} · first time, about {} left", engine.name, clock(left));
  return i18n::ui_tr_format("Preparing engine {} · about {} left", engine.name, clock(left));
}

// Une étape après d'autres : son numéro devant, pour qu'une deuxième barre ne paraisse pas recommencer.
i18n::Translated preparation_label(const EngineLabel& engine, const BuildProgress& progress, std::int64_t now,
                                   std::size_t step) {
  const i18n::Translated text = preparation_text(engine, progress, now);
  return step > 1 ? i18n::ui_tr_format("Step {} · {}", step, text.str()) : text;
}

// Les préparations finies de cette ouverture, sur une ligne : « Ready: SPAN 0:42 · TemporalFix 0:10 ».
std::string prepared_line(const std::vector<PreparedStep>& done) {
  if (done.empty()) return {};
  std::string names;
  for (const PreparedStep& step : done) {
    if (!names.empty()) names += " · ";
    names += step.name + " " + format_clock(static_cast<std::int64_t>(step.seconds * 1e6), 0);
  }
  return i18n::tr_format("Ready: {}", names);
}

// Tours d'attente de main pendant la construction d'un moteur : la fenêtre reste vivante et la
// superposition montre la préparation. Rien si l'utilisateur ferme la fenêtre ou quitte (q) ; Tab
// montre les détails (details, repris ensuite par les statistiques de la lecture).
std::expected<std::optional<gpu::Artifact>, Refusal> wait_engine(
    EngineBuild& build, PlaceboScreen& screen, PlayerUi& ui, const EngineLabel& engine, bool& details,
    SnapshotPlan& snapshot, std::optional<std::filesystem::path>& dropped_video,
    const std::filesystem::path& current, LoadingChange& loading, std::optional<double>& built_s,
    const std::vector<PreparedStep>& done) {
  const core::KeyMap& keys = configured_keys();
  const std::int64_t started = host_now_us();
  BuildProgress progress(engine.expected_s, started);
  const AwakeWhile awake;  // une construction dure des minutes sans touche
  std::vector<Input> actions;
  bool watch_now = false;
  bool open_settings = false;  // le bouton « Paramètres » de l'écran de préparation
  bool show_failed = false;    // une ligne de journal, pas une toutes les 100 ms
  bool from_cache = false;     // repris du cache : rien à mesurer pour la prochaine fois
  while (true) {
    if (std::exchange(open_settings, false)) actions.emplace_back(ToggleSettings{});
    if (watch_now) {
      log_channel("app")->info("construction de {} annulée : la vidéo part sans ce moteur", engine.name);
      return std::unexpected(Refusal{.code = RefusalCode::Cancelled,
                                     .detail = i18n::tr("engine build cancelled"),
                                     .key = std::string(kWatchNowKey)});
    }
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (keep_drop(event, dropped_video, current)) return std::unexpected(dropped_video_refusal());
      if (ui.handle(event, host_now_us(), actions)) continue;
      if (auto input = input_of(event, keys)) actions.push_back(*input);
    }
    take_loading_inputs(ui, actions, loading);
    if (loading.stops()) return std::unexpected(settings_changed_refusal());
    for (const Input& input : actions) {
      if (const auto* command = std::get_if<Command>(&input)) {
        if (std::holds_alternative<cmd::Quit>(*command)) return std::nullopt;
        if (std::holds_alternative<cmd::ToggleOsd>(*command)) details = !details;
      } else if (std::holds_alternative<ToggleFullscreen>(input)) {
        screen.set_fullscreen(!screen.fullscreen());
      } else if (std::holds_alternative<LeaveFullscreen>(input)) {
        screen.set_fullscreen(false);
      }
    }
    actions.clear();
    if (auto result = build.result()) {
      if (!*result) return std::unexpected(std::move(result->error()));
      const double took = progress.elapsed_seconds(host_now_us());
      log_channel("app")->info("moteur {} prêt en {:.1f} s (construction prévue {:.0f} s)", engine.name, took,
                               engine.expected_s);
      if (!from_cache && took >= kMeasuredBuildS) built_s = took;
      return std::optional(std::move(**result));
    }
    const EngineBuild::Status status = build.status();
    from_cache = from_cache || status.stage == "Engine in cache";
    progress.marker(status.fraction, status.stage);
    const std::int64_t now = host_now_us();
    if (now - started >= kQuietBuildUs) {
      snapshot.maybe(screen, started);
      const auto seconds = [](double s) { return format_clock(static_cast<std::int64_t>(s * 1e6), 0); };
      const PrepareView view{
          .label = preparation_label(engine, progress, now, done.size() + 1),
          .fraction = progress.overdue(now) ? std::nullopt : std::optional(progress.fraction(now)),
          .steps = prepared_line(done),
          .details = {build_stage_text(status.stage),
                      i18n::tr_format("elapsed {} · expected ~{}", seconds(progress.elapsed_seconds(now)),
                                      seconds(progress.expected_seconds())),
                      i18n::tr_format("{} · input {}x{} · {}", engine.model, engine.width, engine.height,
                                      engine.backend)},
          .show_details = details,
          .watch_now = &watch_now,
          .open_settings = &open_settings};
      // C08-04 : une surface perdue pendant la construction (HDR du système basculé, écran débranché) n'est
      // pas un refus du moteur : retenue sous la signature de l'étage, elle le couperait pour la séance. Le
      // journal le dit et la construction continue ; seul un appareil perdu arrête tout.
      if (auto shown = screen.show(ShowRequest{.ui = ui.preparation(now, view, &actions)}); !shown) {
        if (shown.error().code == RefusalCode::DeviceLost) return std::unexpected(std::move(shown.error()));
        if (!show_failed)
          log_channel("app")->warn("préparation de {} : image non présentée ({})", engine.name,
                                   shown.error().detail);
        show_failed = true;
      }
    }
    // Une image toutes les 100 ms, plus tôt si un événement arrive (le résultat du moteur en pousse un).
    (void)SDL_WaitEventTimeout(nullptr, kBuildFrameMs);
  }
}

// « TensorRT 101300 sur … » (l'entier brut de getInferLibVersion) devient « TensorRT 10.13.0 sur … »
// (C39-05).
std::string readable_trt_version(std::string_view message) {
  constexpr std::string_view kPrefix = "TensorRT ";
  const std::string_view rest = message.substr(kPrefix.size());
  std::int32_t raw = 0;
  const auto [end, error] = std::from_chars(rest.data(), rest.data() + rest.size(), raw);
  if (error != std::errc{} || raw <= 0) return std::string(message);
  const prepare::TrtRuntime runtime = prepare::decode_infer_lib_version(raw);
  return std::format("{}{}.{}.{}{}", kPrefix, runtime.major, runtime.minor, runtime.patch,
                     std::string_view(end, rest.data() + rest.size()));
}

}  // namespace

// --- Refus, journal du backend, écran de chargement ---

Refusal dropped_video_refusal() {
  return Refusal{.code = RefusalCode::Cancelled,
                 .detail = "préparation arrêtée : une autre vidéo a été glissée",
                 .key = std::string(kDroppedVideoKey)};
}

Refusal settings_changed_refusal() {
  return Refusal{.code = RefusalCode::Cancelled,
                 .detail = "préparation arrêtée : un réglage du menu rouvre la vidéo",
                 .key = std::string(kSettingsChangedKey)};
}

namespace {

// TensorRT ouvert avec une seule voie de calcul, faute de mémoire vidéo libre (C37-04) : dit à l'écran une
// fois, au début de la lecture suivante. État du processus, atomique : posé par une préparation.
std::atomic<bool> g_single_lane{false};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

}  // namespace

bool take_single_lane_notice() {
  return g_single_lane.exchange(false);
}

gpu::BackendLog backend_log() {
  return [channel = log_channel("backend")](gpu::BackendLogLevel level, std::string_view message) {
    switch (level) {
      case gpu::BackendLogLevel::Debug:
        channel->debug("{}", message);
        break;
      case gpu::BackendLogLevel::Info:
        channel->info("{}", message);
        // La version de TensorRT sur la carte, en tête du rapport (B39-02) : la fin du journal la perd.
        if (message.starts_with("TensorRT ")) note_report_fact("TensorRT", readable_trt_version(message));
        // Le début de la phrase de tensorrt_lanes.cpp (create_lanes) : au rapport et à l'écran (C37-04).
        if (message.starts_with("une seule voie de calcul")) {
          note_report_fact("Voies TensorRT", message);
          g_single_lane = true;
        }
        break;
      case gpu::BackendLogLevel::Warn:
        channel->warn("{}", message);
        break;
      case gpu::BackendLogLevel::Error:
        channel->error("{}", message);
        break;
    }
  };
}

void show_loading(PlaceboScreen& screen, PlayerUi& ui, i18n::Translated label) {
  const PrepareView view{.label = std::move(label)};
  if (auto shown = screen.show(ShowRequest{.ui = ui.preparation(host_now_us(), view)}); !shown)
    log_channel("app")->warn("préparation : {}", shown.error().detail);
}

// --- Construction et chargement d'un moteur ---

namespace {

gpu::Shape loosened(gpu::Shape shape, int loose_width) {
  if (loose_width > 0 && shape.dims[3] > loose_width) shape.dims[3] -= loose_width;
  return shape;
}

}  // namespace

std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_engine(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::filesystem::path& onnx,
    const gpu::Shape& shape, EngineLabel label, gpu::Lane lane) {
  // B29-09 : le hachage d'un ONNX (la première fois du lancement) et le chargement d'un moteur prennent des
  // centaines de ms à plusieurs secondes ; la fenêtre est pompée pendant ce temps.
  auto sha256 = run_pumped<std::string>(
      "sha256", [onnx = std::filesystem::path(onnx)] { return prepare::sha256_file_known(onnx); });
  if (!sha256) return std::unexpected(std::move(sha256.error()));
  label.backend = backend.capabilities().name;
  label.expected_s = expected_build_seconds(p.paths.engines, onnx, std::int64_t{label.width} * label.height,
                                            label.first_build_s);
  const BuildKey key{.model = core::to_utf8(onnx.filename()),
                     .width = label.width,
                     .height = label.height,
                     .backend = label.backend};
  if (const auto measured = recorded_build_seconds(read_build_history(p.paths.engines), key)) {
    label.expected_s = *measured;
    label.expected_known = true;
  }
  // Un moteur repris du cache que le runtime refuse au chargement (pilote mis à jour ou changé, plan abîmé
  // sans changer de taille) est mis de côté et reconstruit une fois : sans cela, « Réessayer » rendrait le
  // même fichier à chaque ouverture, jusqu'à un effacement du cache à la main (C05-01).
  for (int attempt = 0;; ++attempt) {
    LoopWake ready{.event = loop_wake_event()};  // B08-03 : le résultat réveille l'attente ; vit après build
    auto build = EngineBuild::start(EngineRequest{
        .library = p.library,
        .init = init,
        .model =
            {.id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha256, .tuned = label.tuned},
        .shapes = {.min = loosened(shape, label.loose_width), .opt = shape, .max = shape},
        .builder = p.builder,
        .wake = &LoopWake::push,
        .wake_context = &ready});
    if (!build) return std::unexpected(std::move(build.error()));
    note_crash_stage(std::format("construction du moteur {} ({})", label.name, label.backend));
    std::optional<double> built_s;
    auto artifact = wait_engine(**build, p.screen, p.ui, label, p.details, p.snapshot, p.dropped_video,
                                p.options.file, p.loading, built_s, p.prepared);
    if (artifact && *artifact && built_s) {
      record_build(p.paths.engines, key, *built_s);
      p.prepared.push_back(PreparedStep{.name = label.name, .seconds = *built_s});
    }
    if (!artifact) return std::unexpected(std::move(artifact.error()));
    if (!*artifact) return std::nullopt;  // fenêtre fermée pendant la construction
    log_channel("app")->info("moteur {} {}", label.name, core::to_utf8((*artifact)->path.filename()));
    // C45-01 : une perte de précision consentie à la vitesse (repli Vulkan) se dit à l'écran, pas au journal
    // seul, sauf quand elle est mesurée sous ce que l'œil peut voir (60 dB et plus, sous le pas d'un code
    // 8 bits) : le journal suffit alors, l'écran garde ses avis pour ce qui se voit.
    const gpu::PrecisionNotice& precision = (*artifact)->reduced;
    if (const i18n::Translated reduced = reduced_precision_notice(label.name, precision); !reduced.empty()) {
      if (precision.loss_measured && precision.loss_db >= kInvisibleLossDb)
        log_channel("app")->info(
            "moteur {} : précision réduite sur {} couche(s), {:.1f} dB contre le calcul en "
            "float, sans avis à l'écran",
            label.name, precision.layers, precision.loss_db);
      else
        p.notice = p.notice.empty() ? reduced : p.notice + i18n::Translated::data(" · ") + reduced;
    }
    show_loading(p.screen, p.ui, i18n::ui_tr("Loading the engines"));
    backend.use_lane(lane);
    note_crash_stage(std::format("chargement du moteur {} ({})", label.name, label.backend));
    // backend et artifact sont à l'appelant : la croix attend la fin du chargement (quelques secondes) au
    // lieu de laisser le thread les lire détruits.
    auto loaded = run_pumped_borrowing<std::unique_ptr<gpu::Engine>>(
        "engine-load", [&backend, &artifact] { return backend.load(**artifact); });
    backend.use_lane(gpu::Lane::Upscale);
    if (!loaded) {
      // Seul un plan refusé par le runtime (VendorCallFailed) accuse le fichier : pas un manque de mémoire
      // vidéo, pas un appareil perdu.
      const bool plan_refused = loaded.error().code == RefusalCode::VendorCallFailed &&
                                (*artifact)->cache_key.starts_with("aji-v3-");
      if (plan_refused) {
        const auto aside = prepare::set_aside_entry(
            prepare::CacheEntry{.destination = (*artifact)->path, .max_wait = std::chrono::seconds(10)});
        log_channel("app")->warn("moteur {} refusé au chargement ({}), mis de côté{}", label.name,
                                 loaded.error().detail, aside ? "" : " : " + aside.error().detail);
        if (aside && (*artifact)->reused && attempt == 0) continue;  // une reconstruction, une seule
      }
      return std::unexpected(std::move(loaded.error()));
    }
    p.loaded_engines.push_back(
        {.onnx = onnx, .width = static_cast<int>(shape.dims[3]), .height = static_cast<int>(shape.dims[2])});
    return std::optional(std::move(*loaded));
  }
}

// --- SPAN : variantes offertes et préparation du FP8 ---

SpanVariantCaps span_loading_caps(const Player& p, const gpu::BackendCaps& caps, const ModelChoice& model,
                                  WorkSize work, bool direct_package) {
  const bool aligned = even_dimensions(work.width, work.height);
  const bool cutlass = aligned && caps.span_fp8_cutlass && !hdr_source(p.video);
  // Le SPAN natif ne quantifie rien : une source HDR ne l'exclut pas. Un paquet de banc ne demande
  // aucune autre variante du modèle.
  bool native = false;
  if (!direct_package && aligned) {
    native = p.options.span_native && caps.span_fp16_cutlass && span_fp8_cutlass_model(model.path);
    if (p.options.span_native && !native && caps.name == "tensorrt")
      log_channel("app")->info("SPAN natif : pas sur ce moteur, cette carte ou ce modèle, TensorRT FP16");
  }
  return {.cutlass = cutlass, .native16 = native, .fp8 = caps.fp8, .int8 = caps.int8};
}

namespace {

std::expected<std::optional<bool>, Refusal> stop_span_opening(PrepareNote& note) {
  stop_and_wait(note);
  if (auto lost = span_device_loss(note)) return std::unexpected(std::move(*lost));
  return std::nullopt;
}

}  // namespace

std::expected<std::optional<bool>, Refusal> prepare_span_fp8(Player& p, const gpu::BackendInit& init,
                                                             const std::filesystem::path& model,
                                                             const std::filesystem::path& models_dir,
                                                             const media::StillReduce& reduce,
                                                             const SpanFp8Context& context) {
  const auto log = log_channel("app");
  const SpanPrepare prepare =
      make_span_prepare(p.library, init, true, model, models_dir, p.options.file, {}, reduce, context);
  if (prepare.ready) return true;
  if (!prepare.offered || prepare.refused) {
    log->info("SPAN FP8 : {}", prepare.note);
    return false;
  }
  log->info("SPAN FP8 : preparation a l'ouverture ({})", prepare.note);
  PrepareNote note;
  if (!start_span_prepare(prepare, note)) return false;
  const auto stopped_device = [&]() {
    stop_and_wait(note);
    return span_device_loss(note);
  };
  const core::KeyMap& keys = configured_keys();
  std::vector<Input> actions;
  bool watch_now = false;  // A08-08 : « Annuler et regarder » aussi pendant la préparation du FP8
  bool open_settings = false;
  while (note.pending) {
    if (std::exchange(open_settings, false)) actions.emplace_back(ToggleSettings{});
    if (watch_now) {
      log->info("SPAN FP8 : préparation annulée, la vidéo part sans elle");
      if (auto lost = stopped_device()) return std::unexpected(std::move(*lost));
      return std::unexpected(Refusal{.code = RefusalCode::Cancelled,
                                     .detail = i18n::tr("engine build cancelled"),
                                     .key = std::string(kWatchNowKey)});
    }
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (keep_drop(event, p.dropped_video, p.options.file)) return stop_span_opening(note);
      if (p.ui.handle(event, host_now_us(), actions)) continue;
      if (auto input = input_of(event, keys)) actions.push_back(*input);
    }
    take_loading_inputs(p.ui, actions, p.loading);
    if (p.loading.stops()) return stop_span_opening(note);
    for (const Input& input : actions) {
      const auto* command = std::get_if<Command>(&input);
      if (command != nullptr && std::holds_alternative<cmd::Quit>(*command)) return stop_span_opening(note);
    }
    actions.clear();
    const auto [fraction, stage] = note.progress ? note.progress->get() : std::pair<float, std::string>{};
    const PrepareView view{.label = i18n::ui_tr_format("Preparing engine {}", "SPAN"),
                           .fraction = fraction,
                           .details = {stage, core::to_utf8(model.stem())},
                           .show_details = p.details,
                           .watch_now = &watch_now,
                           .open_settings = &open_settings};
    if (auto shown = p.screen.show(ShowRequest{.ui = p.ui.preparation(host_now_us(), view, &actions)});
        !shown) {
      if (!engine_may_retry(shown.error())) {
        if (auto lost = stopped_device()) return std::unexpected(std::move(*lost));
        return std::unexpected(std::move(shown.error()));
      }
      log->warn("SPAN FP8 : {}", shown.error().detail);
    }
    (void)SDL_WaitEventTimeout(nullptr, kBuildFrameMs);
    poll_prepare(note);
  }
  if (note.failure && !engine_may_retry(*note.failure)) return std::unexpected(std::move(*note.failure));
  if (!note.refused) log->info("SPAN FP8 : {}", note.text);
  return !note.refused;
}

// --- RIFE fusionné et DistilDRBA ---

std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_rife_fused(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::filesystem::path& rife_onnx,
    const std::filesystem::path& models_dir, const kernels::RifeGeometry& geometry,
    prepare::RifeFusedOutput output) {
  auto manifest = prepare::derive_rife_fused(rife_onnx, models_dir, geometry.padded_height,
                                             geometry.padded_width, output);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  return prepare_engine(
      p, init, backend, *manifest,
      gpu::Shape{.dims = {1, kernels::kRifeInputChannels, geometry.padded_height, geometry.padded_width}},
      EngineLabel{.name = i18n::tr("Fused RIFE"),
                  .model = core::to_utf8(rife_onnx.stem()),
                  .width = geometry.padded_width,
                  .height = geometry.padded_height},
      gpu::Lane::Interpolate);
}

namespace {

// A09-21 : le repli entre flot entier et demi-flot se dit, dans les deux sens. Le demi-flot à la place de
// l'entier estime le mouvement à la moitié de la hauteur ; l'entier à la place du demi-flot coûte plus cher.
void note_drba_fallback(const std::optional<DrbaModel>& found, int work_height) {
  if (!found || !found->fallback) return;
  const bool half = found->align == kDistilDrbaHalfAlign;
  log_channel("app")->warn("DistilDRBA à {} lignes : {} manque, {} à la place ({})", work_height,
                           half ? kDistilDrbaFile : kDistilDrbaHalfFile,
                           half ? kDistilDrbaHalfFile : kDistilDrbaFile,
                           half ? "mouvement estimé moins finement" : "plus lent");
}

std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_distil_cuda(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend, const std::optional<DrbaModel>& found,
    int work_width, int work_height, int& align, DrbaFusedUse* fused) {
  // Toutes les tailles et tous les crans : les noyaux dédiés en 1920×1088, le moteur commun ailleurs, leurs
  // sommes fixées (le cran de précision ne vaut que pour TensorRT).
  if (!found)
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, "DistilDRBA CUDA direct : poids introuvables"});
  align = found->align;
  const auto g = kernels::rife_geometry(work_width, work_height, align);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  auto manifest = prepare::derive_drba_fused(found->path, paths::derived_models(p.paths), g.padded_height,
                                             g.padded_width);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto engine = prepare_engine(p, init, backend, *manifest, shape,
                               EngineLabel{.name = "DistilDRBA CUDA",
                                           .model = core::to_utf8(found->path.stem()),
                                           .width = g.padded_width,
                                           .height = g.padded_height,
                                           .first_build_s = 1.0},
                               gpu::Lane::Interpolate);
  if (engine && *engine && fused) fused->used = true;
  return engine;
}

}  // namespace

std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> prepare_distil_drba(
    Player& p, const gpu::BackendInit& init, gpu::Backend& backend,
    std::span<const std::filesystem::path> dirs, int work_width, int work_height, int& align,
    PrecisionTier tier, DrbaFusedUse* fused, bool* motion, bool image_elsewhere) {
  std::optional<DrbaModel> found = find_distil_drba(dirs, drba_half_flow(work_height));
  note_drba_fallback(found, work_height);
  if ((init.trials & gpu::kRifeCudaDirect) != 0 && backend.capabilities().name == "tensorrt")
    return prepare_distil_cuda(p, init, backend, found, work_width, work_height, align, fused);
  if (found && tier != PrecisionTier::Balanced) {
    // Le cran rendu décide du fusionné, pas le cran demandé (A31-06, A31-07 : fused_choice.h).
    const DrbaTier plan =
        drba_tier(tier, fused != nullptr, sibling_tiers(found->path, backend.capabilities().fp8));
    if (plan.tier != PrecisionTier::Balanced) found->path = tier_variant(found->path, plan.tier);
    log_channel("app")->info("DistilDRBA {} : {}", label(tier),
                             plan.why.empty() ? core::to_utf8(found->path.filename()) : plan.why);
    if (!plan.fused && fused != nullptr) {
      fused->declined = "cran de précision hors Équilibre";
      fused = nullptr;
    }
  }
  if (!found) {
    std::string tried;
    for (const std::filesystem::path& dir : dirs)
      tried += std::format("{}{}", tried.empty() ? "" : ", ", core::to_utf8(dir));
    return std::unexpected(
        Refusal{RefusalCode::FieldMissing,
                i18n::tr_format("DistilDRBA: {} not found ({})",
                                std::format("{}, {}", kDistilDrbaFile, kDistilDrbaHalfFile), tried)});
  }
  align = found->align;
  const kernels::RifeGeometry g = kernels::rife_geometry(work_width, work_height, found->align);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  // La durée annoncée à la première construction du graphe entier, tant qu'aucune construction passée ne la
  // donne : 147 s mesurées à 1920x1088 sur une RTX 4070 Ti (variante mouvement), ramenées à 1280x720.
  constexpr double kDrbaFirstBuildS = 76.0;
  const EngineLabel label{.name = "DistilDRBA",
                          .model = core::to_utf8(found->path.stem()),
                          .width = g.padded_width,
                          .height = g.padded_height,
                          .first_build_s = kDrbaFirstBuildS};
  // Le graphe coupé d'abord : un refus de la découpe, de la construction ou du chargement garde l'entier.
  if (fused != nullptr) {
    auto manifest = prepare::derive_drba_fused(found->path, paths::derived_models(p.paths), g.padded_height,
                                               g.padded_width);
    if (!manifest) {
      if (!engine_may_retry(manifest.error())) return std::unexpected(std::move(manifest.error()));
      fused->declined = manifest.error().detail;
      fused->refused = manifest.error().code;
    } else {
      auto engine = prepare_engine(p, init, backend, *manifest, shape,
                                   EngineLabel{.name = i18n::tr("Fused DistilDRBA"),
                                               .model = label.model,
                                               .width = g.padded_width,
                                               .height = g.padded_height},
                                   gpu::Lane::Interpolate);
      if (!engine && !engine_may_retry(engine.error())) return engine;  // aucun repli sur l'entier
      if (!engine) {
        fused->declined = engine.error().detail;
        fused->refused = engine.error().code;
      } else if (!*engine) {
        return std::nullopt;  // fenêtre fermée pendant la construction
      } else {
        fused->used = true;
        // Cinq fichiers par taille : seules les dernières tailles servies restent (A09-11).
        purge_sized_derivatives(
            paths::derived_models(p.paths),
            std::format("{}-{}-", core::to_utf8(found->path.stem()), prepare::kDrbaFusedDerivation),
            *manifest);
        return engine;
      }
    }
  }
  // Le graphe entier en variante mouvement : ses sorties changées, puis sa taille fixée ; un refus garde
  // l'image.
  std::filesystem::path source = found->path;
  if (motion != nullptr && *motion) {
    auto derived = drba_motion_model(found->path, paths::derived_models(p.paths));
    if (derived) {
      source = *derived;
    } else {
      if (!engine_may_retry(derived.error())) return std::unexpected(std::move(derived.error()));
      *motion = false;
      log_channel("app")->warn("DistilDRBA mouvement indisponible ({}) : l'image du graphe",
                               derived.error().detail);
      if (image_elsewhere) {
        Refusal elsewhere{RefusalCode::FeatureUnavailable, derived.error().detail};
        elsewhere.key = std::string(kDrbaImageElsewhereKey);
        return std::unexpected(std::move(elsewhere));
      }
    }
  }
  auto fixed = static_distil_drba(source, g.padded_width, g.padded_height, paths::derived_models(p.paths));
  if (!fixed) return std::unexpected(std::move(fixed.error()));
  return prepare_engine(p, init, backend, *fixed, shape, label, gpu::Lane::Interpolate);
}

// --- Lecture du fichier et init du backend ---

// La lecture du fichier : décodeur du moteur, langues, sortie audio et pistes gardées d'une réouverture.
PipelineConfig pipeline_config(Player& p, const PlaySettings& settings, const std::filesystem::path& file,
                               const ChainEngines& engines) {
  media::DecoderOptions decoder = decoder_options(engines.backend_name, p.screen.device(),
                                                  p.screen.shared_devices(), engines.held_extras());
  // Le grain AV1 toujours retiré au décodage : la chaîne travaille sur l'image propre, l'écran le remet au
  // réglage Grain (docs/grain-av1.md).
  decoder.grain_split = true;
  PipelineConfig config{.file = file,
                        .decoder = std::move(decoder),
                        .languages = {.presets = settings.language_presets},
                        .audio_device = settings.audio_device,
                        .audio_night = settings.audio_night,
                        .audio_fallback_delay_us = audio_fallback_delay_us(settings),
                        .audio_pll = p.options.audio_pll,
                        .audio_track = p.audio_track,
                        .subtitle_track = p.subtitle_track,
                        .manual = p.manual_tracks != nullptr ? *p.manual_tracks : ManualTracks{}};
  config.subs.text_look = settings.subtitle_box ? subs::TextLook::Box : subs::TextLook::Outline;
  return config;
}

namespace {

// Le warp compact : réservé à la RTX 4070 Ti (chain/plan/reference_card.h).
std::uint32_t warp_trials(const PlaySettings& settings, int order_factor, bool reference_card) {
  const bool packed_warp =
      reference_card && settings.motion_engine == MotionEngine::Rife && order_factor >= 3;
  const bool pose_field = settings.experimental.pose_field && settings.motion_engine == MotionEngine::Rife;
  return (packed_warp ? gpu::kTrialPackedWarp : 0U) | (pose_field ? gpu::kTrialPoseField : 0U);
}

}  // namespace

// Ce que le backend de la chaîne reçoit du lecteur, options d'essai comprises (--profile-dispatches…).
gpu::BackendInit chain_backend_init(Player& p, const PlaySettings& settings, int order_factor,
                                    bool reference_card) {
  const ExperimentalSettings& trials = settings.experimental;
  return {.render = &p.screen.device(),
          .cache_dir = p.paths.engines,
          .log = backend_log(),
          .profile_dispatches = p.options.profile_dispatches,
          .trials = warp_trials(settings, order_factor, reference_card) |
                    (p.options.rife_hwc8 ? gpu::kTrialRifeHwc8 : 0U) |
                    (p.options.span_native_edges ? gpu::kTrialSpanNative : 0U) |
                    (span_package_research(p.options) ? gpu::kTrialSpanFp8NativeBlocks : 0U) |
                    (p.options.rife_native ? gpu::kTrialRifeNative : 0U) |
                    (trials.rife_cuda_direct ? gpu::kRifeCudaDirect : 0U) |
                    (p.options.gmfss_native ? gpu::kTrialGmfssNative : 0U) |
                    (p.options.gmfss_feature_reuse ? gpu::kTrialGmfssFeatureReuse : 0U) |
                    (reference_card ? gpu::kTrialGmfssDirectSplats : 0U) |
                    (p.options.tfix_native ? gpu::kTrialTfixNative : 0U) |
                    (trials.sharp1_winograd ? 0U : gpu::kDisableSharp1Winograd) |
                    (trials.drba_native_tail ? 0U : gpu::kDisableDrbaNativeTail) |
                    (trials.gmfss_folded_tail ? 0U : gpu::kDisableGmfssFoldedTail) |
                    (p.options.trt_cache_only ? gpu::kTrialTrtCacheOnly : 0U) |
                    (p.options.vk_no_matrix ? gpu::kTrialVkNoMatrix : 0U) |
                    (settings.fast_precision ? 0U : gpu::kStrictPrecision)};
}

}  // namespace kirari::app::play
