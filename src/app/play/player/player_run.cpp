// Une ouverture de la chaîne : le contrat est dans player_run.h. run_chain se lit dans l'ordre : moteurs,
// HDR, fichier et threads, session, boucle de main, écritures de fin, démontage.
#include "app/play/player/player_run.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_timer.h>
#include <SDL3/SDL_video.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/bench/bench_events.h"
#include "app/play/engines/backend_library.h"
#include "app/play/engines/drba_model.h"
#include "app/play/engines/engine_build.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/engines/span_variants.h"
#include "app/play/export/export_run.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_retreat.h"
#include "app/play/live/chain_setup.h"
#include "app/play/live/chain_shots.h"
#include "app/play/live/chain_stats.h"
#include "app/play/live/motion_cut.h"
#include "app/play/player/after_gap.h"
#include "app/play/player/close_watch.h"
#include "app/play/player/gpu_profile_out.h"
#include "app/play/player/gpu_telemetry.h"
#include "app/play/player/latest_writer.h"
#include "app/play/player/modal_repaint.h"
#include "app/play/player/pipeline.h"
#include "app/play/player/player_after.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/player_screenshots.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/resource_usage.h"
#include "app/play/player/sleep_notice.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/display_follow.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/look_catalog.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/cadence_watch.h"
#include "app/play/session/episodes.h"
#include "app/play/session/input.h"
#include "app/play/session/interaction_yield.h"
#include "app/play/session/loop_wait.h"
#include "app/play/session/present_stats.h"
#include "app/play/session/resume.h"
#include "app/play/session/scripted_input.h"
#include "app/play/session/session.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/save_failure.h"
#include "app/play/settings/settings_options.h"
#include "app/play/system/default_player.h"
#include "app/play/system/updater.h"
#include "app/play/ui/build_progress.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/menu/chain_choices.h"
#include "app/play/ui/menu/host_choices.h"
#include "app/play/ui/recent_list.h"
#include "app/play/ui/ui.h"
#include "app/play/ui/visible_error.h"
#include "audio/devices.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/model_choice.h"
#include "chain/run/upscale_stage.h"
#include "core/auto_limits.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/settings.h"
#include "core/vrr_floor.h"
#include "media/demuxer.h"
#include "media/selection.h"
#include "onnx/sha256.h"
#include "onnx/utf8.h"

namespace kirari::app::play {

// --- Petits pas de run_chain ---

namespace {

// Le limiteur de flashs de l'écran lit la chaîne à chaque image montrée (flash_dim_at) ; le lien tombe avant
// elle.
using FlashDimsLink = std::unique_ptr<PlaceboScreen, void (*)(PlaceboScreen*)>;
FlashDimsLink link_flash_dims(PlaceboScreen& screen, const Chain& chain) {
  screen.set_flash_dims([&chain](std::int64_t pts_us) { return flash_dim_at(chain, pts_us); });
  return {&screen, [](PlaceboScreen* linked) { linked->set_flash_dims({}); }};
}

// L'Auto sur un écran de fréquence inconnue : 60 Hz supposés, sans grille de vsync.
constexpr double kUnknownDisplayHz = 60.0;
// La ligne de l'Auto au journal, au plus toutes les 5 s.
constexpr std::int64_t kFreeLogEveryUs = 5'000'000;
// Les premières secondes d'une chaîne, à chaque relevé de l'écran (500 ms), avec le compteur de l'OSD : la
// montée du démarrage (moteurs chargés, graphes CUDA capturés) se lit sans --stats.
constexpr std::int64_t kFreeStartLogUs = 8'000'000;

// Un tour réduit de la boucle pendant la boucle modale de Windows (modal_repaint.h) : les images reçues,
// puis une présentation sans l'interface. Le relevé des trous est nourri, pour qu'un long geste ne passe pas
// pour un gel recalé par un seek. Une erreur arrête seulement ces tours : le tour suivant de la boucle la
// retrouve (Session::tick) et suit son chemin habituel.
struct ModalTurn {
  SleepWatch& watch;
  Pipeline& pipeline;
  Session& session;
  LiveSettings& live;
  PlaceboScreen& screen;
  std::optional<StatsSink>& stats;

  bool operator()() {
    if (watch.turn(sleep_unaware_now_us(), suspend_aware_now_us()))
      log_channel("app")->warn("trou dans la boucle modale de la fenêtre : ignoré");
    pipeline.pump();
    while (auto message = try_take(pipeline.inbox())) session.handle(std::move(*message));
    auto record = session.tick(host_now_us(), UiFrame{});
    if (!record) {
      log_channel("app")->warn("présentation pendant la boucle modale : {}", record.error().detail);
      return false;
    }
    if (*record && (*record)->fresh) live.vsync_note((*record)->vsync_us, screen.vblank_grid());
    if (*record && stats) stats->add(**record, host_now_us());
    return true;
  }
};

void poll_chain_inputs(Player& p, Chain& chain, const core::KeyMap& keys, std::vector<Input>& actions,
                       ModalRepaint& modal) {
  const ModalRepaint::Armed armed(modal);
  SDL_Event event;
  while (SDL_PollEvent(&event)) {
    if (auto drop = dropped(event)) {  // vidéo, sous-titres ou refus (P3.85)
      take_drop(chain, *drop, host_now_us());
      continue;
    }
    if (p.ui.handle(event, host_now_us(), actions)) continue;  // saisie dans l'interface
    if (auto input = input_of(event, keys)) actions.push_back(*input);
  }
  follow_series(p, chain);  // avant les génériques, qui l'attendent
  follow_themes(p, chain);
  follow_discord(p, chain);
  follow_lists(p, chain);
  follow_screenshots(p, chain);
}

// Seuils du vrai noir recalés au plus 5 fois par seconde pendant qu'on règle.
constexpr std::int64_t kBlackRefreshUs = 200'000;
// En pause, l'attente d'un événement SDL au plus (P4.7 : 33 ms, l'interface à 30 i/s ; une image réveille).
constexpr std::int32_t kPausedWaitMs = 33;

// L'écran de la fenêtre est relu deux fois par seconde (sa fréquence, son VRR : la cadence s'y règle), sur
// le fil de DisplayProbe ; le HDR et le pic sur événement, sinon toutes les 10 s (display_follow.cpp).
constexpr std::int64_t kDisplayPollUs = 500'000;
// Les E/S du dossier de la vidéo (taille du fichier ; la suite : player_after.cpp) : au-delà, laissées à leur
// sort, la lecture continue comme si elles n'avaient rien trouvé.
constexpr std::chrono::milliseconds kFolderIoLimit{5000};
// L'ouverture du fichier par le pipeline (démuxeur, télécinéma, sous-titres) : la borne de la sonde.
constexpr std::chrono::seconds kSourceOpenLimit{20};
// Le démontage d'une chaîne saine (moteurs CUDA compris) se compte en secondes (placebo_open.cpp).
constexpr std::chrono::seconds kTeardownLimit{60};

// L'attente quand rien n'a été présenté. Une animation de l'interface (menu, barre, survol) : une image
// d'interface par kUiFrameUs, pas au rythme de la vidéo ni des 33 ms de la pause.
std::int64_t idle_wait(const PlayerUi& ui, Session& session) {
  const bool paused = session.view().paused;
  const std::int64_t wait_us =
      paused ? std::int64_t{kPausedWaitMs} * 1000 : session.idle_wait_us(host_now_us());
  return ui.animating(host_now_us(), paused) ? std::min(wait_us, kUiFrameUs) : wait_us;
}

// Les réglages d'une réouverture demandée, écrits une fois la chaîne rouverte (Player::unsaved), sans les
// raccourcis de séance (A08-04).
void save_reopened(Player& p) {
  if (!p.unsaved) return;
  const PlaySettings kept = with_kept_choices(p.kept, *p.unsaved);
  if (auto saved = save_settings(p.settings_path, settings_to_save(kept, p.from_file, p.started, p.options));
      !saved)
    log_channel("app")->warn("{}", saved.error().detail);
  p.unsaved.reset();
}

// L'anneau refusé à l'ouverture du pipeline : la retraite le lit sous sa clé (C09-01, links.h).
Refusal ring_refusal(Refusal refusal) {
  refusal.key = std::string(kRingRefusalKey);
  return refusal;
}

// B31-02 : l'étage que ce refus retire pour la réouverture (stage_fallback.h, retreat_stage) ; rien pour le
// banc, qui mesure la chaîne demandée ou rien.
std::optional<ChainStage> retreat(Player& p, const ChainEngines& c, const Refusal& refusal) {
  return retreat_stage(p.options.bench_out ? nullptr : p.stages, refusal, c.played, c.interpolates(),
                       c.engine != nullptr, p.video.width, p.video.height, library_name(p), p.options.file,
                       {.display_hz = c.opened.display_hz, .source_fps = c.opened.source_fps});
}

// Les annonces de début de lecture : la reprise là où elle s'était arrêtée, et CUDA ouvert avec une
// seule voie de calcul faute de mémoire vidéo libre (C37-04).
void announce_start(Player& p, std::int64_t start_us, std::int64_t duration_us) {
  if (p.resumed) {
    p.ui.controls().notify(i18n::ui_tr_format("Resumed at {}", format_clock(start_us, duration_us)),
                           host_now_us());
    p.resumed = false;
  }
  if (take_single_lane_notice())
    p.ui.controls().notify(i18n::ui_tr("CUDA: one compute lane, not enough free video memory"),
                           host_now_us());
}

// L'écran avant la première image : le dossier des LUT de l'utilisateur (créé dès le premier lancement : il
// n'a qu'à y déposer ses .cube), les looks, le grade, la finition et le grain.
void prepare_screen(Player& p, const PlaySettings& settings, const render::GradeChoice& grade) {
  std::error_code made;
  std::filesystem::create_directories(paths::luts(p.paths), made);
  if (std::ranges::any_of(look_slots(settings), [](const LookLayer& l) { return !l.key.empty(); }))
    apply_looks(p.screen, settings, paths::luts(p.paths));
  p.screen.set_grade(grade);
  p.screen.set_finish(settings.final_scaler, settings.deband, settings.sharpness);
  p.screen.set_grain(settings.grain);
}

// L'interface d'abord, une fois par tour : la taille de la fenêtre et le menu, sur une lecture qui peine
// (images manquées), suspendent l'interpolation du fil du GPU (interaction_yield.h).
void yield_tick(InteractionYield& interaction, Chain& chain, bool menu_open, std::int64_t missing) {
  SDL_Window* window = chain.screen.window();
  if (window == nullptr) return;
  int w = 0, h = 0;
  SDL_GetWindowSizeInPixels(window, &w, &h);
  const bool yield = interaction.tick(host_now_us(), w, h, menu_open, missing);
  if (yield != chain.live.yielding())
    log_channel("app")->info("interface d'abord : interpolation {}", yield ? "suspendue" : "reprise");
  chain.live.set_yield(yield);
}

// La ligne de l'Auto au journal : toutes les 5 s, et à chaque relevé pendant le démarrage de la chaîne.
class FreeLog {
 public:
  void show(const LiveSettings& live, double shown_fps) {
    const std::int64_t at = host_now_us();
    const bool starting = at - opened_us_ < kFreeStartLogUs;
    if (!live.free_active() || (!starting && at - logged_us_ < kFreeLogEveryUs)) return;
    logged_us_ = at;
    const std::string line = free_status_text(live.free_info(at));
    if (starting) {
      log_channel("app")->info("{} · démarrage, compteur {:.0f}", line, shown_fps);
    } else {
      log_channel("app")->info("{}", line);
    }
  }

 private:
  std::int64_t opened_us_ = host_now_us();
  std::int64_t logged_us_ = 0;
};

// --- Préparation de la chaîne ---

struct ChainColor {
  int auto_peak = 0;
  bool source_hdr = false;
  std::string label_text;
  std::string span_variant;
  std::shared_ptr<LiveSettings> live;
};

ChainColor configure_hdr_and_live(Player& p, PlaySettings& settings, const ChainEngines& c) {
  const auto log = log_channel("app");
  const PlaySettings& played = c.played;
  // La variante de SPAN chargée, pour la mesure d'un essai du bench (--bench-out).
  const std::string span_variant = c.span_variant ? std::string(variant_text(c.span_variant->kind))
                                   : !c.model     ? std::string()
                                   : c.model->path.extension() == ".span8"
                                       ? std::string("direct SPAN package")
                                       : std::string("FP16");
  settings.stats.all = p.details;  // Tab pendant la préparation
  log->info("{}", describe_hdr(p.screen.window()));
  const std::optional<double> peak_seen = content_peak_nits(p.screen.window());
  const int auto_peak = auto_peak_nits(peak_seen);
  // Le HDR suit le système (system_hdr) : sortie HDR10 si l'écran en reçoit assez, sinon SDR gradée, la
  // swapchain en SDR comme avec --sdr.
  settings.hdr_native = hdr_wanted(settings.hdr_mode, p.options.sdr, peak_seen);
  if (!settings.hdr_native)
    log->info("sortie SDR (réglage {}, HDR du système absent, coupé ou sous {} nits) : image SDR gradée",
              name(settings.hdr_mode), kMinHdrPeakNits);
  p.screen.set_sdr_output(!settings.hdr_native);
  // La couleur de la source telle que le flux l'étiquette : l'écran en convertit gamut, courbe, HDR10, HLG.
  const ColorInfo source = media::track_color(p.video).value_or(ColorInfo{});
  const bool source_hdr = source.transfer == Transfer::Pq || source.transfer == Transfer::Hlg;
  p.screen.set_source_color(source);
  const std::string label_text = std::format("{}{}{}", c.motion_label(settings),
                                             // Le HDR, s'il tourne vraiment sur une sortie HDR10.
                                             settings.hdr_native ? "HDR · " : "", c.span_label());
  announce_playback(p, source, settings.hdr_native, label_text);
  auto live = std::make_shared<LiveSettings>(LiveTrials{.marginal_service = p.options.marginal_service});
  live->set_rife_factor(c.interpolates() ? factor_of(played) : Factor{});
  live->set_reduction(reduction_of(settings.downscale));
  set_live_motion(*live, settings);
  live->set_pair_marks(settings.stats.pairs);
  return {.auto_peak = auto_peak,
          .source_hdr = source_hdr,
          .label_text = label_text,
          .span_variant = span_variant,
          .live = std::move(live)};
}

// Le grade avant le warp (source_grade.h) : prêt sur toute chaîne d'un ring, il ne grade que si le réglage et
// l'écran le demandent.
UpscaleSetup graded(UpscaleSetup setup, const ChainEngines& c, Player& p) {
  if (!setup.slots.empty()) {
    setup.grader = p.screen.source_grader(c.backend_name == "cuda", setup.slots.front().generation);
  }
  return setup;
}

std::expected<std::unique_ptr<Pipeline>, Refusal> open_chain_pipeline(
    Player& p, const PlaySettings& settings, const ChainEngines& c, const std::shared_ptr<LiveSettings>& live,
    const PipelineConfig& config, std::int64_t start_us, bool start_paused, std::optional<Reopen>& reopen) {
  const auto log = log_channel("app");
  // C08-07 : le démuxeur, la mesure du télécinéma et les sous-titres du dossier hors du thread de la fenêtre,
  // bornés comme la sonde : un partage réseau endormi ne gèle pas la fenêtre.
  auto read = run_pumped_for<Pipeline::SourceRead>("source-open", kSourceOpenLimit, true,
                                                   [config] { return Pipeline::read_source(config); });
  if (!read &&
      read.error().code == RefusalCode::Cancelled) {  // la fenêtre fermée pendant la lecture du fichier
    p.quit = true;
    return nullptr;
  }
  if (!read) return std::unexpected(std::move(read.error()));
  // C08-02 : la cadence de la séance est celle de la piste ouverte, après la mesure du télécinéma, et non
  // celle de la sonde, qui suppose un télécinéma pour tout 29,97 entrelacé. L'anneau, l'ordre du warp, les
  // paliers de l'Auto et ChainStats en dépendent : la chaîne se rouvre une fois sur la cadence mesurée.
  if (const media::TrackInfo* track = read->choice.video ? read->demuxer.track(*read->choice.video) : nullptr;
      track != nullptr) {
    if (const media::Rational measured = track->frame_rate;
        measured.num > 0 && measured.den > 0 && measured != p.video.frame_rate) {
      log->info("cadence de la source : {}/{} mesurée, {}/{} supposée par la sonde : la chaîne se rouvre",
                measured.num, measured.den, p.video.frame_rate.num, p.video.frame_rate.den);
      p.video.frame_rate = measured;
      reopen = Reopen{.settings = settings, .position_us = start_us, .paused = start_paused};
      return nullptr;
    }
  }
  // B31-02, C08-01 : l'anneau ou l'étage GPU (ses tenseurs) ne tient pas en mémoire vidéo.
  bool stage_refused = false;
  auto pipeline = Pipeline::open(
      config,
      [&](VideoStageInit stage) -> std::expected<std::unique_ptr<VideoStage>, Refusal> {
        const int width = stage.track->decoded_width();
        const int height = stage.track->decoded_height();
        const WorkSize sized = chain_work_size(c.played, width, height);
        // Anneau RGBA16 ; RGB10A2 derrière --ring-rgb10a2 tant que la porte de banding n'est pas mesurée (ADR
        // 0008).
        const RingFormat ring_format = p.options.ring_rgb10a2 && c.backend->capabilities().ring_rgb10a2
                                           ? RingFormat::Rgb10a2Unorm
                                           : RingFormat::Rgba16Unorm;
        auto slots = p.screen.create_ring(sized.width * c.factor, sized.height * c.factor,
                                          c.opened.shape.ring, c.backend_name == "cuda", ring_format);
        if (!slots) {
          stage_refused = true;
          return std::unexpected(std::move(slots.error()));
        }
        const MasterClock* clock = stage.clock;
        auto started = UpscaleStage::start(
            std::move(stage),
            graded(c.upscale(c.played, live, clock, width, height, std::move(*slots)), c, p));
        // Un tenseur de l'étage refusé (cudaMallocAsync sous CachyOS, où la VRAM ne déborde pas) est un refus
        // de l'étage comme l'anneau ; retreat_stage écarte l'appareil perdu.
        stage_refused = !started;
        return started;
      },
      std::move(*read));
  if (!pipeline) {
    // B31-02 : l'anneau ou l'étage refusé retire un étage, et la chaîne se rouvre au même endroit sans lui ;
    // aucun des deux ne nomme son étage : l'interpolation d'abord (kRingRefusalKey, C09-01).
    if (stage_refused && retreat(p, c, ring_refusal(pipeline.error()))) {
      reopen = Reopen{.settings = settings, .position_us = start_us, .paused = start_paused};
      return nullptr;
    }
    return std::unexpected(std::move(pipeline.error()));
  }
  if ((*pipeline)->chapters_flattened() && p.notice.empty())
    p.notice = i18n::ui_tr("Chapters stored in other files are not played (linked opening or ending)");
  return std::move(*pipeline);
}

SessionConfig make_session_config(Player& p, const PlaySettings& settings, const PlayOptions& options,
                                  const Pipeline& pipeline, const ChainColor& color, ChainStats& chain_stats,
                                  std::int64_t start_us) {
  const auto log = log_channel("app");
  PlaceboScreen& out = p.screen;
  SessionConfig config = pipeline.session_config();
  config.start_us = start_us;
  out.set_sample_aspect(config.video_sar);
  config.stop_after_us = options.stop_after_us;
  config.fullscreen_after_us = options.fullscreen_after_us;
  config.vsync_index = true;
  config.header = {color.label_text};
  config.tracks = pipeline.describe();
  prepare_screen(p, settings, grade_of(settings, color.auto_peak, {}, {}, color.source_hdr));
  config.output = output_text(out, settings, color.source_hdr);
  config.display_period_us = display_period_us(out.window());
  config.display_hz = display_refresh_hz(out.window());
  config.display_sync = settings.display_sync;
  config.swapchain_depth = out.swapchain_depth();
  config.video_latency_us = std::int64_t{settings.video_latency_ms} * 1000;
  config.stats = settings.stats;
  config.subtitle_scale = settings.subtitle_scale;
  config.subtitle_delay_us = std::int64_t{settings.subtitle_delay_ms} * 1000;
  config.extra = &chain_stats;
  config.latency = &color.live->latency();
  config.on_written = [live = color.live](const RingFrame& frame, std::int64_t done_us) {
    live->auto_written(frame.left.value, frame.right.value, frame.submitted_us, done_us, frame.repeated);
  };
  log->info("{}", color.label_text);
  for (const std::string& line : config.tracks) log->info("{}", line);
  log->info("{}", config.output);
  return config;
}

void announce_chain_notices(Player& p, const ChainEngines& c, std::int64_t start_us,
                            std::int64_t duration_us) {
  save_reopened(p);
  announce_start(p, start_us, duration_us);
  p.prepared.clear();  // la prochaine ouverture recompte ses étapes
  if (const i18n::Translated dropped = stage_notice(c.stage_notes); !dropped.empty())
    p.notice = p.notice.empty() ? dropped : dropped + i18n::Translated::data(" · ") + p.notice;
  if (!p.notice.empty()) {
    p.ui.controls().warn(p.notice, host_now_us());
    p.notice = {};
  }
}

GrowingFile probe_opened_file(const Player& p) {
  // B31-12 : la taille du fichier hors du thread de la fenêtre, bornée (un partage réseau muet).
  const std::uintmax_t file_bytes =
      p.options.file.empty()
          ? 0
          : run_pumped_for<GrowingFile>("file-size", kFolderIoLimit, true,
                                        [file = p.options.file] { return GrowingFile::of(file); })
                .value_or(GrowingFile{})
                .size;
  return GrowingFile{p.options.bench_out ? 0 : file_bytes};
}

void apply_auto_mode(const Player& p, const ChainEngines& c, Chain& chain, const Session& session,
                     MotionGuard& motion_guard, const DisplayState& screen_state, double source_fps) {
  const bool free = !motion_guard.held(chain) && chain.running.rife_auto && chain.opened.rife_loaded &&
                    chain.running.rife_factor >= 2;
  // Écran de fréquence inconnue : 60 Hz supposés, sans grille de vsync (comme un écran VRR), pour que
  // l'Auto tourne partout ; le plafond choisi, ou celui de GMFSS, borne la cadence (A12-04, A31-10).
  const bool display_known =
      screen_state.known_hz > 0.0 && (screen_state.vrr_armed || screen_state.known_period_us > 0);
  const double screen_hz = display_known ? screen_state.known_hz : kUnknownDisplayHz;
  const double limit_hz =
      core::auto_limit_hz(screen_hz, gmfss_auto_cap(c, chain.running.auto_cap, source_fps));
  const std::int64_t refresh_us =
      session.display_period_us() > 0 ? session.display_period_us() : screen_state.known_period_us;
  // Écart minimal : la période de l'écran ou du plafond, à 1 % près ; à fréquence fixe, sur les vsyncs.
  const bool vsync = free && !screen_state.vrr_armed && display_known;
  chain.live.set_free(
      free, std::llround(1e6 / (vsync ? limit_hz : limit_hz * (1.0 - p.options.vrr_margin_pct / 100.0))),
      host_now_us());
  chain.live.set_vsync(vsync ? refresh_us : 0, session.visible_delay_us());
}

void run_scripted_keys(Player& p, const Chain& chain, std::vector<Input>& actions) {
  for (; p.next_key < p.options.keys.size() && host_now_us() - p.began_us >= p.options.keys[p.next_key].first;
       ++p.next_key) {
    const std::string& name = p.options.keys[p.next_key].second;
    if (auto job = scripted_export(name, chain.running, p.video, p.options.file))
      actions.emplace_back(StartExport{.job = std::move(*job)});
    else
      press(name, p.screen.window());
  }
}

// --- Boucle de main ---

struct LoopRunner {
  Player& p;
  const ChainEngines& c;
  Chain& chain;
  Session& session;
  Pipeline& pipeline;
  LatestWriter& writer;
  std::optional<StatsSink>& stats_sink;
  LoopWake& wake;
  DisplayState& screen_state;
  const core::KeyMap& keys;
  std::vector<Input>& actions;
  double source_fps;

  MotionGuard motion_guard;
  CadenceWatch cadence{{p.options.swap_mode, p.options.display_loss_pressure, p.options.vrr_margin_pct}};
  FreeLog free_log;
  SleepWatch sleep_watch;
  SleepNotice sleep_notice{&LoopWake::push, &wake};  // B31-01 : la veille dite avant
  bool sleep_announced = false;
  bool lost_paused = false;          // C31-01 : la veille a mis en pause avant la perte du GPU
  const WindowEvents window_events;  // B31-13 : la barre de titre tenue sous Windows n'est pas une veille
  ScreenSaverHold screen_saver;      // coupé seulement pendant qu'une vidéo avance (A33-02)
  InteractionYield interaction;      // redimensionnement, menu sur une lecture qui peine : interface d'abord
  std::int64_t kept_us = kNoPts;
  std::int64_t remembered_at = host_now_us();
  std::int64_t saved_at = remembered_at;
  std::int64_t display_polled_at = remembered_at;

  PlaySettings saved_settings() const {
    return settings_to_save(with_kept_choices(chain, chain.running), p.from_file, p.started, p.options);
  }

  void remember() {
    if (p.resume_path.empty()) return;
    const ControlsView view = session.view();
    if (view.position_us == kNoPts || view.position_us == kept_us) return;
    kept_us = view.position_us;
    writer.post("resume", [store = p.resume_path, file = p.options.file, at = view.position_us,
                           duration = view.duration_us > 0 || !session.finished() ? view.duration_us
                                                                                  : view.position_us] {
      return remember_position(store, file, at, duration);  // P3.83 : sans durée, la fin vue oublie
    });
  }

  void apply_auto() { apply_auto_mode(p, c, chain, session, motion_guard, screen_state, source_fps); }

  void apply_floor() const {
    const int min_hz = p.display ? p.display->vrr_floor_hz() : 0;
    session.set_vrr_floor(screen_state.vrr_armed ? core::vrr_floor_us(min_hz) : 0);
  }

  bool handle_sleep_and_gap(std::optional<Refusal>& failure) {
    if (sleep_notice.take()) {
      // Pause avant la veille : le son s'arrête, le GPU finit ce qu'il a en vol, puis la veille suit.
      session.command(cmd::Pause{});
      p.screen.flush();
      sleep_notice.ready();
      sleep_announced = true;
    }
    if (AfterGap after = after_gap(session, c, p.ui, sleep_watch, window_events, sleep_announced);
        after.lost || after.reopen) {
      if (after.lost) {
        failure = std::move(*after.lost);
        lost_paused = after.paused;
        return false;
      }
      chain.reopen = chain.running;
    }
    // Veille annoncée puis annulée (couvercle rouvert) : sans cela, l'indicateur levé ferait lire un gel de
    // la boucle, dix minutes plus tard, comme une veille.
    if (sleep_notice.take_resumed()) sleep_announced = false;
    return true;
  }

  void poll_display_and_cadence(DisplayFollow& follow) {
    if (host_now_us() - display_polled_at < kDisplayPollUs && !p.screen.vrr_changed()) return;
    display_polled_at = host_now_us();
    // L'écran change (éteint, autre sortie, nouveau mode) : sa fréquence, son VRR et son état sont relus,
    // hors du thread qui présente (display_follow.h).
    follow.poll();
    // Images perdues : la contre-pression du mode Rapide, sans celles de l'affichage (cadence_watch.h).
    cadence.poll(chain.live, session.stats(), host_now_us());
    // RIFE qui ne tient plus une image interpolée par paire : coupé, la carte rendue à SPAN (motion_cut.h).
    const int cap = gmfss_auto_cap(c, chain.running.auto_cap, source_fps);
    if (motion_guard.watch(chain, core::auto_limit_hz(screen_state.known_hz, cap), source_fps, host_now_us()))
      apply_auto();
    if (const auto notice = session.take_notice())
      p.ui.controls().warn(i18n::ui_tr_format("Playback goes on after an error: {}", visible_error(*notice)),
                           host_now_us());
    if (p.update_news && p.update_news->take_unseen())
      p.ui.controls().warn(i18n::ui_tr_format("Update {} available (Settings > General > Application)",
                                              load_update_state(p.update_news->file).latest_version),
                           host_now_us());
    free_log.show(chain.live, session.stats().shown_fps);
  }

  void persist_periodic() {
    if (settings_save_due(writer, p.ui, chain.dirty, saved_at, host_now_us())) {  // B31-08, B36-01
      writer.post("play.toml", save_job(p.settings_path, saved_settings()));
      chain.dirty = false;
      saved_at = host_now_us();
    }
    if (host_now_us() - remembered_at >= kResumeEveryUs) {
      remember();
      remembered_at = host_now_us();
    }
  }

  void finish_writes() {
    if (!chain.reopen) p.discord.show(std::nullopt);  // l'accueil ou la sortie : plus d'épisode à montrer
    if (chain.dirty) writer.post("play.toml", save_job(p.settings_path, saved_settings()));
    remember();
    stats_sink.reset();
    finish_settings_writes(writer, p.settings_path, saved_settings());  // attente bornée (B30-05)
  }

  bool tick_once(DisplayFollow& follow, ModalRepaint& modal, std::optional<Refusal>& failure) {
    if (!handle_sleep_and_gap(failure)) return false;
    screen_saver.want(must_stay_awake(true, session.view().paused, session.finished()));
    run_scripted_keys(p, chain, actions);
    if (p.snapshot.pause_due(session.view())) session.command(cmd::Pause{});
    const bool snapshot_now = p.snapshot.maybe(p.screen, p.began_us);
    // Remis à faux avant de vider la file (P2.24) : un message arrivé pendant ce tour repousse son réveil, au
    // lieu de trouver pending vrai et de laisser l'attente suivante aller à son terme (jusqu'à 4 ms).
    wake.pending.store(false, std::memory_order_release);
    poll_chain_inputs(p, chain, keys, actions, modal);
    poll_display_and_cadence(follow);
    follow.take();  // le relevé de l'écran fini sur son fil, s'il y en a un
    grade_tick(chain, host_now_us());
    yield_tick(interaction, chain, p.ui.settings_open(), session.stats().missing);
    cadence.follow_pause(session.view().paused, chain.live, host_now_us());  // la reprise : pas une perte
    pipeline.pump();
    while (auto message = try_take(pipeline.inbox())) session.handle(std::move(*message));
    if (chain.black_dirty && host_now_us() - chain.black_at_us >= kBlackRefreshUs) refresh_black(chain);
    UiFrame ui_frame = p.ui.frame(host_now_us(), session.view(), actions);
    ui_frame.changed |= snapshot_now;
    for (const Input& input : std::exchange(actions, {})) apply(input, chain, host_now_us());
    persist_periodic();
    auto record = session.tick(host_now_us(), ui_frame);
    if (!record) {
      failure = std::move(record.error());
      return false;
    }
    // La phase des vsyncs ne se nourrit que d'un vsync vu (acquisition qui a attendu l'écran), jamais de
    // l'heure de la présentation, que la boucle a elle-même choisie (A12-03).
    if (*record && (*record)->fresh) chain.live.vsync_note((*record)->vsync_us, p.screen.vblank_grid());
    if (*record && stats_sink) stats_sink->add(**record, host_now_us());
    // Rien de présenté (rien n'a changé, ou fenêtre cachée) : la FIFO n'impose pas le rythme.
    if (!*record) {
      const std::int64_t wait_us = idle_wait(p.ui, session);
      modal.during([&] { wait_loop(wait_us); });  // à la µs (6.7)
    }
    return true;
  }

  void run(std::optional<Refusal>& failure) {
    apply_auto();
    apply_floor();
    DisplayFollow follow(p, chain, session, screen_state, source_fps,
                         {.apply_auto = [this] { apply_auto(); }, .apply_floor = [this] { apply_floor(); }},
                         log_channel("app"), &LoopWake::push, &wake);
    if (p.display)
      log_channel("app")->info("VRR : {} · {}", p.display->vrr.value_or(false) ? "capable" : "non capable",
                               p.display->vrr_armed.value_or(false) ? "armé" : "non armé");
    // Sous Windows, la fenêtre tirée ou redimensionnée : la vidéo avance quand même (modal_repaint.h).
    ModalRepaint modal(ModalTurn{sleep_watch, pipeline, session, chain.live, p.screen, stats_sink});
    while (!session.finished() && !chain.reopen) {
      if (!tick_once(follow, modal, failure)) break;
    }
    screen_saver.want(false);
  }
};

// --- Mise en place et fin de la chaîne ---

PlaySettings prepare_settings(Player& p, const PlaySettings& settings, std::int64_t start_us,
                              bool start_paused) {
  // B31-03 : une perte du GPU pendant la préparation relance au départ demandé, pas à 0:00.
  p.stop_at(start_us, start_paused);
  std::vector<std::string> unavailable;
  PlaySettings resolved = within_engines(settings, p.engines, unavailable);
  const auto log = log_channel("app");
  for (const std::string& line : unavailable) log->warn("{}", line);
  // La pré-analyse des plans part avant la préparation des moteurs : elle a de l'avance quand l'image vient.
  if (p.shots != nullptr)
    open_shots_early(*p.shots, p.options.file, resolved, start_us, p.video,
                     content_peak_nits(p.screen.window()), p.options.sdr);
  return resolved;
}

Chain make_chain(Player& p, const ChainEngines& c, Session& session, Pipeline& pipeline,
                 const ChainColor& color, PlaySettings& settings) {
  p.ui.set_tracks(pipeline.tracks());
  SettingsChoices choices = chain_choices(p, c, color.auto_peak, color.source_hdr);
  fill_host_choices(choices, p.screen, p.paths, p.settings_path.parent_path());
  p.ui.set_settings(settings, choices, true);
  return Chain{.session = session,
               .screen = p.screen,
               .ui = p.ui,
               .pipeline = pipeline,
               .live = *color.live,
               .running = settings,
               .opened = c.opened,
               .auto_peak = color.auto_peak,
               .kept = p.kept,
               .file = p.options.file,
               .display = p.display,
               .header_text =
                   [&c](const PlaySettings& s) {
                     return std::format("{}{}{}", c.motion_label(s), s.hdr_native ? "HDR · " : "",
                                        c.span_label());
                   },
               .luts_dir = paths::luts(p.paths),
               .source_hdr = color.source_hdr,
               .kernels = c.backend->kernels(),
               .shots = p.shots,
               .shot_cuts = p.options.shot_cuts,
               .shot_plan = p.options.shot_plan,
               .anime_shots = p.options.anime_shots};
}

std::ofstream open_stats_file(const std::optional<std::filesystem::path>& path) {
  std::ofstream stats;
  if (path) {
    stats.open(*path);
    stats << stats_header();
  }
  return stats;
}

std::vector<Input> start_chain_session(Player& p, const ChainEngines& c, Session& session,
                                       const PlaySettings& settings, std::int64_t start_us) {
  if (p.began_us == 0) p.began_us = host_now_us();
  std::vector<Input> actions;  // vidée à chaque tour en s'appliquant, sinon rejouée sans fin
  // Les réglages en direct changés pendant la préparation (loading_settings.h).
  if (auto later = std::exchange(p.loading.live, {})) actions.emplace_back(ApplySettings{.settings = *later});
  session.begin(host_now_us());
  announce_chain_notices(p, c, start_us, session.view().duration_us);
  // Son : le volume de la barre et le délai des réglages valent dès la première image.
  session.command(Command{p.ui.controls().volume_command()});
  if (settings.audio_delay_ms != 0)
    session.command(cmd::SetAudioDelay{.delay_us = std::int64_t{settings.audio_delay_ms} * 1000});
  p.ui.controls().show_deferred(host_now_us());
  return actions;
}

DisplayState make_display_state(const Player& p) {
  return DisplayState{.known_hz = display_refresh_hz(p.screen.window()),
                      .known_period_us = display_period_us(p.screen.window()),
                      .vrr_armed = !p.options.no_vrr && p.display && p.display->vrr.value_or(false) &&
                                   p.display->vrr_armed.value_or(false)};
}

void log_chain_end(const Player& p, const ChainEngines& c, const Chain& chain, const Session& session,
                   const LateTelemetry& telemetry, const CadenceWatch& cadence,
                   const std::string& span_variant, std::int64_t bench_period_us) {
  const auto log = log_channel("app");
  log_summary(session);
  log->info("{}", cadence.summary());
  if (GpuTelemetry* const nvml = telemetry.get()) {
    // Énergie de la lecture : le compteur NVML relu au début et à la fin, à l'instant même (B11-14).
    const std::uint64_t energy_start_mj = telemetry.energy_start_mj();
    const std::uint64_t energy_end_mj = nvml->energy_mj(host_now_us());
    if (const auto per_frame =
            millijoules_per_frame(energy_start_mj, energy_end_mj, session.stats().new_frames))
      log->info("énergie : {:.1f} J, {:.1f} mJ par image neuve",
                static_cast<double>(energy_end_mj - energy_start_mj) / 1000.0, *per_frame);
  }
  if (p.options.bench_out) {
    write_bench_reading(*p.options.bench_out, gpu_facts(p.screen), session.stats(),
                        BenchChain{.level = static_cast<Tier>(p.options.bench_level.value_or(0)),
                                   .period_us = bench_period_us,
                                   .work_height = chain.running.work_height,
                                   .rife_model = chain.running.rife_model,
                                   .span_variant = span_variant,
                                   .engine = c.backend_name});
  }
  for (const std::string& refusal : session.refusals()) log->warn("{}", refusal);
}

std::optional<Reopen> resolve_chain_reopen(Player& p, const ChainEngines& c, Chain& chain,
                                           const Session& session, const Pipeline& pipeline,
                                           const GrowingFile& opened_file, std::optional<Refusal>& failure) {
  // Un étage arrêté sur un refus fatal : un échec, jamais une fin d'épisode (pas d'épisode suivant).
  if (!failure && session.failure()) failure = *session.failure();
  if (failure && p.options.bench_out)
    tell_bench_parent(
        {.event = "refusal", .code = std::string(name(failure->code)), .detail = failure->detail});
  plan_follow_up(p, chain, session, opened_file, failure);
  // B31-02 : un refus de l'étage GPU pendant la lecture (enqueue, mémoire) retire un étage ; la chaîne se
  // rouvre au même endroit sans lui, avec l'avis et « Réessayer ». Un appareil perdu reste une perte.
  if (failure && retreats(*failure, c) && retreat(p, c, *failure)) {
    failure.reset();
    chain.reopen = chain.running;
    chain.next_file.reset();
  }
  if (!chain.reopen || failure) return std::nullopt;
  Reopen reopen{.settings = *chain.reopen,
                .position_us = std::max<std::int64_t>(session.view().position_us, 0),
                .paused = session.paused() && !chain.next_file,
                .engines = chain.engines,
                .export_job = chain.export_job,
                .calibrate = chain.calibrate,
                .restart = chain.restart,
                .next_file = chain.next_file,
                .next_start_us = chain.next_start_us,
                .next_paused = chain.next_paused,
                .rederive = chain.rederive};
  reopen.settings.volume = p.ui.controls().volume();
  p.kept = chain.kept;  // la chaîne rouverte garde les raccourcis de séance (A08-04)
  p.audio_track = pipeline.tracks().audio_selected;
  p.subtitle_track = pipeline.tracks().subtitle_selected;
  return reopen;
}

void check_post_teardown_health(const ChainEngines& c, std::optional<Refusal>& failure) {
  // A31-16 : un refus fatal vu d'abord ailleurs (NVDEC au réveil, l'écran) sur un appareil mort : le backend
  // le dit, et la lecture se traite comme une perte du GPU (message, relance).
  if (!failure || failure->code == RefusalCode::DeviceLost) return;
  if (auto healthy = c.backend->kernels()->health();
      !healthy && healthy.error().code == RefusalCode::DeviceLost) {
    log_channel("app")->warn("{} : l'appareil est perdu ({})", failure->detail, healthy.error().detail);
    failure = std::move(healthy.error());
  }
}

// Le démontage qui suit se compte en secondes (jointure des fils, attente du GPU, moteurs) :
// fenêtre visible et figée, Windows la marque « Ne répond pas » au bout de cinq secondes. La croix la cache
// d'abord ; une réouverture montre « Chargement » au lieu d'une image qui ne répond plus.
void mask_before_teardown(Player& p, bool closing, bool reopening) {
  if (closing) {
    SDL_HideWindow(p.screen.window());
    SDL_SyncWindow(p.screen.window());
  } else if (reopening) {
    show_loading(p.screen, p.ui, i18n::ui_tr("Loading"));
  }
}

}  // namespace

// --- run_chain ---

std::expected<std::optional<Reopen>, Refusal> run_chain(Player& p, PlaySettings settings,
                                                        std::int64_t start_us, bool start_paused) {
  // --- Préparation des moteurs ---
  settings = prepare_settings(p, settings, start_us, start_paused);
  const PlayOptions options = options_for(p.options, settings);
  // Un étage refusé ou annulé laisse la vidéo jouer sans lui (décisions 6 et 10) ; le banc mesure la chaîne
  // demandée ou rien.
  const ResourcesAfterTeardown ring_release(p.screen);  // après le backend (A33-01), puis le relevé (C33-03)
  auto prepared = prepare_chain(p, settings, p.options.bench_out ? nullptr : p.stages);
  if (auto reopen = prepared ? std::nullopt
                             : stopped_preparation(p, prepared.error(), settings, start_us, start_paused))
    return reopen;
  if (!prepared) return std::unexpected(std::move(prepared.error()));
  if (!*prepared) {  // q ou la fenêtre fermée pendant la préparation des moteurs
    p.quit = true;
    return std::nullopt;
  }
  ChainEngines& c = **prepared;
  const ChainColor color = configure_hdr_and_live(p, settings, c);

  // --- Fichier et threads ---
  const PipelineConfig config = pipeline_config(p, settings, options.file, c);
  LoopWake wake{.event = loop_wake_event()};  // vit plus longtemps que la chaîne, qui l'appelle
  std::optional<Reopen> early_reopen;
  auto pipeline =
      open_chain_pipeline(p, settings, c, color.live, config, start_us, start_paused, early_reopen);
  if (!pipeline) return std::unexpected(std::move(pipeline.error()));
  if (!*pipeline) return early_reopen;
  (*pipeline)->inbox().set_waker(&LoopWake::push, &wake);
  const WriteWatch watching(p.screen, &LoopWake::push, &wake);  // 6.5

  // --- Session et chaîne ---
  const LateTelemetry telemetry(p.screen.device());  // ouverte sur son fil (C11-13)
  ChainStats chain_stats(*color.live, *c.backend->kernels(), c.interpolates(), std::string(c.motion_name()),
                         fps_of(p.video.frame_rate), &telemetry);
  SessionConfig session_config =
      make_session_config(p, settings, options, **pipeline, color, chain_stats, start_us);
  const std::int64_t bench_period_us = session_config.display_period_us;
  Session session(std::move(session_config), (*pipeline)->stages(), p.screen, (*pipeline)->clock());
  if (start_paused) session.command(cmd::Pause{});
  Chain chain = make_chain(p, c, session, **pipeline, color, settings);
  carry_session(chain, p.stages, p.dropped_subtitles, p.subtitle_track, p.manual_tracks);
  const auto flash_dims = link_flash_dims(p.screen, chain);
  apply_oled_care(chain, settings);

  // --- Écritures, boucle de main et fin ---
  std::ofstream stats = open_stats_file(options.stats);
  std::vector<Input> actions = start_chain_session(p, c, session, settings, start_us);
  // play.toml, la position et la mémoire de l'Auto s'écrivent sur leur thread, sans attendre le disque.
  LatestWriter writer;
  if (p.shots != nullptr) p.shots->writer = &writer;  // le cache des plans aussi
  std::optional<StatsSink> stats_sink;                // B32-04 : --stats s'écrit sur ce même fil
  if (stats.is_open()) stats_sink.emplace(stats, writer);
  const std::unique_ptr<ShotWork, void (*)(ShotWork*)> shots_writer(
      p.shots, [](ShotWork* shot_work) { shot_work->writer = nullptr; });
  DisplayState screen_state = make_display_state(p);
  const GrowingFile opened_file = probe_opened_file(p);
  announce_episodes(p, chain);
  std::optional<Refusal> failure;
  LoopRunner loop{.p = p,
                  .c = c,
                  .chain = chain,
                  .session = session,
                  .pipeline = **pipeline,
                  .writer = writer,
                  .stats_sink = stats_sink,
                  .wake = wake,
                  .screen_state = screen_state,
                  .keys = configured_keys(),
                  .actions = actions,
                  .source_fps = fps_of(p.video.frame_rate)};
  loop.run(failure);
  loop.finish_writes();
  p.quit = session.quit_asked();
  log_chain_end(p, c, chain, session, telemetry, loop.cadence, color.span_variant, bench_period_us);
  std::optional<Reopen> reopen = resolve_chain_reopen(p, c, chain, session, **pipeline, opened_file, failure);

  // --- Démontage ---
  // Ordre d'arrêt : slots, threads, moteur, backend (imports du ring), puis le ring (ring_release).
  p.stop_at(session.view().position_us, session.paused() || loop.lost_paused);  // C31-01 : relance en pause
  if (failure && failure->code == RefusalCode::DeviceLost && p.relaunch_on_loss)
    (void)ask_relaunch(p.paths, p.options.file, p.stopped_at_us, p.stopped_paused, RelaunchReason::GpuLost);
  const CloseWatch teardown(kTeardownLimit, exit_chain_stuck);
  session.end();
  p.screen.flush();
  mask_before_teardown(p, session.quit_asked() && !reopen, reopen.has_value());
  chain_stats.stop();  // son relevé lit les noyaux du backend, détruits par prepared->reset() (A08-02)
  pipeline->reset();
  check_post_teardown_health(c, failure);
  keep_gpu_profile(c.backend->kernels()->gpu_profile(), options.stats, p.options.bench_out);  // 0.2
  prepared->reset();
  if (failure) return std::unexpected(std::move(*failure));
  return reopen;
}

}  // namespace kirari::app::play
