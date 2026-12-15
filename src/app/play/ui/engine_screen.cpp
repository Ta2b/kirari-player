// L'assistant dans la fenêtre du lecteur (engine_screen.h) : boucle de l'écran, calibration, enregistrement
// des choix, intégration au système, ouverture du backend et changement de moteur pendant la lecture.
#include "app/play/ui/engine_screen.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_timer.h>

#include "app/play/bench/machine_calibration.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/screen/host_facts.h"
#include "app/play/session/scripted_input.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/system/default_player.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/wizard.h"
#include "app/play/ui/wizard_bench.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/gpu_tier.h"
#include "core/clock.h"
#include "core/keys.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
// --- Boucle de l'écran ---

namespace {

// L'assistant suit la souris : ~60 images par seconde tant qu'un événement vient d'arriver. Sans événement
// depuis une seconde, quatre images par seconde suffisent au texte et ne tiennent pas la carte éveillée
// (A25-15).
constexpr std::int32_t kWelcomeFrameMs = 16;
constexpr std::int32_t kWelcomeIdleFrameMs = 250;
constexpr std::int64_t kWelcomeIdleAfterUs = 1'000'000;

constexpr std::size_t usage(core::Usage u) {
  return static_cast<std::size_t>(u);
}

// La navigation au clavier de l'interface, le temps de l'écran (A25-14).
class KeyboardNav {
 public:
  explicit KeyboardNav(PlayerUi& ui) : ui_(ui) { ui_.set_keyboard_nav(true); }
  ~KeyboardNav() { ui_.set_keyboard_nav(false); }
  KeyboardNav(const KeyboardNav&) = delete;
  KeyboardNav& operator=(const KeyboardNav&) = delete;

 private:
  PlayerUi& ui_;
};

// L'écran jusqu'à « Commencer » ou « Annuler » ; rien si l'utilisateur quitte. Les touches d'essai
// (--keys) qui tombent pendant l'écran y sont pressées, comptées depuis son ouverture.
std::expected<std::optional<FirstRunView>, Refusal> welcome(
    PlaceboScreen& screen, PlayerUi& ui, FirstRunView view, const PlayOptions& options, std::size_t& next_key,
    SnapshotPlan& snapshot, int& furthest, const std::function<void(FirstRunView&)>& on_step) {
  const core::KeyMap& keys = configured_keys();
  const std::int64_t started = host_now_us();
  std::vector<Input> actions;
  std::size_t at = view.wizard.at;
  std::int64_t last_event_us = started;
  const KeyboardNav nav(ui);
  DeferredDrops drops;  // la vidéo d'un second lancement attend la fin de l'assistant (B29-04)
  while (!view.done && !view.cancelled) {
    // P3.3 : chaque « Suivant », « Passer » ou « Précédent » enregistre les choix faits jusque-là.
    if (view.wizard.at != at) {
      at = view.wizard.at;
      if (on_step) on_step(view);
    }
    for (; next_key < options.keys.size() && host_now_us() - started >= options.keys[next_key].first;
         ++next_key)
      press(options.keys[next_key].second, screen.window());
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      last_event_us = host_now_us();
      if (drops.keep(event)) continue;
      if (ui.handle(event, last_event_us, actions)) continue;
      if (auto input = input_of(event, keys)) actions.push_back(*input);
    }
    for (const Input& input : actions) {
      if (const auto* command = std::get_if<Command>(&input)) {
        if (std::holds_alternative<cmd::Quit>(*command)) {
          furthest = view.wizard.seen;
          return std::nullopt;
        }
      } else if (std::holds_alternative<ToggleFullscreen>(input)) {
        screen.set_fullscreen(!screen.fullscreen());
      } else if (std::holds_alternative<LeaveFullscreen>(input)) {
        screen.set_fullscreen(false);
      }
    }
    actions.clear();
    snapshot.maybe(screen, started);
    if (auto shown = screen.show(ShowRequest{.ui = ui.welcome(host_now_us(), view)}); !shown)
      return std::unexpected(std::move(shown.error()));
    // Une image toutes les 16 ms (250 ms au repos), plus tôt si un événement arrive.
    const bool scripted = next_key < options.keys.size() || snapshot.path.has_value();
    (void)SDL_WaitEventTimeout(nullptr, welcome_wait_ms(host_now_us() - last_event_us, scripted));
  }
  return view;
}

}  // namespace

std::int32_t welcome_wait_ms(std::int64_t since_event_us, bool scripted) {
  return scripted || since_event_us < kWelcomeIdleAfterUs ? kWelcomeFrameMs : kWelcomeIdleFrameMs;
}

namespace {

// « Laptop GPU » depuis les RTX 30, « with Max-Q Design » sur les portables RTX 20 (A37-04).
bool laptop_gpu(std::string_view name) {
  return name.find("Laptop") != std::string_view::npos || name.find("Max-Q") != std::string_view::npos;
}

}  // namespace

// --- Calibration ---

namespace {

// Les essais de la calibration sur l'écran de cette fenêtre, dans le dossier des données.
BenchPlan screen_bench_plan(PlaceboScreen& screen, const PlayerPaths& paths,
                            const std::filesystem::path& data_dir) {
  return BenchPlan{.executable = paths.executable,
                   .video = data_dir / std::string(kBenchClipName),
                   .work_dir = calibration_work_dir(data_dir),
                   .data = data_dir,
                   .display_width = display_width(screen.window()),
                   .display_height = display_height(screen.window()),
                   .display_hdr = screen.hdr_output(),
                   .display_hz = display_refresh_hz(screen.window()),
                   .matrices = matrix_units(gpu_facts(screen))};
}

}  // namespace

// La calibration de la machine de l'assistant (machine_calibration.h) sur son thread : l'utilisateur ne voit
// qu'une barre de chargement. Rien si la fenêtre se ferme ; une calibration annulée ou qui échoue rend base
// tel quel (A25-06) : l'Auto estimé au premier lancement, la chaîne Personnalisée de qui refait le banc.
std::optional<PlaySettings> calibrate_on_screen(PlaceboScreen& screen, PlayerUi& ui, const PlayerPaths& paths,
                                                const std::filesystem::path& data_dir, PlaySettings base) {
  const auto log = log_channel("app");
  struct Shared {
    std::mutex mutex;
    float fraction = 0.0F;
    std::int64_t changed_us = 0;  // quand fraction a bougé
    BenchProgress progress;       // la note d'une construction de moteur (bench_steps.h)
    std::optional<std::expected<MachineCalibration, Refusal>> result;
  };
  auto shared = std::make_shared<Shared>();
  BenchPlan plan = screen_bench_plan(screen, paths, data_dir);
  plan.shown = &shared->progress;  // vit autant que shared, que le thread garde
  shared->changed_us = host_now_us();
  const int height = plan.display_height;
  const Tier tier = estimate_tier(gpu_facts(screen)).tier;
  auto worker =
      start_thread("calibration", ThreadReport([shared](const Refusal& refusal) {
                     const std::scoped_lock lock(shared->mutex);
                     if (!shared->result) shared->result = std::unexpected(refusal);
                   }),
                   [shared, plan, base, height, tier](const std::stop_token& stop, const ThreadReport&) {
                     auto done = calibrate_machine(plan, base, height, tier, stop, [shared](float fraction) {
                       const std::scoped_lock lock(shared->mutex);
                       shared->fraction = fraction;
                       shared->changed_us = host_now_us();
                     });
                     const std::scoped_lock lock(shared->mutex);
                     shared->result = std::move(done);
                   });
  if (!worker) {
    log->warn("calibration de la machine : {}", worker.error().detail);
    return base;
  }
  const AwakeWhile awake;  // jusqu'à vingt minutes sans toucher à rien
  bool watch_now = false;
  bool show_failed = false;  // l'échec de l'affichage est déjà journalisé
  std::vector<Input> ignored;
  DeferredDrops drops;  // la vidéo d'un second lancement attend la fin de la calibration (B29-04)
  while (true) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (drops.keep(event)) continue;
      if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
        worker->request_stop();
        return std::nullopt;
      }
      (void)ui.handle(event, host_now_us(), ignored);  // le bouton « Annuler et regarder »
    }
    ignored.clear();
    // P3.10 : la calibration abandonnée garde les réglages d'avant (ceux de l'assistant au premier
    // lancement).
    if (watch_now) {
      worker->request_stop();
      log->info("calibration de la machine annulée : réglages inchangés");
      return base;
    }
    PrepareView view;
    {
      const std::scoped_lock lock(shared->mutex);
      if (shared->result) break;
      // P3.13 : la barre avance aussi pendant un essai long (une construction), sans atteindre l'étape
      // suivante.
      const double waited = static_cast<double>(host_now_us() - shared->changed_us) / 1e6;
      const std::string building = shared->progress.get().note;
      view = PrepareView{.label = building.empty() ? i18n::ui_tr("Calibrating this machine")
                                                   : i18n::ui_tr("Calibrating this machine") +
                                                         i18n::Translated::data(" · " + building),
                         .fraction = creeping_fraction(shared->fraction, waited),
                         .watch_now = &watch_now};
    }
    if (auto shown = screen.show(ShowRequest{.ui = ui.preparation(host_now_us(), view)}); !shown) {
      // Le GPU perdu (TDR, veille) : inutile de calibrer plus longtemps, les essais en cours sont arrêtés et
      // la lecture, qui voit la même perte, relance le lecteur. Toute autre erreur ne se journalise qu'une
      // fois au lieu de dix par seconde.
      if (shown.error().code == RefusalCode::DeviceLost) {
        worker->request_stop();
        log->warn("calibration de la machine : GPU perdu ({}) ; réglages inchangés", shown.error().detail);
        return base;
      }
      if (!show_failed) log->warn("calibration de la machine : {}", shown.error().detail);
      show_failed = true;
    } else {
      show_failed = false;
    }
    (void)SDL_WaitEventTimeout(nullptr, 100);
  }
  const std::scoped_lock lock(shared->mutex);
  if (!*shared->result) {
    log->warn("calibration de la machine : {} ; réglages inchangés", shared->result->error().detail);
    ui.controls().defer(i18n::ui_tr("Machine calibration failed: settings unchanged (see log)"));
    return base;
  }
  // Auto calibré : le lecteur relit les bornes mesurées (calibration.toml) et refait la chaîne pour chaque
  // vidéo ; la chaîne mesurée, ses modèles compris, reste écrite pour qui repasse en Personnalisé.
  PlaySettings calibrated =
      candidate_settings((*shared->result)->chosen, std::move(base), (*shared->result)->models);
  calibrated.preset = Preset::Auto;
  // Le résultat se dit (chaîne retenue, cadence, ce qui a été abaissé) au lieu de rester au journal.
  const std::string notice = calibration_notice(**shared->result);
  log->info("calibration de la machine : {}", notice);
  ui.controls().defer(i18n::Translated::data(notice));
  return calibrated;
}

// --- Choix de l'assistant, enregistrement et intégration ---

namespace {

// Ce que l'assistant dit de cet hôte : l'écran, et s'il s'agit d'un portable (A25-03).
std::string display_text(int height, double hertz) {
  if (height <= 0) return {};
  // Une fréquence non lue (0) n'est pas dite : « 0 Hz » se lirait comme un écran éteint.
  return hertz > 0.0 ? i18n::tr_format("Display {}p · {:.0f} Hz", height, hertz)
                     : i18n::tr_format("Display {}p", height);
}

void host_notes(FirstRunView& view, const GpuFacts& gpu, SDL_Window* window) {
  view.laptop = laptop_gpu(gpu.name);
  const int height = display_height(window);
  if (height > 0) view.display_line = display_text(height, display_refresh_hz(window));
}

// L'assistant part des réglages en place dès que play.toml existe : repris en route (P3.3), relancé par
// --first-run ou depuis les paramètres (A25-09). Chaque « Suivant » récrit play.toml avec les écrans pas
// encore vus : partis des défauts, ils effaceraient « Jamais » ou la langue audio d'un poste déjà réglé.
void start_from_saved(Wizard& wizard, const std::filesystem::path& play_path) {
  std::error_code missing;
  if (!std::filesystem::exists(play_path, missing)) return;
  if (auto play = load_settings(play_path)) resume_choices(wizard, *play);
}

// Les réglages d'avant l'assistant, gardés quand il commence au premier écran (pas quand il reprend en
// route : la copie de son vrai début reste) ; Général > Application > Avancé les reprend.
void keep_before_wizard(const std::filesystem::path& play_path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(play_path, error)) return;
  const std::filesystem::path copy = paths::play_before_wizard(play_path.parent_path());
  std::filesystem::copy_file(play_path, copy, std::filesystem::copy_options::overwrite_existing, error);
  if (error) log_channel("app")->warn("assistant : réglages d'avant non gardés ({})", error.message());
}

// « Ouvrir avec » et le lecteur par défaut, sur un thread, la fenêtre pompée (A25-07) : sous Linux
// update-desktop-database et xdg-mime prennent jusqu'à des dizaines de secondes sur un disque lent, et KDE
// proposerait de tuer la fenêtre figée.
void integrate(const PlayerPaths& paths, const Wizard& wizard, core::Settings& engines) {
  const auto log = log_channel("app");
  const PlayerPlace place = place_of(paths);
  // Une fois, sans confirmation (elle ajoute une entrée, ne prend la place de personne).
  std::optional<std::string> just_registered;
  if (!engines.open_with_registered) {
    if (auto registered = run_pumped<std::string>("open-with", [place] { return register_player(place); })) {
      engines.open_with_registered = true;
      log->info("Ouvrir avec : {}", *registered);
      just_registered = std::move(*registered);
    } else {
      log->warn("Ouvrir avec : {}", registered.error().detail);
    }
  }
  // Lecteur par défaut demandé à l'écran Finitions (P3.18).
  if (!make_default_requested(wizard)) return;
  // Inscrit à l'instant : le lecteur par défaut ne le réinscrit pas (A25-07).
  const auto make_default = [place, just_registered] {
    return just_registered ? default_once_registered(*just_registered) : choose_as_default(place);
  };
  if (auto made = run_pumped<std::string>("default-player", make_default))
    log->info("lecteur par défaut : {}", *made);
  else
    log->warn("lecteur par défaut : {}", made.error().detail);
}

// La langue change en direct à l'écran Bienvenue : les textes déjà faits sont refaits dans la nouvelle
// (B25-02). Les données (carte, moteurs, niveau, écran) sont copiées ici, la vue partant ailleurs.
std::function<void(FirstRunView&)> retranslation(GpuFacts gpu, EnginesHere here, core::Settings saved,
                                                 Tier tier, int height, double hertz) {
  return [gpu = std::move(gpu), here, saved = std::move(saved), tier, height, hertz](FirstRunView& shown) {
    const FirstRunView fresh = first_run_view(gpu, here, saved);
    shown.gpu = fresh.gpu;
    for (EngineRow& row : shown.engines) {
      const auto same =
          std::ranges::find(fresh.engines, row.offer.id, [](const EngineRow& r) { return r.offer.id; });
      if (same != fresh.engines.end()) row.status = same->status;
    }
    shown.tier_line = i18n::tr_format("Estimated level: {}", tier_label(tier));
    shown.tier_detail = std::string(tier_summary(tier));
    shown.display_line = display_text(height, hertz);
  };
}

// P3.3 : ce que l'assistant a choisi jusque-là, écrit à chaque « Suivant », « Passer » ou « Précédent ».
void save_wizard_progress(const std::filesystem::path& engines_path, const std::filesystem::path& play_path,
                          const FirstRunView& shown, core::Settings& engines) {
  const auto log = log_channel("app");
  const Wizard& wizard = shown.wizard;
  PlaySettings saved;
  if (auto play = load_settings(play_path)) saved = std::move(*play);
  if (auto written = save_settings(play_path, wizard_play_settings(wizard, std::move(saved))); !written)
    log->warn("{}", written.error().detail);
  engines.first_run_step = std::max(engines.first_run_step, wizard.seen);
  if (auto written = core::save_settings(engines_path, engines); !written)
    log->warn("{}", written.error().detail);
}

// L'écran du banc : lancé en y arrivant, borné par les goûts, sur les réglages choisis jusque-là (la
// stabilité et le grade jouent pendant les essais) ; arrêté quand on le quitte avant sa fin.
void follow_bench(const EngineScreen& s, FirstRunView& shown, const std::filesystem::path& play_path,
                  Tier tier) {
  const Wizard& wizard = shown.wizard;
  if (current(wizard) != WizardStep::Bench) {
    if (shown.bench) shown.bench->cancel();
    return;
  }
  if (!bench_wanted(wizard)) {
    shown.bench.reset();
    return;
  }
  PlaySettings base;
  if (auto play = load_settings(play_path)) base = std::move(*play);
  base = wizard_play_settings(wizard, std::move(base));
  const std::filesystem::path data_dir = play_path.parent_path();
  BenchPlan plan = screen_bench_plan(s.screen, s.paths, data_dir);
  const int height = plan.display_height;
  shown.bench = std::make_shared<WizardBench>(std::move(plan), height, tier);
  shown.bench->start(base, calibration_wish(wizard));
}

// La calibration finie de l'assistant ; rien s'il n'a pas mesuré, a été annulé ou a échoué.
std::optional<MachineCalibration> wizard_calibration(const FirstRunView& view) {
  if (!view.bench || skipped(view.wizard, WizardStep::Bench)) return std::nullopt;
  auto result = view.bench->result();
  if (!result) return std::nullopt;
  if (!*result) {
    log_channel("app")->warn("assistant, banc : {} ; l'estimation reste", result->error().detail);
    return std::nullopt;
  }
  return std::move(**result);
}

// La fin de l'assistant : réglages (l'Auto calibré, ou estimé pour la carte) et inscription.
void finish_wizard(const EngineScreen& s, const FirstRunView& view, core::Settings& engines,
                   const std::filesystem::path& play_path, Tier tier) {
  const auto log = log_channel("app");
  const Wizard& wizard = view.wizard;
  engines = wizard_settings(std::move(engines));
  PlaySettings chosen_play;
  if (auto play = load_settings(play_path)) chosen_play = std::move(*play);
  const std::optional<MachineCalibration> calibration = wizard_calibration(view);
  chosen_play =
      settings_after_bench(wizard, wizard_play_settings(wizard, std::move(chosen_play)), calibration, tier,
                           calibration && view.bench->flicker_dropped(), matrix_units(gpu_facts(s.screen)));
  if (calibration) log->info("calibration de la machine : {}", calibration_notice(*calibration));
  integrate(s.paths, wizard, engines);
  for (const std::string& line : wizard_summary(wizard)) log->info("assistant : {}", line);
  if (auto written = save_settings(play_path, chosen_play); !written) log->warn("{}", written.error().detail);
  if (auto written = core::save_settings(s.engines_path, engines); !written)
    log->warn("{}", written.error().detail);
}

}  // namespace

// --- L'assistant ---

std::expected<bool, Refusal> run_engine_screen(const EngineScreen& s, core::Settings& engines,
                                               bool during_playback, std::size_t& next_key,
                                               SnapshotPlan& snapshot) {
  const auto log = log_channel("app");
  const GpuFacts gpu = gpu_facts(s.screen);
  log->info("assistant : {}", gpu_line(gpu));
  // La langue d'avant l'assistant : choisie à l'écran Bienvenue, appliquée en direct, elle revient si l'on
  // annule (B25-03).
  const i18n::Language language_before = i18n::language();
  const EnginesHere here = engines_here(s.paths);
  FirstRunView view = first_run_view(gpu, here, engines);
  const std::filesystem::path play_path = paths::play_settings(s.engines_path.parent_path());
  view.during_playback = during_playback;
  const TierEstimate estimate = estimate_tier(gpu);
  const bool from_start = s.options.first_run || s.restart_wizard;
  view.facts.hdr_display = s.screen.hdr_output();  // « Couleurs HDR » n'est proposé qu'à un écran en HDR
  view.wizard = begin_wizard(view.facts, from_start ? 0 : engines.first_run_step);
  view.tier_line = i18n::tr_format("Estimated level: {}", tier_label(estimate.tier));
  view.tier_detail = std::string(tier_summary(estimate.tier));
  host_notes(view, gpu, s.screen.window());
  view.retranslate = retranslation(gpu, here, engines, estimate.tier, display_height(s.screen.window()),
                                   display_refresh_hz(s.screen.window()));
  start_from_saved(view.wizard, play_path);
  if (view.wizard.at == 0) keep_before_wizard(play_path);
  const auto on_step = [&](FirstRunView& shown) {
    if (!during_playback) save_wizard_progress(s.engines_path, play_path, shown, engines);
    follow_bench(s, shown, play_path, estimate.tier);
  };
  int furthest = engines.first_run_step;
  auto chosen_view =
      welcome(s.screen, s.ui, std::move(view), s.options, next_key, snapshot, furthest, on_step);
  if (!chosen_view) return std::unexpected(std::move(chosen_view.error()));
  if (!*chosen_view) {
    // Fermé en route : l'assistant reprendra après le dernier écran vu.
    if (!during_playback && furthest > engines.first_run_step) {
      engines.first_run_step = furthest;
      if (auto written = core::save_settings(s.engines_path, engines); !written)
        log->warn("{}", written.error().detail);
    }
    return false;
  }
  if ((*chosen_view)->cancelled) {
    i18n::set_language(language_before);
    return true;
  }
  engines = settings_after(**chosen_view, engines);
  finish_wizard(s, **chosen_view, engines, play_path, estimate.tier);
  log->info("moteurs choisis : {}", chosen_line(engines));
  return true;
}

// --- Bibliothèque du backend ---

std::vector<std::filesystem::path> backend_candidates(const PlayerPaths& paths) {
  std::vector<std::filesystem::path> out;
  for (const std::filesystem::path& backend : paths.backends) {
    if (engine_of_library(backend)) out.push_back(backend);
  }
  return out;
}

std::vector<core::EngineId> installed_switchable(const PlayerPaths& paths) {
  std::vector<std::filesystem::path> present = backend_candidates(paths);
  std::error_code error;
  std::erase_if(present,
                [&](const std::filesystem::path& path) { return !std::filesystem::exists(path, error); });
  return switchable_engines(present);
}

std::expected<std::shared_ptr<BackendLibrary>, Refusal> open_backend(const PlayerPaths& paths,
                                                                     const core::Settings& engines,
                                                                     const gpu::BackendInit& probe) {
  const std::vector<std::filesystem::path> candidates = preferred_first(backend_candidates(paths), engines);
  // Charger un backend et créer l'instance d'essai peut prendre plusieurs secondes : sur un thread, la
  // fenêtre pompée (P2.12).
  // Des copies : la croix laisse ce thread à son sort, l'appelant rend la main (pumped_task.h).
  auto library = run_pumped<std::shared_ptr<BackendLibrary>>(
      "backend", [within = backends_within(candidates, engines), probe] {
        return BackendLibrary::choose(within, probe);
      });
  // Un moteur préféré qui refuse l'appareil laisse sa place sans bruit : sa raison va au journal.
  if (library) note_engine_facts(core::to_utf8((*library)->path().filename()), (*library)->passed_over());
  if (library && !(*library)->passed_over().empty())
    log_channel("app")->warn("moteurs : refus avant {} :{}", core::to_utf8((*library)->path().filename()),
                             (*library)->passed_over());
  return library;
}

// --- Changement de moteur pendant la lecture ---

std::expected<bool, Refusal> handle_engine_change(Player& p, const EngineChange& request) {
  const auto log = log_channel("app");
  const EngineScreen screen{.screen = p.screen,
                            .ui = p.ui,
                            .options = p.options,
                            .paths = p.paths,
                            .engines_path = paths::engine_settings(p.settings_path.parent_path()),
                            .restart_wizard = true};
  const auto* use = std::get_if<UseEngine>(&request);
  if (use != nullptr) {
    p.engines = using_engine(std::move(p.engines), use->id);
    if (auto written = core::save_settings(screen.engines_path, p.engines); !written)
      log->warn("{}", written.error().detail);
  } else {
    auto shown = run_engine_screen(screen, p.engines, true, p.next_key, p.snapshot);
    if (!shown) return std::unexpected(std::move(shown.error()));
    if (!*shown) return false;
  }
  show_loading(p.screen, p.ui, i18n::ui_tr("Loading the engine"));
  const gpu::BackendInit probe{
      .render = &p.screen.device(), .cache_dir = p.paths.engines, .log = backend_log()};
  auto library = open_backend(p.paths, p.engines, probe);
  if (!library) {
    if (library.error().code == RefusalCode::DeviceLost || library.error().code == RefusalCode::Cancelled)
      return std::unexpected(std::move(library.error()));
    log->warn("moteurs : {} ; {} reste en service", library.error().detail,
              core::to_utf8(p.library->path().filename()));
    p.notice = i18n::ui_tr("Engine unchanged: no other one opens (see log)");
    return true;
  }
  p.library = std::move(*library);
  log->info("moteurs : {}", core::to_utf8(p.library->path().filename()));
  const std::optional<core::EngineId> now = engine_of_library(p.library->path());
  const std::string name =
      now ? std::string(engine_label(*now)) : core::to_utf8(p.library->path().filename());
  if (use != nullptr && now != use->id) {
    // CUDA refusé sur une carte qui n'est pas NVIDIA alors qu'une RTX est dans le poste (portable à deux
    // cartes) : la cause se dit, avec où la changer (B37-01).
    const auto cards = p.screen.device_names();
    const bool rtx_elsewhere =
        use->id == core::EngineId::Cuda && gpu_facts(p.screen).vendor != GpuVendor::Nvidia &&
        std::ranges::any_of(cards, [](const std::string& card) { return card.contains("RTX"); });
    p.notice = rtx_elsewhere ? i18n::ui_tr_format(
                                   "{} does not open on this GPU: choose the NVIDIA card in "
                                   "Settings > Video > General ({} stays active)",
                                   engine_label(use->id), name)
                             : i18n::ui_tr_format("{} does not open on this GPU: {} stays active",
                                                  engine_label(use->id), name);
  } else {
    p.notice = i18n::ui_tr_format("Engine: {}", name);
  }
  return true;
}

std::string fallback_note(const core::Settings& engines, const std::filesystem::path& library,
                          const GpuFacts& gpu, std::optional<RefusalCode> refused) {
  const std::optional<core::EngineId> preferred = engines.preferred[usage(core::Usage::Upscale)];
  const std::optional<core::EngineId> in_use = engine_of_library(library);
  if (!preferred || !in_use || preferred == in_use) return {};
  if (*preferred == core::EngineId::Cuda) {
    if (const std::string problem = cuda_driver_problem(gpu); !problem.empty())
      return i18n::tr_format("{}: {} replaces it.", problem, engine_label(*in_use));
  }
  // C31-04 : le pilote refusé par le runtime du moteur (cudaErrorInsufficientDriver) : le geste qui aide.
  if (refused == RefusalCode::SdkRejected)
    return i18n::tr_format("{} needs a newer graphics driver: update it. {} replaces it until then.",
                           engine_label(*preferred), engine_label(*in_use));
  return i18n::tr_format("{} is chosen but does not open on this GPU (see log): {} replaces it.",
                         engine_label(*preferred), engine_label(*in_use));
}

}  // namespace kirari::app::play
