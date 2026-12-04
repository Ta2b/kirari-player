// L'écran d'accueil (home_screen.h) : boîte « Ouvrir une vidéo », ce que le menu propose sans vidéo,
// fichiers déposés sur la fenêtre, et la boucle de l'accueil.
#include "app/play/ui/home_screen.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL_dialog.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_video.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/engines/drba_model.h"
#include "app/play/engines/engine_install.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/engines/gmfss_model.h"
#include "app/play/engines/span_auto.h"
#include "app/play/engines/span_int8.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_setup.h"
#include "app/play/live/chain_stats.h"
#include "app/play/player/latest_writer.h"
#include "app/play/player/model_lookup.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/single_instance.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/wayland_activation.h"
#include "app/play/session/input.h"
#include "app/play/session/scripted_input.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/save_failure.h"
#include "app/play/settings/settings_options.h"
#include "app/play/system/default_player.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_idle.h"
#include "app/play/ui/home_recent.h"
#include "app/play/ui/menu/chain_choices.h"
#include "app/play/ui/menu/host_choices.h"
#include "audio/devices.h"
#include "chain/plan/gmfss_engine.h"
#include "chain/plan/model_choice.h"
#include "core/clock.h"
#include "core/engines.h"
#include "core/keys.h"
#include "core/log.h"
#include "prepare/utf8.h"

namespace kirari::app::play {

// --- Boîte « Ouvrir une vidéo » ---

namespace {

template <class... F>
struct Overloaded : F... {
  using F::operator()...;
};

constexpr std::size_t usage(core::Usage u) {
  return static_cast<std::size_t>(u);
}

// Les filtres de la boîte « Ouvrir une vidéo » : SDL les lit jusqu'à la réponse, d'où le static. Les
// extensions sont celles de video_extensions() (P3.85).
const std::array<SDL_DialogFileFilter, 2> kVideoFiltersEn{{
    {.name = "Videos", .pattern = video_dialog_pattern()},
    {.name = "All files", .pattern = "*"},
}};
const std::array<SDL_DialogFileFilter, 2> kVideoFiltersFr{{
    {.name = "Vidéos", .pattern = video_dialog_pattern()},  // i18n-ok : le filtre de la boîte suit la langue
    {.name = "Tous les fichiers", .pattern = "*"},          // i18n-ok
}};
const std::array<SDL_DialogFileFilter, 2>& video_filters() {
  return i18n::language() == i18n::Language::French ? kVideoFiltersFr : kVideoFiltersEn;
}

// La réponse de la boîte, rendue par SDL sur un autre thread selon le système. Partagée avec le
// rappel : l'accueil peut se fermer avant elle.
class FilePick {
 public:
  bool open() const {
    const std::scoped_lock lock(mutex_);
    return open_;
  }
  std::optional<std::filesystem::path> take() {
    const std::scoped_lock lock(mutex_);
    return std::exchange(chosen_, std::nullopt);
  }

  // Une boîte à la fois, ouverte depuis la fenêtre du lecteur, dans le dossier des vidéos.
  static void show(const std::shared_ptr<FilePick>& pick, SDL_Window* window) {
    {
      const std::scoped_lock lock(pick->mutex_);
      if (pick->open_) return;
      pick->open_ = true;
    }
    const char* videos = SDL_GetUserFolder(SDL_FOLDER_VIDEOS);
    pick->start_in_ = videos != nullptr ? videos : "";
    SDL_ShowOpenFileDialog(&FilePick::answered, new std::shared_ptr<FilePick>(pick), window,
                           video_filters().data(), static_cast<int>(video_filters().size()),
                           pick->start_in_.empty() ? nullptr : pick->start_in_.c_str(), false);
  }

 private:
  static void SDLCALL answered(void* userdata, const char* const* files, int /*filter*/) {
    const std::unique_ptr<std::shared_ptr<FilePick>> owner(static_cast<std::shared_ptr<FilePick>*>(userdata));
    FilePick& pick = **owner;
    const std::scoped_lock lock(pick.mutex_);
    pick.open_ = false;
    if (files == nullptr) {
      log_channel("app")->warn("Ouvrir une vidéo : {}", SDL_GetError());
    } else if (files[0] != nullptr) {
      pick.chosen_ = prepare::path_from_utf8(files[0]);
    }
  }

  mutable std::mutex mutex_;
  bool open_ = false;
  std::optional<std::filesystem::path> chosen_;
  std::string start_in_;
};

// --- Réglages et menu sans vidéo ---

// Les réglages que l'accueil prend, et leur langue tout de suite : l'image suivante est dans la nouvelle. Par
// valeur : une référence au paramètre rendue survivrait mal à un temporaire.
PlaySettings with_language(PlaySettings wanted) {
  i18n::set_language(interface_language(wanted.language));
  return wanted;
}

// Le SPAN natif présumé comme le FP8, sur une RTX 40 ou 50 avec le module TensorRT : il offre le cran
// Qualité ; le moteur le confirme à l'ouverture d'une vidéo.
bool native_span_here(const HomeScreen& h, bool tensorrt) {
  const GpuFacts gpu = gpu_facts(h.screen);
  return h.options.span_native && tensorrt && gpu.vendor == GpuVendor::Nvidia &&
         span_native_presumed(gpu.name);
}

// Le moteur effectif n'est connu qu'à l'ouverture : celui que la règle du plan présume (gmfss_engine.h).
bool home_gmfss_supported(const HomeState& st, const SpanFp8Facts& facts) {
  return gmfss_runs_on(gmfss_engine({.vendor = facts.vendor,
                                     .tensorrt_present = facts.tensorrt_present,
                                     .tensorrt_chosen = chosen(st.engines, core::EngineId::TensorRt)}));
}

// Ce que le menu propose sans vidéo ouverte : les modèles et les moteurs du poste, la source type.
SettingsChoices home_choices(const HomeScreen& h, const HomeState& st, const PlaySettings& running) {
  const auto model = choose_model(h.options, h.paths.home, running, h.paths.models);
  std::optional<ModelChoice> rife;
  if (auto found = choose_rife_model(h.options, h.paths.home, running, rife_preference(gpu_facts(h.screen)),
                                     h.paths.models))
    rife = std::move(*found);
  const std::vector<std::filesystem::path> places = motion_model_dirs(h.paths, rife, h.options.gmfss_dir);
  const std::optional<DrbaModel> drba_file = find_distil_drba(places);
  const bool drba = drba_file.has_value();
  // Sans moteur chargé, le FP8 se présume d'après le nom de la carte, avec la règle du moteur : TensorRT le
  // calcule dès Ada (sm 8.9), pas sur une RTX 20 ou 30 (A37-02) ni 50 (B08-07) ; Vulkan sur une RDNA 4. Le
  // moteur le confirme à l'ouverture.
  const bool rdna4 = gpu_facts(h.screen).vendor == GpuVendor::Amd && rdna4_presumed(gpu_facts(h.screen).name);
  const bool fp8_engine =
      rdna4 || (gpu_facts(h.screen).vendor == GpuVendor::Nvidia && gpu_facts(h.screen).tensor_cores &&
                fp8_presumed(gpu_facts(h.screen).name));
  // Le mode Performance de SPAN (noyaux CUTLASS) : une RTX 40 (Ada, 8.9, portable compris : le nom de la
  // carte le dit, « RTX 4050 Laptop GPU » comme « RTX 4070 Ti ») et le module TensorRT, ou une RDNA 4 sous
  // Vulkan ; le moteur le confirme à l'ouverture d'une vidéo.
  const SpanFp8Facts fp8_facts{
      .backend_name = tensorrt_backend_present(h.catalog, h.paths) ? "tensorrt" : "vulkan",
      .gpu_name = gpu_facts(h.screen).name,
      .vendor = gpu_facts(h.screen).vendor,
      .tensorrt_present = tensorrt_backend_present(h.catalog, h.paths),
      .capability = rdna4 || (gpu_facts(h.screen).vendor == GpuVendor::Nvidia &&
                              span_fp8_presumed(gpu_facts(h.screen).name) &&
                              tensorrt_backend_present(h.catalog, h.paths))};
  const bool gmfss_supported = home_gmfss_supported(st, fp8_facts);
  GmfssMenuProbe probe;
  const GmfssAvailability gmfss = gmfss_supported ? probe.read(places) : GmfssAvailability{};
  const std::int64_t period = display_period_us(h.screen.window());
  const std::optional<DisplayFacts> display = window_display(h.screen.window());
  SettingsChoices choices{
      .models = model ? model->available : std::vector<std::string>{},
      .default_model = model ? model->default_name : std::string(),
      .source_width = kHomeSource.width,
      .source_height = kHomeSource.height,
      .source_fps = kHomeSource.fps,
      .source_rate = media::Rational{.num = 24000, .den = 1001},
      .display_hz = period > 0 ? 1e6 / static_cast<double>(period) : 0.0,
      .rife_available = rife.has_value() || drba,
      .span_tiers = model
                        ? span_tiers(model->path, paths::derived_models(h.paths), fp8_engine,
                                     fp8_facts.capability,  // les noyaux CUTLASS se présument sur une RTX 40
                                     native_span_here(h, fp8_facts.tensorrt_present))
                        : TierSupport{},
      .rife_tiers = rife ? sibling_tiers(rife->path, fp8_engine) : TierSupport{},
      .drba_tiers = drba_file ? sibling_tiers(drba_file->path, fp8_engine) : TierSupport{},
      .distil_drba_available = drba,
      .gmfss_available = gmfss.available,
      .rife_loaded = false,
      .rife_models = rife ? rife->available : std::vector<std::string>{},
      .default_rife_model = rife ? rife->default_name : std::string(),
      .rife_folder = places.empty() ? std::string() : prepare::utf8_path(places.front()),
      .refresh_motion_models = motion_models_refresh(h.options, h.paths, gpu_facts(h.screen), fp8_engine,
                                                     gmfss_supported, std::move(probe)),
      .hdr_output = hdr_wanted(running.hdr_mode, h.options.sdr, content_peak_nits(h.screen.window())),
      .auto_peak = auto_peak_nits(content_peak_nits(h.screen.window())),
      .engines = engine_badges(h.paths.engines, {}),
      .chosen_engines = chosen_line(st.engines),
      .engine_in_use = st.engines.preferred[usage(core::Usage::Upscale)],
      .display_text = display ? describe(*display) : std::string(i18n::tr("EDID unreadable: OLED unknown")),
      .source_file = {},
      .display_height = display_height(h.screen.window()),
      .span_prepare = {.note =
                           i18n::tr("Open a video: the player prepares Performance mode on its frames.")}};
  // Vidéo > Général sans vidéo ouverte : la carte, sa tranche, les sorties son, comme en lecture.
  fill_host_choices(choices, h.screen, h.paths, h.catalog, h.settings_path.parent_path());
  return choices;
}

// Les réglages que la lecture prendra : play.toml, puis les options de la ligne de commande.
PlaySettings home_settings(const HomeScreen& h, const PlaySettings& base) {
  return settings_for(base, h.options);
}

// Quelque chose avance sans événement et se regarde : l'accueil garde son rythme plein (home_idle.h).
bool home_busy(const HomeScreen& h, const HomeView& view) {
  const bool scripted = !h.options.keys.empty() || h.options.snapshot.has_value();
  return scripted || view.dialog_open || h.ui.controls().toast(host_now_us()).has_value();
}

// L'écran des moteurs depuis l'accueil, ou l'assistant en entier pour « Relancer l'assistant »
// (A24-24). L'assistant écrit play.toml : st.saved le relit, sans quoi
// l'accueil réécrirait par-dessus ses réglages d'avant. Rend faux quand la fenêtre se ferme.
bool home_engines(const HomeScreen& h, HomeState& st, bool wizard, LatestWriter& writer) {
  writer.flush();  // l'écran qui s'ouvre lit et écrit play.toml : la dernière écriture de l'accueil d'abord
  const EngineScreen screen{.screen = h.screen,
                            .ui = h.ui,
                            .options = h.options,
                            .paths = h.paths,
                            .catalog = h.catalog,
                            .engines_path = paths::engine_settings(h.settings_path.parent_path()),
                            .restart_wizard = wizard};
  auto shown = run_engine_screen(screen, st.engines, true, st.next_key, st.snapshot);
  if (!shown) log_channel("app")->warn("écran des moteurs : {}", shown.error().detail);
  if (wizard) {
    if (auto reread = load_settings(h.settings_path)) st.saved = std::move(*reread);
  }
  return !shown || *shown;
}

// L'accueil passe sur un autre moteur des réseaux : settings.toml le garde pour la vidéo qui s'ouvrira.
void keep_engine(const HomeScreen& h, HomeState& st, core::EngineId id) {
  st.engines = using_engine(std::move(st.engines), id);
  if (auto written = core::save_settings(paths::engine_settings(h.settings_path.parent_path()), st.engines);
      !written)
    log_channel("app")->warn("{}", written.error().detail);
  log_channel("app")->info("moteur des réseaux : {}", engine_label(id));
}

}  // namespace

// --- Fichiers déposés ---

std::optional<std::filesystem::path> dropped_file(const SDL_Event& event) {
  auto drop = dropped(event);
  if (!drop || drop->kind != DropKind::Video) return std::nullopt;
  return std::move(drop->path);
}

void raise_for_forwarded(const SDL_Event& event) {
  if (event.type != SDL_EVENT_DROP_FILE || event.drop.source == nullptr) return;
  if (std::string_view(event.drop.source) != kForwardedDrop) return;
  int count = 0;
  SDL_Window** windows = SDL_GetWindows(&count);
  if (windows == nullptr) return;
  if (count > 0) {
    if ((SDL_GetWindowFlags(windows[0]) & SDL_WINDOW_MINIMIZED) != 0) SDL_RestoreWindow(windows[0]);
    SDL_RaiseWindow(windows[0]);
    // Sous Wayland (KWin, Mutter), la fenêtre ne passe devant qu'avec un jeton d'activation : celui que le
    // lanceur a donné au lancement qui transmet (C34-15). Sans lui, la barre des tâches la signale au moins
    // jusqu'à ce qu'elle ait le focus (A19-08).
    if (!wayland_activate(windows[0], take_forwarded_activation()))
      SDL_FlashWindow(windows[0], SDL_FLASH_UNTIL_FOCUSED);
  }
  SDL_free(static_cast<void*>(windows));
}

bool DeferredDrops::keep(const SDL_Event& event) {
  if (event.type != SDL_EVENT_DROP_FILE) return false;
  // dropped() fait passer la fenêtre devant, même pour un dépôt vide (l'icône relancée).
  const std::optional<Dropped> drop = dropped(event);
  if (!drop) return true;
  if (drop->kind != DropKind::Video) {
    log_channel("app")->info("fichier glissé pendant une attente, écarté : {}",
                             prepare::utf8_path(drop->path.filename()));
    return true;
  }
  log_channel("app")->info("vidéo reçue pendant une attente, gardée pour la suite : {}",
                           prepare::utf8_path(drop->path.filename()));
  files_.push_back(prepare::utf8_path(drop->path));
  return true;
}

void DeferredDrops::release() {
  if (files_.empty()) return;
  push_forwarded_files(files_);
  files_.clear();
}

DeferredDrops::~DeferredDrops() {
  release();
}

DropKind drop_kind(const std::filesystem::path& path) {
  std::string extension = prepare::utf8_path(path.extension());
  std::ranges::transform(extension, extension.begin(),
                         [](char c) { return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c); });
  if (std::ranges::find(video_extensions(), extension) != video_extensions().end()) return DropKind::Video;
  if (extension == ".ass" || extension == ".ssa" || extension == ".srt") return DropKind::Subtitles;
  return DropKind::Other;
}

// A24-15 : les trois gestes sont séparés et nommés (la fenêtre qui passe devant, la lecture du disque, le
// tri par extension). Le disque n'est lu que pour une vidéo.
std::optional<Dropped> dropped(const SDL_Event& event) {
  if (event.type != SDL_EVENT_DROP_FILE || event.drop.data == nullptr) return std::nullopt;
  raise_for_forwarded(event);
  std::filesystem::path path = prepare::path_from_utf8(event.drop.data);
  // Un dossier ou un fichier qui n'est pas une vidéo (image, texte, PDF) ne ferme pas la lecture en cours :
  // il ne se lirait pas, et la vidéo serait perdue pour rien.
  // C24-11 : le tri se fait par l'extension, sans toucher le disque (un partage réseau ou un disque
  // endormi bloquerait la boucle d'événements) ; seul un « fichier vidéo » est vérifié, car il va être lu
  // tout de suite et qu'un dossier nommé « x.mkv » ne doit pas fermer la lecture.
  const DropKind kind = drop_kind(path);
  if (kind == DropKind::Video) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error) || error) return std::nullopt;
  }
  return Dropped{.path = std::move(path), .kind = kind};
}

// --- Boucle de l'accueil ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<std::optional<std::filesystem::path>, Refusal> run_home(const HomeScreen& h, HomeState& st,
                                                                      const std::string& problem) {
  log_channel("app")->info("accueil : Ouvrir une vidéo, ou un fichier glissé sur la fenêtre");
  SDL_SetWindowTitle(h.screen.window(), "Kirari Player");
  PlaySettings from_file = st.saved;
  PlaySettings running = home_settings(h, st.saved);
  PlaySettings started = running;
  const auto refresh = [&] { h.ui.set_settings(running, home_choices(h, st, running), &h.catalog); };
  refresh();
  h.ui.open_settings();
  const auto pick = std::make_shared<FilePick>();
  HomeView view{.problem = problem};
  const RecentStore recent = recent_store(h, st, view);
  bool dirty = false;
  std::int64_t saved_at = host_now_us();
  // A24-16 : play.toml s'écrit hors du thread de l'interface (disque lent) ; la sortie attend la dernière.
  LatestWriter writer;
  const auto save = [&] {
    st.saved = settings_to_save(running, from_file, started, h.options);
    writer.post("play.toml", save_job(h.settings_path, st.saved));
    dirty = false;
    saved_at = host_now_us();
  };
  const auto changed = [&](const PlaySettings& wanted) {
    running = with_language(wanted);
    running.volume = h.ui.controls().volume();
    h.ui.set_running(running);
    dirty = true;
  };
  const core::KeyMap& keys = configured_keys();
  const std::int64_t opened = host_now_us();
  std::vector<Input> actions;
  std::optional<std::filesystem::path> chosen;
  bool quit = false;
  std::int64_t last_event = opened;  // A24-17 : au repos, l'accueil ralentit (home_idle.h)
  while (!chosen && !quit) {
    for (; st.next_key < h.options.keys.size() && host_now_us() - opened >= h.options.keys[st.next_key].first;
         ++st.next_key)
      press(h.options.keys[st.next_key].second, h.screen.window());
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      last_event = host_now_us();
      if (auto dropped = dropped_file(event)) {
        if (!chosen) chosen = std::move(*dropped);
        continue;
      }
      if (h.ui.handle(event, host_now_us(), actions)) continue;
      if (auto input = input_of(event, keys)) actions.push_back(*input);
    }
    if (!chosen) chosen = pick->take().or_else([&] { return recent_actions(view, recent); });
    for (const Input& input : actions) {
      std::visit(Overloaded{[&](const Command& command) {
                              if (std::holds_alternative<cmd::Quit>(command)) quit = true;
                            },
                            [&](const ToggleFullscreen&) { h.screen.set_fullscreen(!h.screen.fullscreen()); },
                            [&](const LeaveFullscreen&) {
                              if (h.ui.settings_open()) {
                                h.ui.close_settings();
                              } else if (h.screen.fullscreen()) {
                                h.screen.set_fullscreen(false);
                              }
                            },
                            [&](const ToggleSettings&) { h.ui.toggle_settings(); },
                            [&](const ToggleMute&) {
                              static_cast<void>(h.ui.controls().toggle_mute());
                              changed(running);
                            },
                            [&](const VolumeStep& step) {
                              static_cast<void>(h.ui.controls().step_volume(step.delta));
                              changed(running);
                            },
                            [&](const ApplySettings& apply) { changed(apply.settings); },
                            [&](const RestartPlayer& restart) {
                              changed(restart.settings);  // écrit à la sortie de l'accueil, puis la relance
                              quit = ask_relaunch(h.paths, {}, std::nullopt, false, RelaunchReason::Settings);
                            },
                            [&](const UseEngine& use) {
                              keep_engine(h, st, use.id);
                              refresh();
                            },
                            [&](const OpenEngineScreen& open) {
                              if (open.wizard) save();  // l'assistant part des réglages à jour
                              quit = !home_engines(h, st, open.wizard, writer);
                              if (open.wizard) {  // et l'accueil repart de ce qu'il a écrit
                                from_file = st.saved;
                                started = running = home_settings(h, st.saved);
                              }
                              refresh();
                            },
                            [&](const PlayFile& play) {
                              if (play.file.empty() || chosen) return;
                              chosen = play.file;
                              st.start = play;
                            },
                            [](const auto&) {}},  // pistes, chapitres, export : rien sans vidéo
                 input);
    }
    actions.clear();
    if (settings_save_due(writer, h.ui, dirty, saved_at, host_now_us())) save();  // B31-08, B36-01
    st.snapshot.maybe(h.screen, opened);
    view.dialog_open = pick->open();
    const ImDrawData* draw = h.ui.home(host_now_us(), view, actions);
    if (std::exchange(view.open_file, false)) FilePick::show(pick, h.screen.window());
    if (std::exchange(view.show_settings, false)) h.ui.open_settings();
    if (auto shown = h.screen.show(ShowRequest{.ui = draw}); !shown)
      return std::unexpected(std::move(shown.error()));
    (void)SDL_WaitEventTimeout(nullptr, home_wait_ms(host_now_us(), last_event, home_busy(h, view)));
  }
  if (dirty) save();
  if (!chosen) return std::nullopt;
  log_channel("app")->info("accueil : {}", prepare::utf8_path(chosen->filename()));
  if (!st.start) h.ui.close_settings();  // PlayFile : le panneau reste ouvert
  return chosen;
}

}  // namespace kirari::app::play
