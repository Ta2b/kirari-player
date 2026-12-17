// Détails de PlaceboScreen, partagés par ses fichiers : le ring exporté vers CUDA, les calques
// (sous-titres, OSD) et l'état de l'écran (PlaceboScreen::Impl). Interne à placebo_*.cpp.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <libplacebo/cache.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>
#include <libplacebo/swapchain.h>
#include <libplacebo/vulkan.h>
#include <spdlog/logger.h>

#include "app/play/player/links.h"
#include "app/play/screen/placebo_feedback.h"
#include "app/play/screen/placebo_imgui.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/screen/vulkan_share.h"
#include "app/play/session/compose_key.h"
#include "app/play/session/osd_text.h"
#include "app/play/session/present_level.h"
#include "app/play/session/present_watch.h"
#include "chain/run/live_settings.h"
#include "chain/run/pair_marks.h"
#include "chain/run/ring_watcher.h"
#include "chain/run/source_grade.h"
#include "core/gpu_device.h"
#include "core/ring.h"
#include "core/sample_reservoir.h"
#include "render/anime4k.h"
#include "render/film_grain.h"
#include "render/flash_dim.h"
#include "render/grade.h"
#include "render/sharpen.h"
#include "subs/subtitle_frame.h"

namespace kirari::app::play {

// --- Anneau de sortie ---

// Les slots du ring : textures RGBA16 exportées et leurs sémaphores timeline. Un slot est soit
// tenu par CUDA (gpu), soit rendu à libplacebo le temps que main le lise (core/ring.h).
class PlaceboRing {
 public:
  // external : le consommateur est une autre API (CUDA), à qui les slots sont cédés par
  // VK_QUEUE_FAMILY_EXTERNAL ; sinon le backend écrit sur le même VkDevice, sans transfert de file.
  // wanted : RGB10A2 si l'appareil l'inscrit et le rend en VK_FORMAT_A2B10G10R10_UNORM_PACK32 (étape 5.5a),
  // RGBA16 sinon ; le format pris est dans chaque RingSlotDesc. renderable : les slots servent aussi de cible
  // à pl_render_image (le grade avant le warp, placebo_source_grade.cpp), le format doit alors se rendre.
  std::expected<std::vector<RingSlotDesc>, Refusal> create(pl_gpu gpu, int width, int height,
                                                           std::uint32_t count, bool external,
                                                           RingFormat wanted = RingFormat::Rgba16Unorm,
                                                           bool renderable = false);
  // La texture d'un RingFrame : rendue à libplacebo, qui attend ready_value, à sa première lecture.
  std::expected<pl_tex, Refusal> acquire(pl_gpu gpu, const RingFrame& frame);
  // Cède le slot à CUDA après le dernier rendu qui l'a lu (signal de ready_value + 1).
  SlotFree retire(pl_gpu gpu, const RingFrame& frame);
  // Le sémaphore du slot a atteint ready_value : l'image est écrite. Lu sans attendre.
  // A31-13 : l'appareil perdu à la lecture du sémaphore rend faux (l'image n'est pas prise) et le retient.
  bool ready(const RingFrame& frame) const;
  // Attend sur l'hôte, timeout_ns au plus, que frame soit écrite ; vrai si elle l'est. Sans moyen d'attendre
  // (vkWaitSemaphores absent), rend ready().
  bool wait_ready(const RingFrame& frame, std::uint64_t timeout_ns) const;
  bool lost() const { return lost_; }
  void clear(pl_gpu gpu);
  // Le sémaphore du slot d'un RingFrame du ring courant, sinon VK_NULL_HANDLE.
  VkSemaphore semaphore_of(const RingFrame& frame) const;
  // Le veilleur d'écriture (ring_watcher.h) qui attend ces sémaphores : oublié avant leur destruction.
  void set_watcher(RingWatcher* watcher) { watcher_ = watcher; }
  VkDevice device() const { return device_; }

 private:
  struct Slot {
    pl_tex tex = nullptr;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    // Poignée exportée du sémaphore (descripteur, ou HANDLE sous Windows) ; fermée avec le ring.
    std::optional<std::uintptr_t> semaphore_export;
    std::uint64_t placebo_value = 0;  // ready_value que libplacebo attend ; 0 : tenu par CUDA
    // La plus haute valeur lue du sémaphore (A32-07) : un sémaphore à compteur ne fait que monter, une image
    // vue prête le reste sans rappeler le pilote.
    mutable std::uint64_t seen_value = 0;
  };
  std::expected<pl_tex, Refusal> slot_of(const RingFrame& frame);
  std::uint32_t family() const;

  std::vector<Slot> slots_;
  std::uint32_t generation_ = 0;
  bool external_ = true;
  VkDevice device_ = VK_NULL_HANDLE;
  PFN_vkGetSemaphoreCounterValue counter_ = nullptr;
  PFN_vkWaitSemaphores wait_ = nullptr;
  RingWatcher* watcher_ = nullptr;
  // vkGetSemaphoreCounterValue a rendu VK_ERROR_DEVICE_LOST, ou l'anneau a perdu kMaxRefusedSlots slots
  // (retire) : la lecture se relance comme sur une perte du GPU.
  mutable bool lost_ = false;
  std::uint32_t refused_ = 0;  // slots de cet anneau perdus sur une cession refusée
};

// --- Calques ---

// Sous-titres et OSD en calques monochromes, au-dessus de l'image, en pixels de la sortie.
class Overlays {
 public:
  explicit Overlays(pl_gpu gpu) : gpu_(gpu) {}
  ~Overlays();
  Overlays(const Overlays&) = delete;
  Overlays& operator=(const Overlays&) = delete;

  // Les calques d'une présentation : tous, puis les sous-titres (dans l'image composée gardée) et l'OSD
  // (posé à chaque présentation) à part.
  struct Built {
    std::span<const pl_overlay> all;
    std::span<const pl_overlay> subtitles;
    std::span<const pl_overlay> osd;
  };
  // ui_bottom, ui_top : pixels pris en bas et en haut par l'interface ; les sous-titres du bas
  // montent au-dessus, l'OSD descend dessous.
  // tint : le débogage des paires (pair_marks.h), un voile et un cadre posés avec l'OSD.
  std::expected<Built, Refusal> build(const subs::SubtitleFrame* subtitles,
                                      const std::span<const std::string>* osd, OsdText& text, OutputSize out,
                                      int ui_bottom, int ui_top, const std::optional<PairTint>& tint = {});

 private:
  struct Layer {
    pl_tex tex = nullptr;
    const subs::SubtitleAtlas* atlas = nullptr;  // celui que tex contient
    std::uint64_t generation = 0;
    std::vector<pl_overlay_part> parts;
  };
  std::expected<bool, Refusal> add(Layer& layer, const subs::SubtitleFrame& frame, OutputSize out,
                                   int ui_bottom = 0);

  std::expected<void, Refusal> add_tint(const PairTint& tint, OutputSize out);

  pl_gpu gpu_;
  Layer subtitles_;
  Layer osd_;
  Layer tint_;  // une texture 1 × 1 pleine, que chaque partie colore
  std::array<pl_overlay, 3> overlays_{};
  int count_ = 0;
};

// --- Poignées du ring et état de l'écran ---

// Les poignées du ring que le backend CUDA importe : HANDLE NT sous Windows, descripteurs
// ailleurs (placebo_ring.cpp les exporte, placebo_open.cpp vérifie que l'appareil les offre).
#ifdef _WIN32
inline constexpr pl_handle_type kRingHandle = PL_HANDLE_WIN32;
#else
inline constexpr pl_handle_type kRingHandle = PL_HANDLE_FD;
#endif

struct PlaceboScreen::Impl {
  ~Impl();
  void open_shader_cache(const std::filesystem::path& file);
  void keep_shader_cache(std::int64_t now_us);  // en cours de séance, sur un thread à part (C10-05)
  void save_shader_cache();
  std::expected<void, Refusal> compose(const pl_frame* image, const pl_frame& target);
  // Les hooks de l'image vidéo, dans leur ordre (Anime4K, netteté, grade) ; leur nombre.
  std::size_t video_hooks(std::array<const pl_hook*, 16>& hooks, const pl_frame* image, bool graded_now);
  // Une passe rendue (rappel de libplacebo) : son temps GPU, compté à l'affichage, au grade ou à Anime4K.
  void note_pass(const pl_dispatch_info& pass) const;
  // Les temps de la dernière composition d'une image vidéo, gardés pour le profil de fin de séance.
  void keep_pass_times(bool graded_now) const;
  // La composition gardée (ShowRequest::redraws_expected) : vidéo et sous-titres composés dans `composed`
  // quand la clé change, puis recopiés dans la cible. false : la cible ne se prête pas à la copie, rien n'est
  // dessiné et la composition directe s'impose.
  std::expected<bool, Refusal> compose_kept(const pl_frame* image, const pl_frame& target,
                                            const ComposeKey& key, std::span<const pl_overlay> subtitles);
  // Les seuls calques (l'OSD) sur la cible, sans l'image (renderer.h : image NULL).
  std::expected<void, Refusal> draw_overlays(const pl_frame& target,
                                             std::span<const pl_overlay> layers) const;
  pl_tex composed = nullptr;
  std::optional<ComposeKey> composed_key;
  std::uint64_t recompositions = 0;  // compositions gardées refaites, puis recopies sans recomposition
  std::uint64_t reuses = 0;
  // L'interface par-dessus la composition ; un refus est écrit au journal une fois, la lecture
  // continue sans elle.
  void draw_ui(const ImDrawData* ui, const pl_frame& target, std::uint64_t serial = 0);
  // La composition rendue une fois de plus dans une texture hors écran (rgba8, ou rgba16 en PQ), relue.
  std::expected<std::vector<std::uint8_t>, Refusal> render_offscreen(const pl_frame* image,
                                                                     const pl_frame& target, OutputSize out,
                                                                     const ImDrawData* ui, bool pq);
  std::expected<void, Refusal> save_snapshot(const pl_frame* image, const pl_frame& target, OutputSize out,
                                             const ImDrawData* ui, const std::filesystem::path& path);
  // La capture demandée (screenshot_next), gardée pour take_capture ; un refus est écrit au journal.
  void take_capture(const pl_frame* image, const pl_frame& target, OutputSize out,
                    std::span<const pl_overlay> subtitles);
  // L'instantané demandé (--snapshot), numéroté s'il y en a plusieurs ; un refus est écrit au journal.
  void take_snapshot(const pl_frame* image, const pl_frame& target, OutputSize out,
                     const ImDrawData* drawn_ui);
  // Ce que le masque des effets posait sur l'image de l'instantané (carte là ou non, part retenue).
  void note_snapshot_frame(const std::string& name) const;
  std::string device_choice;  // la carte préférée à l'ouverture (B37-01), lue par libplacebo
  std::shared_ptr<spdlog::logger> channel;
  SDL_Window* window = nullptr;
  pl_log log = nullptr;
  pl_vk_inst inst = nullptr;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  pl_vulkan vk = nullptr;
  std::unique_ptr<VulkanShare> share;  // vk prêté à FFmpeg ; détruit avant lui
  pl_swapchain swapchain = nullptr;
  pl_renderer renderer = nullptr;
  pl_cache shader_cache = nullptr;       // ScreenOptions::shader_cache (placebo_cache.cpp)
  std::uint64_t shader_cache_saved = 0;  // pl_cache_signature du cache sur le disque : inchangé, pas réécrit
  std::int64_t shader_cache_checked_us = 0;  // dernier relevé de keep_shader_cache
  std::jthread shader_cache_writer;          // l'écriture en cours de séance, rejointe par save_shader_cache
  std::atomic<bool> shader_cache_writing{false};
  PresentLevel present_level = PresentLevel::Open;  // ScreenOptions::present (present_level.h)
  PresentCaps present_caps;
  std::unique_ptr<PresentWatch> present_watch;      // le garde des appels de la swapchain (present_watch.h)
  std::unique_ptr<PresentFeedback> feedback;        // niveaux Timing et Wait (placebo_feedback.h) ; nul sinon
  std::optional<render::DisplayContract> contract;  // 8.2 : le contrat d'écran relu
  // Le veilleur d'écriture (ring_watcher.h), le temps d'une chaîne ; arrêté en tête de ~Impl, avant
  // l'appareil.
  std::unique_ptr<RingWatcher> watcher;
  std::filesystem::path shader_cache_file;
  GpuDevice device;
  PlaceboRing ring;
  std::unique_ptr<Overlays> overlays;
  std::unique_ptr<OsdText> osd;
  std::unique_ptr<ImGuiLayer> ui;
  static constexpr int kMaxUiFailures = 5;
  int ui_failures = 0;     // échecs de suite du dessin de l'interface
  bool ui_failed = false;  // abandonnée après kMaxUiFailures échecs de suite
  pl_color_space source{};
  double sample_aspect = 1.0;    // SAR de la vidéo, pour la forme de l'image à l'écran
  OutputSize swapchain_size;     // la dernière taille demandée à pl_swapchain_resize
  AcquireStreak acquire_streak;  // B31-15 : les échecs d'acquisition de suite (present_level.h)
  // Les présentations lentes (portable Radeon 860M sous Windows : plein écran au ralenti, même sans
  // vidéo) : le redimensionnement de la swapchain mesuré à part, et le journal dit quelle étape a pris le
  // temps (slow_present_logged).
  std::int64_t resize_us = 0;  // pl_swapchain_resize de cette présentation (0 : taille inchangée)
  int resizes = 0;             // swapchain refaite à une autre taille
  std::int64_t resize_total_us = 0;
  std::int64_t resize_max_us = 0;
  int slow_presents = 0;                 // au-delà de kSlowPresentUs
  std::int64_t suboptimal_since_us = 0;  // suboptimal_settled (present_level.h) ; 0 : swapchain optimale
  int suboptimal_rebuilds = 0;           // swapchain refaite à taille égale, suboptimale depuis longtemps
  std::uint64_t recreations = 0;         // créations de la swapchain vues par libplacebo, à l'acquisition
  std::uint64_t recreated_now = 0;       // celles de cette présentation (redimensionnement, OUT_OF_DATE)
  std::int64_t feedback_us = 0;          // feedback->prepare de cette présentation
  // Le rendu hors écran des essais du bench (ScreenOptions::offscreen) : deux images en file, la cadence de
  // l'écran simulée.
  bool offscreen = false;
  bool hdr_wanted = true;   // ScreenOptions::hdr : la sortie hors écran en HDR10
  bool hdr_allowed = true;  // ScreenOptions::hdr (faux avec --sdr) : HDR10 demandable à la swapchain
  bool sdr_forced =
      false;  // sortie SDR (HDR absent du système, ou --sdr) : swapchain en SDR même sur un écran HDR
  OutputSize offscreen_size;
  std::array<pl_tex, 2> offscreen_tex{};
  std::size_t offscreen_index = 0;
  std::int64_t period_us = 16'667;
  std::int64_t next_tick_us = 0;
  // La cible du rendu hors écran (rend une image libre de la file), puis l'attente de la prochaine période.
  std::expected<pl_frame, Refusal> offscreen_target();
  std::int64_t offscreen_present();
  bool fullscreen = false;
  bool hdr_output = false;
  std::optional<std::filesystem::path> snapshot;
  int snapshot_count = 1;  // présentations à écrire, numérotées s'il y en a plusieurs
  int snapshot_index = 0;
  std::optional<bool> capture_wanted;  // vrai : avec les sous-titres
  std::optional<ScreenCapture> captured;
  std::optional<render::Grade> grade;  // absent si les hooks ne se lisent pas (dit au journal)
  render::GradeChoice grade_choice;    // posé par set_grade
  // Posé par set_grade_after : le grade qui attend sa première image, et depuis quand.
  std::optional<render::GradeChoice> grade_next;
  std::int64_t grade_next_pts = 0;
  std::uint32_t grade_next_epoch = 0;
  std::int64_t grade_next_since_us = 0;
  // Posé par set_grade_ahead : les grades des plans à venir, pour le grade avant le warp.
  std::vector<GradeAheadChoice> grade_ahead;
  std::uint32_t grade_ahead_epoch = 0;
  // --hdr-metadata (ScreenOptions::kde_sdr_nits) : le maximum annoncé à la swapchain (0 : rien d'annoncé).
  std::optional<double> kde_sdr_nits;
  bool kde_sdr_auto = false;
  double hinted_max_nits = 0.0;
  double hinted_max_fall = 0.0;
  // La compression de KWin dans le grade et les métadonnées de la sortie, selon la cible et le grade.
  bool kwin_metadata() const;    // la passe « kwin » et les métadonnées HDR10 en jeu
  double sdr_reference() const;  // la luminosité SDR que la passe « kwin » imite (--hdr-metadata)
  std::expected<void, Refusal> submit(const pl_vulkan_present* present);  // placebo_screen.cpp
  std::expected<void, Refusal> present_frame(std::int64_t target_us);     // feedback, puis submit
  void swap_buffers() const;                                              // pl_swapchain_swap_buffers gardé
  // Une présentation de plus de kSlowPresentUs, au journal avec ses étapes.
  struct PresentSteps {
    std::int64_t total_us = 0;
    std::int64_t acquire_us = 0;  // redimensionnement compris
    std::int64_t render_us = 0;
    std::int64_t submit_us = 0;  // retour de présentation compris
    std::int64_t swap_us = 0;
  };
  void note_slow_present(OutputSize out, const PresentSteps& steps);
  // A10-08 : l'image de la swapchain acquise par start_frame et pas encore soumise. Une sortie de show sur
  // une erreur (texture, overlays, rendu) la laisse acquise ; au tour suivant elle est soumise avant d'en
  // acquérir une autre, sans quoi la swapchain finirait sans image libre ; effacée en noir d'abord (C10-04),
  // son contenu étant celui d'une présentation ancienne, ou indéfini.
  bool start_frame(pl_swapchain_frame* frame);
  bool frame_pending = false;
  pl_tex pending_fbo = nullptr;  // l'image acquise, tant que frame_pending
  void match_kwin();             // métadonnées HDR10 et passe « kwin », selon le grade et la cible
  // MaxFALL annoncé (P3.59, A41-02) : le plein écran du contrat d'écran, sinon le blanc des surfaces rendu
  // par la dernière passe, en unités du contenu, borné au maximum annoncé.
  double announced_fall(double max_nits, double reference);
  FinalScaler final_scaler = FinalScaler::Default;  // posés par set_finish
  bool deband = false;
  bool frame_debanded = false;  // l'image montrée a été débandée avant SPAN (RingFrame::debanded, P3.56)
  bool frame_graded = false;    // l'image montrée a été gradée avant le warp (RingFrame::graded)
  // Le grain AV1 de l'image montrée (RingFrame::grain), resynthétisé avant le grade (render/film_grain.h).
  std::shared_ptr<const Av1Grain> frame_grain;
  std::uint64_t frame_grain_salt = 0;
  std::unique_ptr<render::FilmGrain> film_grain = std::make_unique<render::FilmGrain>();
  mutable bool grain_noted = false;  // la resynthèse dite une fois au journal
  // Les flashs dangereux atténués à l'affichage (set_flash_dims), dits une fois au journal.
  FlashDims flash_dims;
  std::unique_ptr<render::FlashDimHook> flash_dim = std::make_unique<render::FlashDimHook>();
  bool flash_dim_noted = false;
  bool flash_dim_failed_noted = false;
  const pl_hook* flash_dim_hook(const pl_frame* image);  // celui de l'image montrée, ou nullptr
  // Le grade que l'écran applique, publié à chaque présentation pour le grade avant le warp (source_grade.h).
  std::shared_ptr<SourceGradeShare> source_grade_share = std::make_shared<SourceGradeShare>();
  void publish_source_grade(const pl_color_space& target);
  // Avant chaque présentation, sur target_color : le grade en attente, le choix PQ ou SDR, KWin, puis la
  // publication au grade avant le warp.
  void ready_grade(const RingFrame* frame);
  // La vue du masque, la lueur et les essais des émetteurs (GradeParams::fx_*).
  int look_path_noted = -1;  // le chemin du look au journal (note_look_path) ; -1 : pas encore dit
  void take_frame_marks(const RingFrame* frame) {
    frame_debanded = frame != nullptr && frame->debanded;
    frame_graded = frame != nullptr && frame->graded;
    frame_grain = frame != nullptr ? frame->grain : nullptr;
    // Une image intermédiaire reçoit un grain neuf, le même pour le même instant de la même paire.
    frame_grain_salt = frame != nullptr ? render::grain_salt(frame->t_num, frame->t_den) : 0;
    shown_pts = frame != nullptr ? frame->pts_us : kNoPts;
    shown_source = frame != nullptr && frame->t_num == 0;
  }
  std::int64_t shown_pts = kNoPts;  // l'image montrée, pour le journal d'un instantané
  bool shown_source = false;        // une source, pas un instant interpolé
  // Gradée avant le warp, l'image est déjà dans l'espace de la sortie : ni conversion ni compression.
  pl_color_space frame_color() const { return frame_graded ? target_color : source; }
  int sharpness = 0;                       // posé par set_finish, 0 à 100 %
  std::optional<render::Sharpen> sharpen;  // absent si le hook ne se lit pas (dit au journal)
  // Anime4K de la chaîne ouverte (set_anime4k) : ses shaders passent devant la netteté et le grade.
  std::optional<render::Anime4k> anime4k;
  mutable bool anime4k_hdr_noted = false;  // une source HDR laisse Anime4K de côté, dit une fois (C10-09)
  // La clé de composition d'Anime4K : 0 sans lui, sinon 1 + son choix.
  int anime4k_key() const {
    if (!anime4k) return 0;
    const render::Anime4kChoice c = anime4k->choice();
    return 1 + (static_cast<int>(c.size) * 3) + static_cast<int>(c.mode);
  }
  // Augmenté à chaque changement de ce que le grade applique (app/play/session/compose_key.h) : paramètres,
  // looks, KWin, couleur de la source, nouvelle scène.
  std::uint64_t grade_serial = 0;
  std::optional<render::Grade::KwinMatch> kwin_applied;
  // Ce que le grade porte : rien, le grade PQ (vrai) ou le grade SDR (faux) de grade_choice.
  std::optional<bool> grade_loaded_pq;
  // set_grade_after : le grade en attente passe dans grade_choice si l'image à présenter vient après la
  // sienne.
  void take_next_grade(const RingFrame* frame);
  // Charge dans le grade le choix qui va à cette cible ; graded() dit s'il s'applique à une cible.
  void select_grade(const pl_color_space& target);
  void note_look_path(const render::GradeParams& params);
  bool graded(const pl_color_space& target) const;
  pl_color_space target_color{};  // celle de la dernière présentation
  // Mesure de la rampe du vrai noir : un renderer et un grade à part, pour ne toucher ni la
  // détection de pic ni l'état temporel du grade de la lecture.
  pl_renderer ramp_renderer = nullptr;
  std::optional<render::Grade> ramp_grade;
  // La dernière rampe mesurée : mêmes paramètres, mêmes marches, même sortie, la mesure (un rendu et une
  // relecture synchrones) n'est pas refaite.
  struct RampMeasure {
    render::GradeParams params;
    std::vector<float> levels;
    bool hdr = false;
    std::vector<double> nits;
    // La pile de LUT mesurée avec la rampe (P3.61), partagée avec l'écran et comparée par identité (C41-05).
    std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> looks;
  };
  std::optional<RampMeasure> last_ramp;
  // La pile posée sur ramp_grade : celle de l'écran, partagée (C41-05).
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> ramp_looks;
  // Temps GPU des passes du grade (minuteries de libplacebo), par image composée avec lui ; le
  // résumé va au journal à la fermeture de l'écran.
  mutable std::uint64_t grade_frame_ns = 0;
  // Le temps de chaque passe du grade (par sa description) sur toute la lecture : la ligne « grade HDR » dit
  // la somme, celle-ci dit quelle passe la fait.
  struct PassTime {
    std::string what;
    std::uint64_t ns = 0;
    std::uint64_t count = 0;
  };
  mutable std::vector<PassTime> grade_passes;
  mutable std::uint64_t anime4k_frame_ns = 0;  // les passes d'Anime4K de la dernière composition
  mutable core::SampleReservoir<std::uint32_t> anime4k_gpu_us{std::size_t{1} << 20};
  mutable std::uint64_t display_frame_ns = 0;  // toutes les passes de l'affichage, de la dernière composition
  // Le profil GPU du grade : un échantillon uniforme sur toute la lecture au-delà de 2^20 images (A33-05).
  mutable core::SampleReservoir<std::uint32_t> grade_gpu_us{std::size_t{1} << 20};
};

}  // namespace kirari::app::play
