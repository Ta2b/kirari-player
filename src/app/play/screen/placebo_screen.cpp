// Présentation de PlaceboScreen (interface dans placebo_screen.h) : composition (hooks, débandage, filtre
// final), composition gardée et calques, acquisition et soumission de l'image de la swapchain. Ouverture
// dans placebo_open.cpp, grade dans placebo_grade.cpp.
#include "app/play/screen/placebo_screen.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <mutex>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_video.h>
#include <SDL3/SDL_vulkan.h>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>
#include <libplacebo/shaders/colorspace.h>
#include <libplacebo/swapchain.h>
#include <libplacebo/vulkan.h>

#include "app/play/i18n/i18n.h"
#include "app/play/screen/placebo_impl.h"
#include "app/play/session/osd_text.h"
#include "app/play/session/present_watch.h"
#include "app/play/ui/visible_error.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/trace.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {
// Observations de la grille des vblanks avant de s'y fier pour la synchro (≈ 0,7 s à 165 Hz).
constexpr std::size_t kGridSamples = 120;

// Blanc de l'interface dans une sortie HDR : le blanc de référence (BT.2408), comme le SDR.
constexpr float kUiWhiteNits = 203.0F;

}  // namespace

// --- Accès et réglages ---

PlaceboScreen::PlaceboScreen(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

PlaceboScreen::~PlaceboScreen() = default;

const GpuDevice& PlaceboScreen::device() const {
  return impl_->device;
}

const media::HwDeviceSource* PlaceboScreen::shared_devices() const {
  return impl_->share.get();
}

AVBufferRef* PlaceboScreen::vulkan_device() const {
  return impl_->share ? impl_->share->vulkan() : nullptr;
}

SDL_Window* PlaceboScreen::window() const {
  return impl_->window;
}

std::string PlaceboScreen::output_description() const {
  return impl_->hdr_output ? i18n::tr("HDR10 output (PQ BT.2020)") : i18n::tr("SDR output");
}

bool PlaceboScreen::has_grade() const {
  return impl_->grade.has_value();
}

std::expected<std::vector<RingSlotDesc>, Refusal> PlaceboScreen::create_ring(int width, int height,
                                                                             std::uint32_t count,
                                                                             bool external,
                                                                             RingFormat format) {
  return impl_->ring.create(impl_->vk->gpu, width, height, count, external, format);
}

void PlaceboScreen::release_ring() {
  Impl& s = *impl_;
  s.ring.clear(s.vk->gpu);
  pl_tex_destroy(s.vk->gpu, &s.composed);
  s.composed_key.reset();
  if (s.renderer != nullptr) pl_renderer_flush_cache(s.renderer);
}

bool PlaceboScreen::hdr_output() const {
  return impl_->hdr_output;
}

void PlaceboScreen::set_sdr_output(bool sdr) {
  Impl& s = *impl_;
  if (sdr == s.sdr_forced) return;
  s.sdr_forced = sdr;
  s.hdr_wanted = s.hdr_allowed && !sdr;
  s.channel->info("sortie demandée : {}", sdr || !s.hdr_allowed ? "SDR" : "HDR10");  // i18n-ok : journal
  if (s.swapchain == nullptr) return;
  // Les métadonnées annoncées repartent de zéro : au retour en HDR, match_kwin les repose.
  s.hinted_max_nits = 0.0;
  s.hinted_max_fall = 0.0;
  pl_swapchain_colorspace_hint(s.swapchain, s.hdr_wanted ? &pl_color_space_hdr10 : nullptr);
  s.composed_key.reset();
}

void PlaceboScreen::new_scene() {
  if (impl_->renderer != nullptr) pl_renderer_flush_cache(impl_->renderer);
  ++impl_->grade_serial;
}

void PlaceboScreen::flush() {
  pl_gpu_flush(impl_->vk->gpu);
}

void PlaceboScreen::screenshot_next(bool subtitles) {
  impl_->capture_wanted = subtitles;
}

std::optional<ScreenCapture> PlaceboScreen::take_capture() {
  return std::exchange(impl_->captured, std::nullopt);
}

void PlaceboScreen::snapshot_next(std::filesystem::path path, int count) {
  impl_->snapshot = std::move(path);
  impl_->snapshot_count = std::max(count, 1);
  impl_->snapshot_index = 0;
}

void PlaceboScreen::release_ui(ImGuiPlatformIO& platform) {
  if (impl_->ui) impl_->ui->release_textures(platform);
}

// --- Composition ---

void PlaceboScreen::Impl::draw_ui(const ImDrawData* data, const pl_frame& target, std::uint64_t serial) {
  if (data == nullptr && ui) ui->drop_cache();  // interface cachée : sa texture gardée est rendue
  if (data == nullptr || ui_failed) return;
  if (auto drawn = ui->draw(*data, target, kUiWhiteNits, serial); !drawn) {
    // Un échec isolé (texture ou tampon d'un redimensionnement) ne retire pas l'interface : elle
    // n'est abandonnée qu'après des échecs de suite.
    ++ui_failures;
    ui_failed = ui_failures >= kMaxUiFailures;
    if (ui_failures == 1 || ui_failed)
      channel->warn("interface : {} {}{}", name(drawn.error().code), drawn.error().detail,
                    ui_failed ? " (abandonnée)" : "");
  } else {
    ui_failures = 0;
  }
}

// Anime4K sur MAIN d'abord (l'agrandissement, render/anime4k.h), la netteté sur SCALED ensuite, puis les
// passes du grade sur OUTPUT. Une source SDR arrive à la netteté en lumière linéaire, une source HDR encodée
// (A41-06).
std::size_t PlaceboScreen::Impl::video_hooks(std::array<const pl_hook*, 16>& hooks, const pl_frame* image,
                                             bool graded_now) {
  std::size_t count = 0;
  const auto add = [&](std::span<const pl_hook* const> some) {
    for (const pl_hook* hook : some) {
      if (count < hooks.size()) hooks[count++] = hook;
    }
  };
  // Le grain AV1 d'abord, sur l'image propre telle qu'elle sort de la chaîne, avant Anime4K, la netteté et le
  // grade : celui que le décodeur aurait appliqué (render/film_grain.h).
  if (image != nullptr && film_grain && frame_grain && !frame_graded) {
    if (const pl_hook* grain = film_grain->hook_for(frame_grain.get(), frame_grain_salt); grain != nullptr) {
      add(std::array{grain});
      if (!std::exchange(grain_noted, true))
        channel->info("grain AV1 : resynthétisé à l'affichage, à la taille de la source ({}x{})",
                      frame_grain->width, frame_grain->height);
    }
  }
  // Les flashs dangereux ensuite, toute l'image, en lumière linéaire (render/flash_dim.h) : avant le grade,
  // qui étire les hautes lumières, l'atténuation de la source en baisse au moins autant l'éclat montré.
  if (const pl_hook* dim = flash_dim_hook(image); dim != nullptr) add(std::array{dim});
  const bool sdr_source = image == nullptr || !pl_color_space_is_hdr(&image->color);
  // Anime4K sur une source SDR seulement (C10-09) : ses réseaux ont appris sur du SDR gamma, et une source
  // HDR leur arriverait encodée en PQ (halos, contraste faux, Clamp_Highlights à côté). Elle passe alors par
  // l'agrandissement de l'affichage, et le menu le dit.
  if (anime4k && image != nullptr) {
    if (sdr_source) {
      add(anime4k->hooks());
    } else if (!anime4k_hdr_noted) {
      anime4k_hdr_noted = true;
      channel->warn("Anime4K : source HDR, agrandie par l'affichage (Anime4K ne vaut que pour le SDR)");
    }
  }
  if (const pl_hook* sharp = sharpen ? sharpen->hook_for(sdr_source) : nullptr; sharp != nullptr)
    add(std::array{sharp});
  if (graded_now && grade) add(grade->hooks());
  return count;
}

const pl_hook* PlaceboScreen::Impl::flash_dim_hook(const pl_frame* image) {
  const pl_hook* dim = nullptr;
  if (image != nullptr && flash_dims && flash_dim && shown_pts != kNoPts) {
    if (const std::optional<media::FlashDim> gains = flash_dims(shown_pts))
      dim = flash_dim->hook_for(gains->w, gains->h, gains->gains);
  }
  // Une fois au journal : la séquence elle-même est dite par la chaîne (chain_hdr.cpp), et une image noire
  // au milieu des flashs n'a rien à atténuer.
  if (dim != nullptr && !std::exchange(flash_dim_noted, true))
    channel->info("flashs : atténuation à l'affichage");
  if (flash_dim && flash_dim->failed() > 0 && !std::exchange(flash_dim_failed_noted, true))
    channel->warn("flashs : une passe d'atténuation a échoué, l'image passe sans elle");
  return dim;
}

void PlaceboScreen::Impl::note_pass(const pl_dispatch_info& pass) const {
  display_frame_ns += pass.last;
  const char* what = pass.shader->description;
  if (what == nullptr) return;
  if (std::string_view(what).find("AnimeJaNai") != std::string_view::npos) {
    grade_frame_ns += pass.last;
    auto kept = std::ranges::find(grade_passes, std::string_view(what), &PassTime::what);
    if (kept == grade_passes.end()) kept = grade_passes.insert(kept, PassTime{.what = what});
    kept->ns += pass.last;
    ++kept->count;
  }
  if (render::is_anime4k_pass(what)) anime4k_frame_ns += pass.last;
}

void PlaceboScreen::Impl::keep_pass_times(bool graded_now) const {
  if (graded_now && grade_frame_ns > 0) grade_gpu_us.add(static_cast<std::uint32_t>(grade_frame_ns / 1000));
  if (anime4k && anime4k_frame_ns > 0)
    anime4k_gpu_us.add(static_cast<std::uint32_t>(anime4k_frame_ns / 1000));
}

std::expected<void, Refusal> PlaceboScreen::Impl::compose(const pl_frame* image, const pl_frame& target) {
  KIRARI_TRACE("composition");
  pl_render_params params = pl_render_default_params;
  // Une image déjà gradée dans l'espace exact de la cible (PQ borné au pic de l'écran) n'a rien à mesurer :
  // la détection de pic de libplacebo y ajoutait une passe pleine taille et une relecture synchrone du GPU
  // sur le thread d'affichage. Sous une chaîne CUDA chargée, RTX 4070 Ti, 165 Hz, HDR10 : rendu p50/p99
  // 2,7/21 ms avec elle, 0,2/0,6 ms sans ; pertes à l'affichage 167 à 272 contre 108 sur 20 s, sortie
  // identique (mesures/enquete-2026-12-04). La détection différée (allow_delayed) ne tenait pas : 148 pertes.
  if (frame_graded && image != nullptr && target.color.transfer == PL_COLOR_TRC_PQ &&
      target.color.hdr.max_luma > 0.0F && std::isfinite(target.color.hdr.max_luma) &&
      pl_color_space_equal(&image->color, &target.color))
    params.peak_detect_params = nullptr;
  switch (final_scaler) {
    case FinalScaler::Default:
      break;
    // Le même filtre en réduction (P3.68) : sinon une chaîne plus grande que la fenêtre garderait celui par
    // défaut.
    case FinalScaler::EwaLanczos:
      params.upscaler = params.downscaler = &pl_filter_ewa_lanczos;
      break;
    case FinalScaler::EwaLanczosSharp:
      params.upscaler = params.downscaler = &pl_filter_ewa_lanczossharp;
      break;
  }
  // Le grade chargé est celui du PQ ou du SDR : sur une autre cible (instantané SDR d'une sortie
  // HDR10), il est sauté.
  const bool graded_now = grade.has_value() && graded(target.color) && !frame_graded;
  // La case Débandage décide sur tous les moteurs (P3.56) : une image déjà débandée avant SPAN (CUDA) ne
  // l'est pas deux fois ; sinon libplacebo débande ici. Sous le grade, son grain fabriquerait du bruit dans
  // les aplats sombres que le grade étire (écart-type 16x16 de 1,0 contre 0,0) : il y débande sans grain.
  static const pl_deband_params kQuietDeband = [] {
    pl_deband_params quiet = pl_deband_default_params;
    quiet.grain = 0.0F;
    return quiet;
  }();
  if (deband && !frame_debanded && !frame_graded)
    params.deband_params = graded_now ? &kQuietDeband : &pl_deband_default_params;
  std::array<const pl_hook*, 16> hooks{};
  if (const std::size_t count = video_hooks(hooks, image, graded_now); count > 0) {
    params.hooks = hooks.data();
    params.num_hooks = static_cast<int>(count);
  }
  // Le temps GPU de chaque passe, toujours relevé (libplacebo le rend avec un retard d'une image ou deux) :
  // toutes les passes pour l'affichage, celles du grade et d'Anime4K à part.
  params.info_callback = [](void* priv, const pl_render_info* info) {
    static_cast<Impl*>(priv)->note_pass(*info->pass);
  };
  params.info_priv = const_cast<Impl*>(this);
  grade_frame_ns = 0;
  anime4k_frame_ns = 0;
  display_frame_ns = 0;
  // Sans image, pl_render_image efface seul la cible (border, noir) : un effacement à part serait une
  // écriture plein écran de trop par présentation (C10-08).
  if (!pl_render_image(renderer, image, &target, &params)) {
    return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pl_render_image a échoué"});
  }
  if (image != nullptr) keep_pass_times(graded_now);
  return {};
}

// --- Fenêtre, anneau et VRR ---

OutputSize PlaceboScreen::size() const {
  if (impl_->offscreen) return impl_->offscreen_size;
  int w = 0;
  int h = 0;
  SDL_GetWindowSizeInPixels(impl_->window, &w, &h);
  return {w, h};
}

void PlaceboScreen::set_fullscreen(bool on) {
  if (SDL_SetWindowFullscreen(impl_->window, on)) impl_->fullscreen = on;
}

bool PlaceboScreen::fullscreen() const {
  return impl_->fullscreen;
}

SlotFree PlaceboScreen::retire(const RingFrame& frame) {
  return impl_->ring.retire(impl_->vk->gpu, frame);
}

bool PlaceboScreen::ready(const RingFrame& frame) const {
  return impl_->ring.ready(frame);
}

std::optional<Refusal> PlaceboScreen::device_lost() const {
  const Impl& s = *impl_;
  if (s.ring.lost() || (s.vk != nullptr && pl_gpu_is_failed(s.vk->gpu)))
    return Refusal{RefusalCode::DeviceLost, "appareil Vulkan de l'écran perdu (TDR, pilote rechargé)"};
  return std::nullopt;
}

void PlaceboScreen::watch_writes(void (*waker)(void*), void* context) {
  Impl& s = *impl_;
  s.ring.set_watcher(nullptr);
  s.watcher.reset();
  if (waker == nullptr || s.vk == nullptr) return;
  const auto device_proc =
      reinterpret_cast<PFN_vkGetDeviceProcAddr>(s.vk->get_proc_addr(s.vk->instance, "vkGetDeviceProcAddr"));
  s.watcher = RingWatcher::start(s.vk->device, device_proc, waker, context);
  if (!s.watcher) s.channel->warn("veilleur d'écriture indisponible : main sonde l'anneau comme avant");
  s.ring.set_watcher(s.watcher.get());
}

void PlaceboScreen::watch(const RingFrame& frame) {
  if (impl_->watcher) impl_->watcher->watch(impl_->ring.semaphore_of(frame), frame.ready_value);
}

std::optional<std::int64_t> PlaceboScreen::written_at(const RingFrame& frame) {
  if (!impl_->watcher) return std::nullopt;
  return impl_->watcher->take(impl_->ring.semaphore_of(frame), frame.ready_value);
}

bool PlaceboScreen::wakes_on_write() const {
  return impl_->watcher != nullptr && impl_->watcher->alive();
}

std::optional<bool> PlaceboScreen::vrr_armed() const {
  if (!impl_->feedback) return std::nullopt;
  switch (impl_->feedback->refresh_state()) {
    case RefreshState::Variable:
      return true;
    case RefreshState::Fixed:
      return impl_->present_level == PresentLevel::Wayland ? std::nullopt : std::optional<bool>(false);
    case RefreshState::Unknown:
      break;
  }
  return std::nullopt;
}

bool PlaceboScreen::vrr_changed() {
  return impl_->feedback && impl_->feedback->take_refresh_change();
}

void PlaceboScreen::set_contract(const render::DisplayContract& contract) {
  impl_->contract = contract;
}

const std::optional<render::DisplayContract>& PlaceboScreen::contract() const {
  return impl_->contract;
}

std::optional<core::VblankGrid> PlaceboScreen::vblank_grid() const {
  const PresentFeedback* feedback = impl_->feedback.get();
  if (feedback == nullptr || !feedback->dated() || !feedback->fixed_refresh()) return std::nullopt;
  if (feedback->clock().samples() < kGridSamples) return std::nullopt;
  return feedback->clock().grid();
}

// --- Composition gardée et calques ---

std::expected<bool, Refusal> PlaceboScreen::Impl::compose_kept(const pl_frame* image, const pl_frame& target,
                                                               const ComposeKey& key,
                                                               std::span<const pl_overlay> subtitles) {
  const pl_gpu gpu = vk->gpu;
  if (target.num_planes != 1 || target.planes[0].texture == nullptr) return false;
  const pl_tex out = target.planes[0].texture;
  const pl_fmt format = out->params.format;
  constexpr auto kNeeded = static_cast<pl_fmt_caps>(PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_BLITTABLE);
  if (!out->params.blit_dst || (format->caps & kNeeded) != kNeeded) {
    composed_key.reset();
    return false;
  }
  const bool same_tex = composed != nullptr && composed->params.w == out->params.w &&
                        composed->params.h == out->params.h && composed->params.format == format;
  if (!same_tex || !reusable(composed_key, key)) {
    composed_key.reset();
    pl_tex_params params{};
    params.w = out->params.w;
    params.h = out->params.h;
    params.format = format;
    params.renderable = true;
    params.blit_src = true;
    params.blit_dst = true;  // le fond noir d'une présentation sans image s'écrit par un effacement
    if (!pl_tex_recreate(gpu, &composed, &params)) return false;  // la composition directe reste
    pl_frame into = target;
    into.planes[0].texture = composed;
    into.overlays = subtitles.data();
    into.num_overlays = static_cast<int>(subtitles.size());
    if (auto drawn = compose(image, into); !drawn) return std::unexpected(std::move(drawn.error()));
    composed_key = key;
    ++recompositions;
  } else {
    // Rien de recomposé : les passes de cette présentation ne sont que la copie et l'OSD.
    display_frame_ns = 0;
    ++reuses;
  }
  pl_tex_blit_params blit{};
  blit.src = composed;
  blit.dst = out;
  pl_tex_blit(gpu, &blit);
  return true;
}

std::expected<void, Refusal> PlaceboScreen::Impl::draw_overlays(const pl_frame& target,
                                                                std::span<const pl_overlay> layers) const {
  if (layers.empty()) return {};
  pl_frame on = target;
  on.overlays = layers.data();
  on.num_overlays = static_cast<int>(layers.size());
  // Sans image, libplacebo efface la cible avant de dessiner : ici elle porte déjà la composition recopiée.
  pl_render_params params = pl_render_default_params;
  params.border = PL_CLEAR_SKIP;
  if (!pl_render_image(renderer, nullptr, &on, &params))
    return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pl_render_image (OSD) a échoué"});
  return {};
}

// --- Présentation ---

void PlaceboScreen::Impl::note_slow_present(OutputSize out, const PresentSteps& steps) {
  if (steps.total_us < kSlowPresentUs) return;
  ++slow_presents;
  if (!slow_present_logged(slow_presents)) return;
  const auto ms = [](std::int64_t us) { return static_cast<double>(us) / 1000.0; };
  channel->warn(
      "présentation lente n°{} : {:.1f} ms en {}x{} (redimensionnement {:.1f} ms, acquisition {:.1f} ms, "
      "swapchain créée {} fois, rendu {:.1f} ms, retour de présentation {:.1f} ms, soumission {:.1f} ms, "
      "swap_buffers {:.1f} ms{})",
      slow_presents, ms(steps.total_us), out.width, out.height, ms(resize_us),
      ms(steps.acquire_us - resize_us), recreated_now, ms(steps.render_us), ms(feedback_us),
      ms(steps.submit_us - feedback_us), ms(steps.swap_us),
      pl_vulkan_swapchain_suboptimal(swapchain) ? ", suboptimale" : "");
}

namespace {

// L'acquisition (de asked à acquired) a attendu l'écran : en FIFO, une image vient d'être rendue à un vsync,
// son retour le date (A12-03). Sinon 0 : cette présentation ne dit rien de la phase de l'écran.
std::int64_t blocked_vsync(std::int64_t asked, std::int64_t acquired) {
  return acquired - asked >= kAcquireBlockedUs ? acquired : 0;
}

// Le retour de présentation relu avant celle-ci, et son identifiant.
void note_feedback(ScreenTiming& timing, const PresentFeedback& feedback) {
  const FeedbackRead& read = feedback.last_read();
  timing.present_id = feedback.last_id();
  timing.level = feedback.level();
  timing.feedback_id = read.id;
  timing.target_us = read.target_us;
  timing.visible_us = read.visible_us;
  timing.vsync_k = read.vsync_k;
}

}  // namespace

// La présentation part. Aucun autre thread n'ouvre de commande sur le pl_gpu pendant ce temps (une commande
// ouverte entre la prise de la swapchain et sa soumission fait échouer vk_cmd_submit dans libplacebo).
std::expected<void, Refusal> PlaceboScreen::Impl::submit(const pl_vulkan_present* present) {
  frame_pending = false;
  if (present == nullptr) {
    if (pl_swapchain_submit_frame(swapchain)) return {};
    return refuse(RefusalCode::VendorCallFailed, "pl_swapchain_submit_frame");
  }
  VkResult result = VK_SUCCESS;
  const bool ok = pl_vulkan_swapchain_submit(swapchain, present, &result);
  feedback->submitted(result);
  if (!ok) return refuse(RefusalCode::VendorCallFailed, "pl_vulkan_swapchain_submit");
  return {};
}

// Le retour de présentation préparé (placebo_feedback.h), puis l'image soumise, sous le garde
// (present_watch.h).
std::expected<void, Refusal> PlaceboScreen::Impl::present_frame(std::int64_t target_us) {
  const PresentWatch::Scope watched(present_watch.get(), "présentation");
  const std::int64_t asked = host_now_us();
  const pl_vulkan_present* present = feedback ? feedback->prepare(swapchain, asked, target_us) : nullptr;
  feedback_us = host_now_us() - asked;
  return submit(present);
}

void PlaceboScreen::Impl::swap_buffers() const {
  const PresentWatch::Scope watched(present_watch.get(), "fin de présentation (swap_buffers)");
  pl_swapchain_swap_buffers(swapchain);
}

bool PlaceboScreen::Impl::start_frame(pl_swapchain_frame* frame) {
  if (frame_pending) {
    channel->warn(
        "présentation : l'image acquise au tour précédent n'avait pas été soumise, elle part d'abord, en "
        "noir");
    // Rien n'y a été rendu (show est sorti en erreur) : sans effacement, elle montrerait une image ancienne.
    if (pending_fbo != nullptr && pending_fbo->params.blit_dst)
      pl_tex_clear(vk->gpu, pending_fbo, std::array<float, 4>{0.0F, 0.0F, 0.0F, 1.0F}.data());
    if (auto sent = submit(nullptr); !sent) channel->warn("présentation : {}", sent.error().detail);
    pl_swapchain_swap_buffers(swapchain);
  }
  {
    const PresentWatch::Scope watched(present_watch.get(), "acquisition d'une image de la swapchain");
    frame_pending = pl_swapchain_start_frame(swapchain, frame);
  }
  pending_fbo = frame_pending ? frame->fbo : nullptr;
  return frame_pending;
}

// L'image de la swapchain où présenter, et la taille qu'elle a vraiment ; faux : rien n'est présenté (fenêtre
// cachée, swapchain à refaire).
std::expected<bool, Refusal> PlaceboScreen::acquire(OutputSize& out, pl_frame& target) {
  Impl& s = *impl_;
  // Fenêtre réduite ou que le compositeur ne montre plus (Wayland « suspended », macOS) : rien n'est
  // présenté (P2.19). En FIFO, la présentation y attendrait un rappel de rafraîchissement qui ne vient pas,
  // et le thread de la fenêtre resterait bloqué. L'attente est rendue au premier événement, 50 ms au plus.
  if ((SDL_GetWindowFlags(s.window) & (SDL_WINDOW_OCCLUDED | SDL_WINDOW_MINIMIZED)) != 0) {
    constexpr Sint32 kHiddenWaitMs = 50;
    (void)SDL_WaitEventTimeout(nullptr, kHiddenWaitMs);
    s.acquire_streak.reset();
    return false;
  }
  // A10-01 : un échec d'acquisition sur un appareil en échec est une perte du GPU, pas une fenêtre cachée.
  // B31-15 : sur un appareil sain, des échecs qui durent sont une surface perdue ; la relance la recrée.
  const auto not_shown = [&]() -> std::expected<bool, Refusal> {
    if (auto lost = device_lost()) return std::unexpected(std::move(*lost));
    if (s.acquire_streak.failed(host_now_us())) {
      s.channel->error("présentation : aucune image acquise depuis {} s sur une fenêtre visible",
                       kLostSurfaceUs / 1'000'000);
      // La clé dit l'écran, pas la carte (C31-06) ; le chemin reste celui de la perte (relance qui recrée).
      return std::unexpected(
          Refusal{.code = RefusalCode::DeviceLost,
                  .detail = "surface de la fenêtre perdue (écran débranché ou sortie détruite)",
                  .key = std::string(kSurfaceLostKey)});
    }
    return false;
  };
  s.resize_us = 0;
  const std::int64_t now = host_now_us();
  // Suboptimale (present_level.h, suboptimal_settled) : refaite à taille égale seulement quand l'état dure.
  if (!pl_vulkan_swapchain_suboptimal(s.swapchain)) {
    s.suboptimal_since_us = 0;
  } else if (s.suboptimal_since_us == 0) {
    s.suboptimal_since_us = now;
  }
  const bool settled = suboptimal_settled(s.suboptimal_since_us, now);
  if (out != s.swapchain_size || settled) {
    if (out == s.swapchain_size) ++s.suboptimal_rebuilds;
    int w = out.width;
    int h = out.height;
    // Suboptimale, libplacebo la refait même à taille égale.
    const bool resized = pl_swapchain_resize(s.swapchain, &w, &h);
    s.resize_us = std::max<std::int64_t>(host_now_us() - now, 1);
    ++s.resizes;
    s.resize_total_us += s.resize_us;
    s.resize_max_us = std::max(s.resize_max_us, s.resize_us);
    s.suboptimal_since_us = 0;
    if (!resized) return not_shown();
    s.swapchain_size = out;
  }
  pl_swapchain_frame swframe{};
  if (!s.start_frame(&swframe)) return not_shown();  // fenêtre cachée, surface perdue ou GPU perdu
  s.acquire_streak.reset();
  std::uint64_t made = 0;
  (void)pl_vulkan_swapchain_current(s.swapchain, &made);
  s.recreated_now = made - std::min(made, s.recreations);
  s.recreations = made;
  pl_frame_from_swapchain(&target, &swframe);
  // B10-05 : la taille réellement prise par la swapchain (currentExtent imposé par la surface pendant un
  // redimensionnement ou un changement d'échelle), pas celle demandée : sous-titres, OSD et interface
  // se placent dans la cible de cette présentation.
  if (swframe.fbo != nullptr) out = OutputSize{swframe.fbo->params.w, swframe.fbo->params.h};
  return true;
}

std::expected<ScreenTiming, Refusal> PlaceboScreen::show(const ShowRequest& request) {
  Impl& s = *impl_;
  const pl_gpu gpu = s.vk->gpu;
  const std::int64_t start = host_now_us();
  OutputSize out = size();
  std::int64_t acquired = start;  // fin de l'acquisition de l'image de la swapchain
  pl_frame target{};
  if (s.offscreen) {
    auto drawn = s.offscreen_target();
    if (!drawn) return std::unexpected(std::move(drawn.error()));
    target = *drawn;
  } else {
    auto shown = acquire(out, target);
    if (!shown) return std::unexpected(std::move(shown.error()));
    if (!*shown) return ScreenTiming{.presented = false};
    acquired = host_now_us();
  }
  s.hdr_output = target.color.transfer == PL_COLOR_TRC_PQ;
  s.target_color = target.color;
  s.ready_grade(request.frame);

  const RingFrame* frame = request.frame;
  s.take_frame_marks(frame);
  pl_frame image{};
  if (frame != nullptr) {
    auto tex = s.ring.acquire(gpu, *frame);
    if (!tex) return std::unexpected(std::move(tex.error()));
    image.num_planes = 1;
    image.planes[0].texture = *tex;
    image.planes[0].components = 3;
    image.planes[0].component_mapping[0] = 0;
    image.planes[0].component_mapping[1] = 1;
    image.planes[0].component_mapping[2] = 2;
    image.repr = pl_color_repr_rgb;
    image.color = s.frame_color();
    image.crop = {0, 0, static_cast<float>((*tex)->params.w), static_cast<float>((*tex)->params.h)};
    pl_rect2df_aspect_set(&target.crop, pl_rect2df_aspect(&image.crop) * static_cast<float>(s.sample_aspect),
                          0.0F);
  }

  auto overlays = s.overlays->build(request.subtitles, request.osd.empty() ? nullptr : &request.osd, *s.osd,
                                    out, request.ui != nullptr ? request.ui_bottom : 0,
                                    request.ui != nullptr ? request.ui_top : 0, request.tint);
  if (!overlays) return std::unexpected(std::move(overlays.error()));
  target.overlays = overlays->all.data();
  target.num_overlays = static_cast<int>(overlays->all.size());

  const pl_frame* shown = frame != nullptr ? &image : nullptr;  // rien à l'écran sans image décodée
  // La composition gardée : seulement si d'autres présentations de la même image suivent.
  bool kept = false;
  if (request.redraws_expected) {
    const ComposeState state{.crop = {target.crop.x0, target.crop.y0, target.crop.x1, target.crop.y1},
                             .grade_serial = s.grade_serial,
                             .final_scaler = s.final_scaler,
                             .deband = s.deband,
                             .sharpness = s.sharpness,
                             .anime4k = s.anime4k_key(),
                             .sar = s.sample_aspect,
                             .transfer = static_cast<int>(target.color.transfer),
                             .primaries = static_cast<int>(target.color.primaries),
                             .max_luma = target.color.hdr.max_luma};
    const ComposeKey key = compose_key(frame, request.subtitles, out.width, out.height,
                                       request.ui != nullptr ? request.ui_bottom : 0, state);
    auto done = s.compose_kept(shown, target, key, overlays->subtitles);
    if (!done) return std::unexpected(std::move(done.error()));
    kept = *done;
    if (kept) {
      if (auto drawn = s.draw_overlays(target, overlays->osd); !drawn)
        return std::unexpected(std::move(drawn.error()));
    }
  } else {
    s.composed_key.reset();
  }
  if (!kept) {
    if (auto drawn = s.compose(shown, target); !drawn) return std::unexpected(std::move(drawn.error()));
  }
  s.draw_ui(request.ui, target, request.ui_serial);
  s.take_snapshot(shown, target, out, request.ui);
  s.take_capture(shown, target, out, overlays->subtitles);
  if (s.offscreen) {
    pl_gpu_flush(gpu);
    const std::int64_t submitted = host_now_us();
    const std::int64_t presented = s.offscreen_present();
    return ScreenTiming{.acquire_us = acquired - start,
                        .render_us = submitted - acquired,
                        .present_us = presented,
                        .queue_wait_us = presented - submitted,
                        .display_gpu_us = static_cast<std::int64_t>(s.display_frame_ns / 1000),
                        .presented = true};
  }
  // Retour de présentation (placebo_feedback.h) : ce qui est revenu est relu, la présentation part avec
  // son identifiant et sa demande de date.
  const std::int64_t rendered = host_now_us();
  if (auto sent = s.present_frame(request.target_us); !sent) return std::unexpected(std::move(sent.error()));
  const std::int64_t submitted = host_now_us();
  s.swap_buffers();  // attend les commandes des images en vol, pas l'écran (A10-14)
  const std::int64_t presented = host_now_us();
  ScreenTiming timing{.acquire_us = acquired - start,
                      .render_us = submitted - acquired,
                      .present_us = presented,
                      .queue_wait_us = presented - submitted,
                      .vsync_us = blocked_vsync(start, acquired),
                      .display_gpu_us = static_cast<std::int64_t>(s.display_frame_ns / 1000),
                      .presented = true};
  if (s.feedback) note_feedback(timing, *s.feedback);
  s.note_slow_present(out, {.total_us = presented - start,
                            .acquire_us = acquired - start,
                            .render_us = rendered - acquired,
                            .submit_us = submitted - rendered,
                            .swap_us = presented - submitted});
  s.keep_shader_cache(presented);
  return timing;
}

}  // namespace kirari::app::play
