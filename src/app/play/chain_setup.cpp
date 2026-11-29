#include "app/play/chain_setup.h"

#include <algorithm>
#include <format>
#include <span>
#include <utility>

#include "app/play/auto_config.h"
#include "app/play/display_gpu.h"
#include "app/play/drba_fused_choice.h"
#include "app/play/drba_model.h"
#include "app/play/first_run.h"
#include "app/play/host_facts.h"
#include "app/play/i18n.h"
#include "app/play/motion_model.h"
#include "app/play/paths.h"
#include "app/play/problem_report.h"
#include "app/play/pumped_task.h"
#include "app/play/rife_fused_choice.h"
#include "app/play/source_fit.h"
#include "app/play/visible_error.h"
#include "core/auto_rate.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "prepare/utf8.h"

namespace kirari::app::play {
namespace {

// Ce que le rapport « Signaler un problème » dit de la carte et du préréglage joué (A39-02).
void note_gpu_facts(const GpuFacts& gpu, const PlaySettings& settings, const GpuDevice& device) {
  note_report_fact("GPU", gpu_line(gpu));
  note_preset_facts(settings);  // préréglage et réglages changés (C39-01)
  if (device.vendor() == GpuVendor::Nvidia) note_report_fact("Pilote NVIDIA", device.driver_version);
}

// Le cran de précision voulu n'est pas tenu : le journal et le rapport le disent (A39-07).
void warn_span_fallback(spdlog::logger& log, PrecisionTier tier) {
  log.warn("SPAN {} : aucune variante utilisable, FP16 à la place", label(tier));
  note_report_fact("Précision SPAN", std::string("FP16 à la place de ") + std::string(label(tier)));
}

}  // namespace

std::vector<std::pair<std::string, std::string>> playback_facts(const PlaybackFacts& facts) {
  std::string rate =
      facts.frame_rate > 0.0 ? std::format("{:.3f} i/s", facts.frame_rate) : "cadence inconnue";
  std::vector<std::pair<std::string, std::string>> out;
  out.emplace_back("Vidéo", std::format("{} · {} · {}x{} · {} · source {}", facts.file, facts.codec,
                                        facts.width, facts.height, rate, facts.transfer));
  out.emplace_back("Écran", facts.screen);
  out.emplace_back("Sortie", facts.hdr_output ? "HDR10" : "SDR (image gradée)");
  out.emplace_back("Chaîne jouée", facts.chain);
  return out;
}

void note_playback_facts(const media::TrackInfo& video, const ColorInfo& source, const std::string& screen,
                         bool hdr_output, const std::string& chain, const std::filesystem::path& file) {
  const PlaybackFacts facts{
      .file = core::to_utf8(file.filename()),
      .codec = video.codec,
      .width = video.width,
      .height = video.height,
      .frame_rate = video.frame_rate.den > 0 ? static_cast<double>(video.frame_rate.num) /
                                                   static_cast<double>(video.frame_rate.den)
                                             : 0.0,
      .transfer = source.transfer == Transfer::Pq ? "PQ" : (source.transfer == Transfer::Hlg ? "HLG" : "SDR"),
      .screen = screen,
      .hdr_output = hdr_output,
      .chain = chain};
  for (const auto& [name, value] : playback_facts(facts)) note_report_fact(name, value);
}

void announce_playback(const Player& p, const ColorInfo& source, bool hdr_output, const std::string& chain) {
  log_channel("app")->info("{} : {}", prepare::utf8_path(p.options.file.filename()), chain);
  note_playback_facts(p.video, source, describe_hdr(p.screen.window()), hdr_output, chain, p.options.file);
}

std::vector<media::HwApi> decoder_attempts(std::string_view backend, bool shared_vulkan,
                                           [[maybe_unused]] bool nvidia_gpu) {
  if (backend == "tensorrt") return {media::HwApi::Cuda, media::HwApi::Software};
  std::vector<media::HwApi> attempts;
#if defined(__APPLE__)
  // Le bloc média de la puce : MoltenVK n'offre pas Vulkan Video.
  attempts.push_back(media::HwApi::VideoToolbox);
#endif
  if (shared_vulkan) attempts.push_back(media::HwApi::Vulkan);
#if defined(_WIN32)
  // Le bloc vidéo du GPU par D3D11VA quand Vulkan Video ne prend pas le codec : copié en mémoire
  // hôte, bien plus léger que le décodage logiciel.
  attempts.push_back(media::HwApi::D3d11va);
#endif
#if defined(__linux__)
  if (!nvidia_gpu) attempts.push_back(media::HwApi::Vaapi);
#endif
  attempts.push_back(media::HwApi::Software);
  return attempts;
}

media::DecoderOptions decoder_options(std::string_view backend, const GpuDevice& render,
                                      const media::HwDeviceSource* shared, HeldExtras extras) {
  const bool tensorrt = backend == "tensorrt";
  return {.attempts = decoder_attempts(backend, shared != nullptr, render.vendor() == GpuVendor::Nvidia),
          .render_device = render.uuid,
          .render_luid = render.luid,
          .devices = shared,
          .download = !tensorrt,
          // Les deux ingestions lisent Yuv444p16 et P016 en mémoire hôte ; celle de TensorRT lit aussi le
          // 4:2:2 (Yuv422p16) : la chroma d'une source logicielle n'est jamais réduite (B01-03).
          .full_host_formats = true,
          .host_422 = tensorrt,
          .direct_surfaces = tensorrt ? held_decoded_frames(extras) : 0};
}

std::string_view ChainEngines::motion_name() const {
  if (gmfss_use == GmfssUse::Only) return "GMFSS";
  return use_drba() ? "DistilDRBA" : "RIFE";
}

std::string ChainEngines::auto_memory_engine(std::string_view span_variant) const {
  std::string out(motion_name());
  if (!use_drba() && rife_model) out += " " + core::to_utf8(rife_model->stem());
  if (rife_cuda_direct)
    out += " CUDA direct";
  else if (rife_fused || drba_fused)
    out += " fusionné";
  if (rife_motion || drba_motion) out += " mouvement";
  if (gmfss_use == GmfssUse::Middle) out += " GMFSS au milieu";
  if (model) out += " " + core::to_utf8(model->path.stem());
  return std::format("{} {}", out, span_variant);
}

std::string ChainEngines::motion_label(const PlaySettings& settings) const {
  // C08-03 : avec « Estimer le mouvement en 720p », au-delà de 720 lignes de travail, le flot s'estime sur
  // une copie réduite (kRifeMotionHeight) puis le warp l'applique à la taille de travail. Une perte de
  // précision consentie pour la vitesse (passe RIFE environ deux fois plus courte) : elle se dit.
  const int estimated = drba_motion ? drba_size.height : rife_motion ? rife_size.height : work.height;
  const std::string reduced =
      estimated < work.height
          ? i18n::tr_format(" · motion estimated at {}p (speed gain not measured)", estimated)
          : std::string();
  const std::string cadence = settings.rife_auto ? i18n::tr("Auto") : factor_text(factor_of(settings));
  if (use_drba()) {
    const std::string_view implementation =
        settings.experimental.rife_cuda_direct && backend_name == "tensorrt" ? i18n::tr(" · Direct CUDA")
        : drba_fused                                                         ? i18n::tr(" fused")
                                                                             : "";
    return std::format("DistilDRBA {}{}{} · ", cadence, implementation, reduced);
  }
  if (gmfss_use == GmfssUse::Only) return std::format("GMFSS union {} · ", cadence);
  if ((rife || rife_motion) && rife_model) {
    const std::string_view implementation = rife_cuda_direct ? i18n::tr(" · Direct CUDA")
                                            : rife_fused     ? i18n::tr(" fused")
                                                             : "";
    return std::format("RIFE {} · {}{}{}{} · ", cadence, core::to_utf8(rife_model->stem()), implementation,
                       gmfss_use != GmfssUse::Middle ? ""
                       : gmfss_px == 0.0F            ? i18n::tr(" + GMFSS union on every pair")
                                                     : i18n::tr(" + GMFSS union on fast motion"),
                       reduced);
  }
  return {};
}

std::string ChainEngines::span_label() const {
  if (anime4k)
    return std::format("Anime4K ×2 · {} · mode {} · libplacebo · {} → {}x{}", render::name(anime4k->size),
                       render::name(anime4k->mode), reduce, work.width * 2, work.height * 2);
  if (!model) return i18n::tr_format("no upscaling · {}", reduce);
  return std::format("SPAN ×{} · {} {} · {} · {} → {}x{}", factor, core::to_utf8(model->path.stem()),
                     span_int8 ? std::string(variant_text(span_int8->kind)) : std::string("FP16"),
                     backend_name, reduce, work.width * factor, work.height * factor);
}

UpscaleSetup ChainEngines::upscale(const PlaySettings& settings, std::shared_ptr<LiveSettings> live,
                                   const MasterClock* clock, int width, int height,
                                   std::vector<RingSlotDesc> slots) const {
  const WorkSize sized = chain_work_size(settings, width, height);
  // Plan par plan en lecture seulement (l'horloge et les plans de la pré-analyse) : l'export garde RIFE.
  const bool by_shot = drba_by_shot && clock != nullptr && live != nullptr;
  const WorkSize motion = gmfss_use == GmfssUse::Only ? sized
                          : rife_motion               ? rife_size
                          : drba_motion               ? drba_size
                                                      : WorkSize{};
  return UpscaleSetup{
      .backend = backend.get(),
      .engine = engine.get(),
      .temporal_fix = temporal_fix.get(),
      .temporal_encoder = temporal_encoder.get(),
      .temporal_features = temporal_features,
      .skip_held = skip_held && clock != nullptr,
      .span_reuse = SpanReuseSetup{.whole = span_reuse, .tiles = span_tiles, .check = span_tiles_check},
      .rife = rife.get(),
      .rife_motion = rife_motion.get(),
      .rife_motion_calm = rife_motion_calm.get(),
      .rife_motion_half = rife_motion_half.get(),
      .rife_planes = rife_planes,
      .rife_align = rife_align,
      .distil_drba = drba_by_shot && !by_shot ? nullptr : drba.get(),
      .drba_align = drba_align,
      .drba_motion = drba_motion,
      .drba_by_shot = by_shot,
      .temporal_by_shot = shot_plan && temporal_fix != nullptr && clock != nullptr,
      .drba_fused = drba_fused,
      .rife_factor = factor_of(settings),
      .one_lane = one_lane,
      .rife_warm = rife_warm,
      .rife_encode_all = rife_encode_all,
      .rife_at_slot = rife_at_slot,
      .span_b_ahead = span_b_ahead && clock != nullptr,
      .live = std::move(live),
      .clock = clock,
      .source_width = width,
      .source_height = height,
      .work_width = sized.width,
      .work_height = sized.height,
      .rife_width = motion.width,
      .rife_height = motion.height,
      .warp_after_span = warp_after_span(settings.span_order, sized.height * kSpanFactor, order_factor),
      // En lecture (horloge présente), un instant déjà passé n'est ni calculé ni écrit, en Rapide comme à pas
      // constant : l'image serait jetée par la présentation (audit F11).
      .late_fate = clock != nullptr,
      .smooth_drawings = held_extras().smooth_drawings,
      .gmfss = {.use = gmfss_use,
                .pair = gmfss_pair.get(),
                .fusion = gmfss_fusion.get(),
                .strong_px = gmfss_px,
                .floor_px = static_cast<float>(settings.gmfss_key_floor),
                .compose = settings.gmfss_compose,
                .direct_splats = settings.experimental.gmfss_direct_splats,
                .cost_us = gmfss_cost_us,
                .pair_us = gmfss_pair_us},
      .warp =
          settings.cubic_warp && rife_motion ? kernels::RifeWarp::CatmullRom : kernels::RifeWarp::Bilinear,
      // Mouvement d'ensemble : le warp de RIFE mouvement et celui de DistilDRBA mouvement.
      .pan_lock = settings.pan_lock && (rife_motion || drba_motion),
      .slots = std::move(slots)};
}

namespace {

using Prepared = std::expected<std::optional<ChainEngines>, StageFailure>;

Prepared prepare_chain_once(Player& p, const PlaySettings& settings);

// La forme de l'ouverture (chain_shape.h) : l'anneau de ces réglages et l'ordre du warp que les moteurs
// chargés ont pris (c.order_factor), avec l'écran et la source d'où ils viennent.
void note_opened(ChainEngines& c, const Player& p, const PlaySettings& settings) {
  c.opened = {.display_hz = display_refresh_hz(p.screen.window()),
              .source_fps = fps_of(p.video.frame_rate),
              .output_height = c.work.height * kSpanFactor,
              .span = c.engine != nullptr,
              .rife_loaded = c.interpolates()};
  c.opened.drba = c.use_drba();  // plan par plan : RIFE reste le moteur de la chaîne
  c.opened.drba_fused = c.opened.drba && c.drba_fused;
  c.opened.drba_motion = c.opened.drba && c.drba_motion;
  c.opened.drba_fused_capable = c.backend != nullptr && c.backend->capabilities().drba_fused;
  c.opened.drba_fused_refused = c.opened.drba ? c.drba_fused_refused : std::nullopt;
  c.opened.rife_fused_refused = c.rife_fused ? std::nullopt : c.rife_fused_refused;
  if (c.opened.rife_loaded) c.opened.loaded = loaded_by(settings);
  c.opened.shape = {
      .ring = ring_depth(settings, c.opened.rife_loaded ? factor_of(settings) : Factor{}, c.opened.display_hz,
                         c.opened.source_fps),
      .warp_after_span =
          c.opened.span && warp_after_span(settings.span_order, c.opened.output_height, c.order_factor)};
}

}  // namespace

std::string library_name(const Player& p) {
  return p.library ? core::to_utf8(p.library->path().filename()) : std::string();
}

std::expected<std::optional<ChainEngines>, Refusal> prepare_chain(Player& p, const PlaySettings& settings,
                                                                  StageMemory* memory) {
  const auto log = log_channel("app");
  p.ui.preparing(settings);  // le menu ouvert pendant la préparation montre cette chaîne (loading_settings.h)
  // Sans mémoire de séance (export, banc), une mémoire de cet appel : les crans retombent, rien d'autre.
  StageMemory local;
  StageMemory& refused = memory != nullptr ? *memory : local;
  const std::string library = library_name(p);
  // B08-03 : une instance de construction pour toute l'ouverture, rendue en sortant (pas pendant la lecture).
  p.builder = std::make_shared<BackendLibrary::Instance>();
  const struct BuilderRelease {
    Player& p;
    ~BuilderRelease() {
      p.builder.reset();
      p.spare_backend.reset();
    }
  } builder_release{p};
  // La signature des refus conserve la source logique : un modèle refusé sur un flux impair ne doit pas
  // être refusé sur un autre flux pair de la taille du recadrage.
  const int width = p.video.width;
  const int height = p.video.height;
  if (p.video.decoded_crop()) {
    log->warn("source {}x{} : recadrage de décodage à {}x{} (export indisponible)", width, height,
              p.video.decoded_width(), p.video.decoded_height());
    const auto crop = i18n::ui_tr_format("Source {}x{}: playback crops to {}x{}; export unavailable", width,
                                         height, p.video.decoded_width(), p.video.decoded_height());
    p.notice = p.notice.empty() ? crop : p.notice + i18n::Translated::data(" · ") + crop;
  }
  const StageRates rates{display_refresh_hz(p.screen.window()), fps_of(p.video.frame_rate)};  // C09-03
  // L'interpolation à une cadence d'anime seulement (source_fit.h), pour la lecture comme pour l'export.
  // settings reste le choix de l'utilisateur : la vidéo suivante, à 23,976, est de nouveau interpolée.
  PlaySettings fitted = settings;
  if (motion_off_for_rate(settings, rates.source_fps)) {
    log->info("interpolation coupée : source à {:.3f} i/s, pas une cadence d'anime", rates.source_fps);
    fitted.rife_factor = 0;
    fitted.rife_auto = false;
    if (p.notice.empty())
      p.notice =
          i18n::ui_tr_format("Interpolation off: {:.2f} fps is not an anime frame rate", rates.source_fps);
  }
  // Chaque tour retient un refus de plus : au plus deux crans et deux étages, puis un dernier essai.
  constexpr int kAttempts = 5;
  std::optional<StageFailure> last;
  for (int attempt = 0; attempt < kAttempts; ++attempt) {
    std::optional<StagePlan> plan =
        plan_stages(fitted, refused, width, height, library, p.options.file, memory != nullptr, rates);
    if (!plan) break;  // un étage refusé que seule la lecture peut laisser de côté
    for (const StageNote& note : plan->notes)
      log->warn("{} : {} ({})", note.stage == ChainStage::Upscale ? "SPAN" : "interpolation",
                note.change == StageChange::Cancelled ? "construction annulée, lecture sans lui"
                : note.change == StageChange::Dropped ? "refusé, lecture sans lui"
                                                      : "cran refusé, Équilibre (FP16) à la place",
                note.refusal.detail);
    p.loaded_engines.clear();  // C08-05 : les moteurs de ce tour seulement, sans doublons des tours d'avant
    auto chain = prepare_chain_once(p, plan->settings);
    if (chain) {
      if (*chain) {
        ChainEngines& c = **chain;
        note_opened(c, p, plan->settings);
        // A03-21 : le repli du fusionné vers le réseau entier se dit à l'écran, pas au journal seulement ;
        // une fois, à son refus, pas à chaque réouverture qui reprend le repli retenu (B08-02).
        if (p.notice.empty() && c.fallback_fresh) p.notice = fused_refusal_notice(c.opened);
        c.played = std::move(plan->settings);
        c.stage_notes.insert(c.stage_notes.begin(), plan->notes.begin(), plan->notes.end());
        c.loaded_engines = std::exchange(p.loaded_engines, {});
      }
      return std::move(*chain);
    }
    StageFailure& failure = chain.error();
    if (failure.refusal.key == kWindowClosedKey) return std::nullopt;  // fenêtre fermée, comme « q »
    // Une vidéo glissée arrête toute la préparation : rien n'est retenu, la lecture passe à elle (A08-08).
    // Un appareil perdu n'est pas un refus de l'étage : la chaîne entière s'arrête, la relance suit (A31-02).
    if (!failure.stage || preparation_stopped(failure.refusal) ||
        failure.refusal.code == RefusalCode::DeviceLost)
      return std::unexpected(std::move(failure.refusal));
    // Le refus retenu sous la signature de l'étage tel qu'il a été essayé : la suite (ce tour, la vidéo
    // suivante, une réouverture) ne le reconstruit pas.
    const ChainStage stage = *failure.stage;
    log->warn("{} refusé : {}", stage == ChainStage::Upscale ? "SPAN" : "interpolation",
              failure.refusal.detail);
    // La fin du journal de construction part avec « Signaler un problème » (B39-03). Une annulation n'est pas
    // un échec à signaler.
    if (!watch_now(failure.refusal)) note_build_failure(name(failure.refusal.code), failure.refusal.detail);
    const std::string signature = failure.temporal_fix && watch_now(failure.refusal)
                                      ? temporal_cancel_signature(library)
                                      : stage_signature(stage, plan->settings, width, height, library, rates);
    refused.remember({.stage = stage,
                      .signature = signature,
                      .refusal = failure.refusal,
                      .cancelled = watch_now(failure.refusal),
                      .file = p.options.file});
    last = std::move(failure);
  }
  return std::unexpected(last ? std::move(last->refusal)
                              : Refusal{RefusalCode::BuilderFailed, "chaîne refusée"});
}

namespace {

// Ce que DistilDRBA chargé a pris : le fusionné, ou l'entier après un refus du fusionné (A03-21).
void note_drba_fused(ChainEngines& c, const DrbaFusedUse& fused, bool tried) {
  c.drba_fused = fused.used;
  c.drba_fused_refused = fused.refused;
  if (fused.used)
    log_channel("app")->info("DistilDRBA fusionné : quatre morceaux et noyaux de colle");
  else if (tried)
    log_channel("app")->warn("DistilDRBA fusionné indisponible ({}) : DistilDRBA entier", fused.declined);
}

// Les options d'essai que la chaîne porte telles quelles.
void take_trials(ChainEngines& c, const PlayOptions& o) {
  // Une seule voie par défaut : sur une 4070 Ti (SPAN ×2 vers la 4K, RIFE ×8, look en table), Vulkan fait
  // 40,6 images neuves par seconde au lieu de 37, TensorRT 142,8 i/s au lieu de 140,4 ; les trois voies se
  // disputent la carte sans rien recouvrir de plus. --lanes garde les trois voies.
  c.one_lane = o.one_lane || !o.lanes;
  c.rife_warm = o.rife_warm;
  c.temporal_fix_whole = o.temporal_fix_whole;
  c.rife_encode_all = o.rife_encode_all;
  c.rife_at_slot = o.rife_at_slot;
  c.span_b_ahead = o.span_b_ahead;
  c.skip_held = o.skip_held;
  c.span_reuse = o.span_reuse;
  c.span_tiles = o.span_tiles || o.span_tiles_check;  // le contrôle n'a rien à voir sans tuiles
  c.span_tiles_check = o.span_tiles_check;
  c.shot_plan = o.shot_plan;
}

// Un refus de l'étage qui le rend : la chaîne peut se préparer sans lui (stage_fallback.h).
std::unexpected<StageFailure> stage_refused(Refusal refusal, std::optional<ChainStage> stage) {
  return std::unexpected(StageFailure{.refusal = std::move(refusal), .stage = stage});
}

// La variante de ce genre que SPAN peut prendre ici, rien sinon : celle qui passe ses garde-fous, ou pour le
// banc celle pas encore jugée à cette taille ; un préréglage (strict) ne prend pas un reçu v1 du FP8 CUTLASS.
std::optional<SpanInt8> usable_variant(SpanVariantKind kind, const ModelChoice& model,
                                       const std::filesystem::path& variants,
                                       const SpanFp8Context& fp8_context, WorkSize work, bool bench,
                                       bool strict) {
  const auto log = log_channel("app");
  if (kind == SpanVariantKind::Fp16Cutlass || kind == SpanVariantKind::Fp32Native) {  // tiré de l'ONNX
    auto native = native_variant(kind, model.path, variants);
    if (!native) log->info("SPAN {} : {}", variant_text(kind), native.error().detail);
    return native ? std::optional<SpanInt8>(std::move(*native)) : std::nullopt;
  }
  SpanInt8Lookup found = find_span_variant(kind, model.path, variants,
                                           kind == SpanVariantKind::Fp8Cutlass ? &fp8_context : nullptr);
  if (!found.note.empty()) log->info("SPAN {} : {}", variant_text(kind), found.note);
  if (!found.variant && bench && found.unjudged) {
    // Le bench mesure le temps du FP8 à cette taille ; la lecture d'un épisode la jugera sur ses images.
    log->info("SPAN {} : pas jugé à {}x{}, joué pour le bench seulement", variant_text(kind), work.width,
              work.height);
    found.variant = std::move(found.unjudged);
  }
  if (found.variant && strict && kind == SpanVariantKind::Fp8Cutlass && !found.variant->receipt_v2) {
    log->info("SPAN FP8 CUTLASS : reçu v1, pas pris par un préréglage (préparer de nouveau)");
    return std::nullopt;
  }
  return std::move(found.variant);
}

// Le SPAN FP8 choisi à la main se prépare ici, sur l'écran de chargement ; la tâche de fond ne le refait pas.
// Le bench (--bench-out) ne valide pas sur sa mire, trop dure pour le FP8, ni n'écrit ses refus au reçu.
// Faux : la fenêtre fermée ; refus : une vidéo glissée pendant la préparation.
std::expected<bool, StageFailure> prepare_manual_fp8(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                     const PlaySettings& settings,
                                                     const SpanFp8Context& fp8_context) {
  if (!c.model || p.options.file.empty() || p.options.bench_out) return true;
  auto ready =
      prepare_span_fp8(p, init, c.model->path, paths::derived_models(p.paths),
                       span_still_reduce(c.work.width, c.work.height, settings.downscale), fp8_context);
  if (!ready) return stage_refused(std::move(ready.error()), ChainStage::Upscale);
  if (!*ready && p.dropped_video) return stage_refused(dropped_video_refusal(), std::nullopt);
  if (!*ready && p.loading.stops()) return stage_refused(settings_changed_refusal(), std::nullopt);
  if (!*ready) return false;
  p.span_job.attempted = prepare::utf8_path(c.model->path) + "|" + prepare::utf8_path(p.options.file);
  return true;
}

// Le SPAN natif (docs/span-native16.md), par défaut sur un moteur qui a ses noyaux, aux SPAN d'AnimeJaNai. Il
// ne quantifie rien : une source HDR ne l'exclut pas.
bool native_span(const Player& p, const gpu::BackendCaps& caps, const ModelChoice& model) {
  const bool native = p.options.span_native && caps.span_fp16_cutlass && span_fp8_cutlass_model(model.path);
  if (p.options.span_native && !native && caps.name == "tensorrt")
    log_channel("app")->info("SPAN natif : pas sur ce moteur, cette carte ou ce modèle, TensorRT FP16");
  return native;
}

// La variante de SPAN du cran (precision.h) quand tools/span/quantize_span.py ou derive_span_fp8.py en ont
// laissé une qui passe ses garde-fous (span_int8.h) : Performance prend le SPAN entier en noyaux CUTLASS
// FP8 (moteur qui l'annonce : RTX 40), puis le FP8 par Q/DQ (moteur qui l'accélère), puis l'INT8 ;
// Équilibre le FP16 ; Qualité le SPAN natif à sommes f32, puis le FP32 de TensorRT ; le FP16 natif en repli
// (RTX 40 et 50). Chaque variante refusée au chargement (autre GPU, taille que les noyaux ne prennent pas,
// erreur CUDA, essai au chargement, TensorRT qui la refuse) laisse la place à la suivante, et la dernière
// au SPAN choisi, en FP16 sous TensorRT. Faux : la fenêtre fermée.
std::expected<bool, StageFailure> load_span(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                            const PlaySettings& settings) {
  if (!c.model) return true;  // rien à charger : l'appelant ne vient qu'avec un modèle
  const auto log = log_channel("app");
  const std::filesystem::path variants = paths::derived_models(p.paths);
  const gpu::BackendCaps caps = c.backend->capabilities();
  // Le paquet direct ne doit jamais contourner la sélection FP16. Les paquets FP16 internes, fabriqués
  // plus bas à partir d'un ONNX du catalogue, ne sont pas des modèles directs.
  const bool direct_package = c.model->path.extension() == ".span8";
  if (direct_package && !span_package_research(p.options))
    return stage_refused(
        Refusal{RefusalCode::FormatUnsupported, "paquet SPAN direct réservé au banc de recherche"},
        ChainStage::Upscale);
  // Défense au chargement (lecture et export) : aucun ancien reçu quantifié ne choisit le moteur stable.
  const PrecisionTier tier = settings.span_precision == PrecisionTier::Performance ? PrecisionTier::Balanced
                                                                                   : settings.span_precision;
  // Un cran posé par un préréglage (Auto et les autres, auto_config.h) est strict : ni FP8 par Q/DQ, ni
  // reçu v1 du FP8 CUTLASS (étape 3.6).
  const bool strict = settings.preset != Preset::Custom;
  const bool aligned = even_dimensions(c.work.width, c.work.height);
  const bool cutlass = aligned && caps.span_fp8_cutlass && !hdr_source(p.video);
  // Au banc, mesurer le paquet explicitement demandé, jamais construire une variante de ce paquet.
  const std::vector<SpanVariantKind> wanted =
      direct_package
          ? std::vector<SpanVariantKind>{}
          : span_variant_order(tier,
                               SpanVariantCaps{.cutlass = cutlass,
                                               .native16 = aligned && native_span(p, caps, *c.model),
                                               .fp8 = caps.fp8,
                                               .int8 = caps.int8},
                               strict);
  if (tier == PrecisionTier::Performance && !caps.fp8)
    log->info("SPAN Performance (FP8) : ce moteur ne le calcule pas, variante INT8 ou FP16");
  const auto prepare_span = [&] {
    return prepare_engine(
        p, init, *c.backend, c.span_int8 ? c.span_int8->onnx : c.model->path,
        gpu::Shape{.dims = {1, 3, c.work.height, c.work.width}},
        EngineLabel{.name = c.span_int8 ? std::format("SPAN {}", variant_text(c.span_int8->kind)) : "SPAN",
                    .model = core::to_utf8(c.model->path.stem()),
                    .width = c.work.width,
                    .height = c.work.height},
        gpu::Lane::Upscale);
  };
  using Loaded = decltype(prepare_span());
  std::optional<Loaded> loaded;
  const SpanFp8Context fp8_context{.gpu_arch = caps.gpu_arch,
                                   .kernels_version = caps.span_fp8_kernels,
                                   .width = c.work.width,
                                   .height = c.work.height};
  const bool bench = p.options.bench_out.has_value();
  if (tier == PrecisionTier::Performance && !strict && cutlass) {
    auto ready = prepare_manual_fp8(p, init, c, settings, fp8_context);
    if (!ready || !*ready) return ready;
  }
  InnerFallbacks inner(p.stages, c.stage_notes, c.fallback_fresh);  // B08-02
  for (const SpanVariantKind kind : wanted) {
    std::optional<SpanInt8> found =
        usable_variant(kind, *c.model, variants, fp8_context, c.work, bench, strict);
    if (!found) continue;
    const std::string key = inner_key(std::format("span-variant {}", variant_text(kind)), library_name(p),
                                      c.model->path, c.work.width, c.work.height);
    if (inner.refused(ChainStage::Upscale, key) != nullptr) continue;
    c.span_int8 = std::move(found);
    loaded = prepare_span();
    if (*loaded) break;
    // « Annuler et regarder » n'est pas un refus de la variante : aucune autre ne se construit (A08-01).
    if (!engine_may_retry(loaded->error()))
      return stage_refused(std::move(loaded->error()), ChainStage::Upscale);
    log->warn("SPAN {} refusé ({}) : variante suivante ou SPAN FP16", variant_text(kind),
              loaded->error().detail);
    inner.failed(ChainStage::Upscale, key, loaded->error());
    c.span_int8.reset();
    loaded.reset();
  }
  // Le FP16 natif, repli de chaque cran (span_variant_order), ne rend pas le cran demandé.
  const bool tier_kept = c.span_int8 && c.span_int8->kind != SpanVariantKind::Fp16Cutlass;
  if (!tier_kept && tier != PrecisionTier::Balanced) warn_span_fallback(*log, tier);
  if (!loaded) loaded = prepare_span();
  if (!*loaded) return stage_refused(std::move(loaded->error()), ChainStage::Upscale);
  if (!**loaded) return false;
  c.engine = std::move(***loaded);
  return true;
}

// DistilDRBA fusionné (kernels/spec/drba_fused.h) : quatre petits moteurs et des noyaux de colle à la place
// du moteur entier, quand le backend le sait, que le réglage le veut et que le cran est Équilibre ; tout
// échec garde le moteur entier. Un refus retenu pour la séance (B08-02) le décline sans reconstruire.
DrbaFusedUse drba_fused_use(const ChainEngines& c, const PlaySettings& settings, InnerFallbacks& inner,
                            const std::string& fused_key) {
  DrbaFusedUse fused;
  fused.declined = drba_fused_declined(settings, c.backend->capabilities().drba_fused);
  if (settings.drba_fused && !fused.declined.empty())
    log_channel("app")->info("DistilDRBA fusionné non utilisé : {}", fused.declined);
  if (!fused.declined.empty()) return fused;
  if (const Refusal* before = inner.refused(ChainStage::Motion, fused_key)) {
    fused.declined = before->detail;
    fused.refused = before->code;
  }
  return fused;
}

// Le moteur DistilDRBA, la variante mouvement d'abord quand le warp suit SPAN ; pose drba_motion et
// drba_size.
std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> build_drba(Player& p,
                                                                               const gpu::BackendInit& init,
                                                                               ChainEngines& c,
                                                                               const PlaySettings& settings,
                                                                               DrbaFusedUse* fused) {
  // Warp après SPAN : la variante mouvement, un SPAN par source au lieu d'un par image créée.
  bool motion =
      settings.upscale && warp_after_span(settings.span_order, c.work.height * kSpanFactor, c.order_factor);
  // D4 : la variante mouvement estime à la taille de RIFE mouvement (720p pour un travail plus grand),
  // comme RIFE ; sans variante mouvement, l'image se refait à la taille de travail.
  const bool smaller = motion && c.rife_size.height < c.work.height;
  const WorkSize at = smaller ? c.rife_size : c.work;
  auto loaded = prepare_distil_drba(p, init, *c.backend, c.model_places, at.width, at.height, c.drba_align,
                                    settings.motion_precision, fused, &motion, smaller);
  // Sans variante mouvement, l'image se fait à la taille de travail : rien n'a été construit plus bas.
  if (smaller &&
      ((!loaded && loaded.error().key == kDrbaImageElsewhereKey) || (loaded && *loaded && !motion))) {
    if (fused != nullptr) *fused = DrbaFusedUse{.declined = fused->declined};
    loaded = prepare_distil_drba(p, init, *c.backend, c.model_places, c.work.width, c.work.height,
                                 c.drba_align, settings.motion_precision, fused, &motion);
  }
  c.drba_motion = loaded && *loaded && motion;
  c.drba_size = c.drba_motion ? at : c.work;
  if (c.drba_motion && smaller)
    log_channel("app")->info("DistilDRBA mouvement : estimé en {}x{}, warp en {}x{}", at.width, at.height,
                             c.work.width, c.work.height);
  return loaded;
}

// La voie mixte peut garder RIFE si DistilDRBA est refusé. Le choix CUDA direct propage le refus au lecteur.
// Faux : préparation annulée ; vrai : chargée ou refusée avec le repli de la voie mixte.
std::expected<bool, StageFailure> load_drba(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                            const PlaySettings& settings, InnerFallbacks& inner,
                                            const std::string& library) {
  const auto log = log_channel("app");
  const bool direct = settings.experimental.rife_cuda_direct && c.backend_name == "tensorrt";
  const std::string drba_key = inner_key(std::format("drba {}", name(settings.motion_precision)), library, {},
                                         c.work.width, c.work.height);
  if (!direct && inner.refused(ChainStage::Motion, drba_key) != nullptr) {
    log->info("DistilDRBA refusé plus tôt dans la séance : {}", c.rife_model ? "RIFE" : "sans interpolation");
    return true;
  }
  const std::string fused_key = inner_key("drba-fused", library, {}, c.work.width, c.work.height);
  DrbaFusedUse fused = direct ? DrbaFusedUse{} : drba_fused_use(c, settings, inner, fused_key);
  const bool try_fused = fused.declined.empty();
  auto loaded = build_drba(p, init, c, settings, try_fused ? &fused : nullptr);
  if (loaded && *loaded) {
    note_drba_fused(c, fused, try_fused);
    if (try_fused && fused.refused)
      inner.failed(ChainStage::Motion, fused_key, Refusal{*fused.refused, fused.declined});
  }
  // Annulée, la construction ne passe pas la main à RIFE : l'interpolation part, SPAN reste (A31-15).
  if (!loaded && (direct || !engine_may_retry(loaded.error())))
    return stage_refused(std::move(loaded.error()), ChainStage::Motion);
  if (!loaded) {
    log->warn("{} ; {}", loaded.error().detail, c.rife_model ? "RIFE à la place" : "sans interpolation");
    inner.failed(ChainStage::Motion, drba_key, loaded.error());
    p.ui.controls().warn(c.rife_model ? i18n::ui_tr("DistilDRBA unavailable: using RIFE")
                                      : i18n::ui_tr("DistilDRBA unavailable"),
                         host_now_us());
    return true;
  }
  if (!*loaded) return false;
  c.drba = std::move(**loaded);
  return true;
}

// Le moteur retenu : au journal et au rapport de problème (B39-02).
void announce_backend(spdlog::logger& log, const gpu::Backend& backend, const GpuFacts& facts,
                      const std::filesystem::path& library) {
  const auto& caps = backend.capabilities();
  log.info("backend {} ({}) depuis {}/{}", caps.name, caps.device_name,
           core::to_utf8(library.parent_path().filename()), core::to_utf8(library.filename()));
  note_report_fact("Backend",
                   std::format("{} sur {} · {}", caps.name, caps.device_name, caps.driver_version));
  if (const std::string rebar = rebar_text(facts); caps.name != "tensorrt" && rebar.rfind("inactif", 0) == 0)
    log.warn("Resizable BAR inactif : activer Above 4G Decoding et Resizable BAR dans le BIOS");
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
// Où RIFE mouvement estime. Au-delà de 720 lignes de travail (la 4K sans réduction), sur une copie réduite à
// 720p, le warp déformant les images de travail : la variante mouvement seulement. Le mélange léger de GMFSS
// (gmfss_light) : RIFE et GMFSS en 540 lignes.
WorkSize motion_size(const media::TrackInfo& video, const WorkSize& work, const PlaySettings& settings,
                     bool rife_image) {
  if (rife_image) return work;
  if (settings.gmfss_light && gmfss_wanted(settings) == GmfssUse::Middle && work.height > kGmfssLightHeight)
    return work_size(video.decoded_width(), video.decoded_height(), kGmfssLightHeight);
  return rife_motion_reduced(work, settings.motion_720p)
             ? work_size(video.decoded_width(), video.decoded_height(), kRifeMotionHeight)
             : work;
}

namespace {

// RIFE au cran de précision demandé : le graphe « _fp8 » ou « _fp32 » à côté du modèle quand il y est (FP8
// sur un moteur qui l'accélère seulement) ; le modèle tel que livré sinon.
void choose_rife_tier(ChainEngines& c, const PlaySettings& settings) {
  if (!c.rife_model || settings.motion_engine != MotionEngine::Rife ||
      settings.motion_precision == PrecisionTier::Balanced)
    return;
  const auto log = log_channel("app");
  const PrecisionTier tier = settings.motion_precision;
  if (tier == PrecisionTier::Performance && !c.backend->capabilities().fp8) {
    log->info("RIFE Performance (FP8) : ce moteur ne le calcule pas, Équilibre à la place");
  } else if (const std::filesystem::path variant = tier_variant(*c.rife_model, tier);
             variant != *c.rife_model) {
    log->info("RIFE {} : {}", label(tier), core::to_utf8(variant.filename()));
    c.rife_model = variant;
  } else {
    log->info("RIFE {} : aucun graphe {}, Équilibre à la place", label(tier), precision_text(tier));
  }
}

}  // namespace

Prepared prepare_chain_once(Player& p, const PlaySettings& settings) {
  const auto log = log_channel("app");
  const media::TrackInfo& video = p.video;
  ChainEngines c;
  take_trials(c, p.options);
  c.smooth_drawings =
      settings.rife_factor >= 2 && smooth_drawings_requested(settings) && !p.options.rife_image;
  const WorkSize logical_work = chain_work_size(settings, video.width, video.height);
  const WorkSize decoded{video.decoded_width(), video.decoded_height()};
  c.work = chain_work_size(settings, decoded.width, decoded.height);
  const bool span = take_upscaler(p, c, settings);
  if (span) {
    auto chosen = choose_model(p.options, p.paths.home, settings, p.paths.models);
    if (!chosen) return stage_refused(std::move(chosen.error()), ChainStage::Upscale);
    if (!span_unshuffle_fits(core::to_utf8(chosen->path.filename()), logical_work))
      return stage_refused(
          Refusal{.code = RefusalCode::ShapeInvalid,
                  .detail = std::format("SPAN unshuffle : travail {}x{} impair ; pas de réduction implicite",
                                        logical_work.width, logical_work.height),
                  .key = std::string(kSpanOddSizeKey)},
          ChainStage::Upscale);
    c.model = std::move(*chosen);
  }
  c.factor = c.model ? kSpanFactor : 1;
  c.order_factor = order_factor(settings, display_refresh_hz(p.screen.window()), fps_of(p.video.frame_rate));
  const bool reduced = c.work != decoded;
  c.reduce = video.decoded_crop() ? i18n::tr_format("{}x{} → {}x{} (decoder crop)", video.width, video.height,
                                                    decoded.width, decoded.height)
                                  : std::format("{}x{}", video.width, video.height);
  if (reduced) c.reduce += std::format(" → {} {}x{}", label(settings.downscale), c.work.width, c.work.height);
  // Spline36 ne tient que 32 prises : au-delà d'un rapport d'environ 5,3 le filtre est tronqué.
  constexpr double kSplineMaxRatio = 5.3;
  if (reduced && settings.downscale == Downscale::Spline36 &&
      static_cast<double>(decoded.width) / c.work.width > kSplineMaxRatio)
    log->warn(
        "réduction Spline36 de {}x{} vers {}x{} : rapport au-delà de 5,3, filtre tronqué ; Area ou une "
        "hauteur de travail plus haute l'évite",
        decoded.width, decoded.height, c.work.width, c.work.height);
  const GpuFacts gpu = gpu_facts(p.screen);
  log->info("GPU : {}", gpu_line(gpu));
  note_gpu_facts(gpu, settings, p.screen.device());
  if (auto told = note_render_device(p.screen.window(), p.display ? p.display->connector : std::string(),
                                     p.screen.device(), settings.smooth_motion);
      told && p.notice.empty())
    p.notice = std::move(*told);
  const std::span<const std::string_view> rife_order = rife_preference(gpu);
  auto rife_found = choose_rife_model(p.options, p.paths.home, settings, rife_order, p.paths.models);
  if (rife_found) c.rife_choice = std::move(*rife_found);
  if (c.rife_choice) c.rife_model = c.rife_choice->path;
  c.model_places = motion_model_dirs(p.paths, c.rife_choice, p.options.gmfss_dir);
  c.drba_found = find_distil_drba(c.model_places).has_value();
  const bool shots_drba = drba_for_shots(c, settings);  // l'Auto plan par plan, en plus de RIFE
  const bool want_drba =
      settings.rife_factor >= 2 && (settings.motion_engine == MotionEngine::DistilDrba || shots_drba);
  const bool want_gmfss_only = gmfss_wanted(settings) == GmfssUse::Only;
  if (settings.rife_factor >= 2 && !c.rife_model && !(want_drba && c.drba_found) && !want_gmfss_only)
    return stage_refused(std::move(rife_found.error()), ChainStage::Motion);
  show_loading(p.screen, p.ui, i18n::ui_tr("Loading"));
  const gpu::BackendInit init = chain_backend_init(p, settings, c.order_factor);
  // En cas de refus, le backend survit à ses moteurs dans p.spare_backend.
  const struct SpareBackend {
    Player& p;
    ChainEngines& c;
    ~SpareBackend() {
      if (!c.backend) return;
      c.backend->drain();  // comme ~ChainEngines, avant que ses moteurs partent
      p.spare_backend = std::move(c.backend);
    }
  } spare{p, c};
  if (p.spare_backend) {
    c.backend = std::move(p.spare_backend);
  } else {
    auto backend = run_pumped<BackendLibrary::Instance>(  // B29-09 : la fenêtre pompée
        "backend", [library = p.library, init] { return BackendLibrary::create(library, init); });
    if (!backend) return stage_refused(std::move(backend.error()), std::nullopt);
    c.backend = std::move(*backend);
  }
  c.backend_name = c.backend->capabilities().name;
  announce_backend(*log, *c.backend, gpu, p.library->path());

  if (c.model) {
    auto upscaled = load_span(p, init, c, settings);
    if (!upscaled) return std::unexpected(std::move(upscaled.error()));
    if (!*upscaled) return std::nullopt;
  }
  c.rife_size = motion_size(video, c.work, settings, p.options.rife_image);
  InnerFallbacks inner(p.stages, c.stage_notes, c.fallback_fresh);
  const std::string library = library_name(p);
  auto temporal = load_temporal_fix(p, init, c, settings, inner, library);
  if (!temporal) return std::unexpected(std::move(temporal.error()));
  if (!*temporal) return std::nullopt;
  if (want_drba) {
    auto drba = load_drba(p, init, c, settings, inner, library);
    if (!drba) return std::unexpected(std::move(drba.error()));
    if (!*drba) return std::nullopt;
    c.drba_by_shot = shots_drba && c.drba != nullptr;  // RIFE se charge aussi
  }
  choose_rife_tier(c, settings);
  auto rife = load_motion(p, init, c, settings, inner, library);
  if (!rife) return std::unexpected(std::move(rife.error()));
  if (!*rife) return std::nullopt;
  if (want_gmfss_only && !c.interpolates())
    return stage_refused(
        Refusal{RefusalCode::FieldMissing, "GMFSS seul : aucun moteur GMFSS ni RIFE de repli chargé"},
        ChainStage::Motion);
  settle_shot_plan(c);
  return std::optional<ChainEngines>(std::move(c));
}

}  // namespace

}  // namespace kirari::app::play
