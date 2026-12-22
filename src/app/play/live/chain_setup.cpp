// Preparing an opening of the chain (the contract is in chain_setup.h): card facts, engine labels (played
// facts and decoder: chain_facts.cpp), prepare_chain which remembers each refused stage and retries without
// it, then loading the backend, SPAN and DistilDRBA (RIFE and GMFSS: chain_rife.cpp, chain_gmfss.cpp).
#include "app/play/live/chain_setup.h"

#include <algorithm>
#include <format>
#include <span>
#include <string_view>
#include <utility>

#include "app/play/engines/drba_model.h"
#include "app/play/engines/motion_model.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_verdict.h"
#include "app/play/player/model_lookup.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/resource_usage.h"
#include "app/play/screen/display_gpu.h"
#include "app/play/screen/host_facts.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/chain_notices.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/fused_choice.h"
#include "chain/plan/reference_card.h"
#include "chain/plan/source_fit.h"
#include "core/ansi_path.h"
#include "core/auto_limits.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- Report facts ---

namespace {

// What the "Report a problem" report says about the card and the played preset.
void note_gpu_facts(const GpuFacts& gpu, const PlaySettings& settings, const GpuDevice& device) {
  note_report_fact("GPU", gpu_line(gpu));
  note_preset_facts(settings);  // preset and changed settings
  if (device.vendor() == GpuVendor::Nvidia) note_report_fact("NVIDIA driver", device.driver_version);
}

// The facts of a previous chain (another video, a retry of the user) would read as this one's in the report.
// "CUDA lanes" stays: it belongs to the backend, which outlives the chain.
void forget_chain_facts() {
  for (const std::string_view fact : {"Engine build", "SPAN precision"}) forget_report_fact(fact);
}

// The wanted precision level is not held: the log and the report say so.
void warn_span_fallback(spdlog::logger& log, PrecisionTier tier) {
  log.warn("SPAN {}: no usable variant, FP16 instead", label(tier));
  note_report_fact("SPAN precision", std::string("FP16 instead of ") + std::string(label(tier)));
}

}  // namespace

// --- Labels and gpu stage ---

std::string_view ChainEngines::motion_name() const {
  if (gmfss_use == GmfssUse::Only) return "GMFSS";
  return use_drba() ? "DistilDRBA" : "RIFE";
}

std::string ChainEngines::motion_label(const PlaySettings& settings) const {
  // With "Estimate motion at 720p", beyond 720 work rows, the flow is estimated on a reduced copy
  // (kRifeMotionHeight) then the warp applies it at the work size. A loss of precision accepted for speed
  // (RIFE pass about twice as short): it is said, for GMFSS too.
  const bool gmfss = gmfss_use == GmfssUse::Only;
  const int estimated = gmfss && gmfss_motion_720p ? kRifeMotionHeight
                        : gmfss                    ? work.height
                        : drba_motion              ? drba_size.height
                        : rife_motion              ? rife_size.height
                                                   : work.height;
  const std::string reduced =
      estimated < work.height
          ? i18n::tr_format(" · motion estimated at {}p (speed gain not measured)", estimated)
          : std::string();
  const std::string cadence = settings.rife_auto ? i18n::tr("Auto") : factor_text(factor_of(settings));
  if (use_drba()) {
    const std::string_view implementation = backend_name == "cuda" ? i18n::tr(" · Direct CUDA")
                                            : drba_fused           ? i18n::tr(" fused")
                                                                   : "";
    return std::format("DistilDRBA {}{}{} · ", cadence, implementation, reduced);
  }
  if (gmfss) return std::format("GMFSS union {}{} · ", cadence, reduced);
  if ((rife || rife_motion) && rife_model) {
    const std::string_view implementation = rife_cuda_direct ? i18n::tr(" · Direct CUDA")
                                            : rife_fused     ? i18n::tr(" fused")
                                                             : "";
    return std::format("RIFE {} · {}{}{} · ", cadence, core::to_utf8(rife_model->stem()), implementation,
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
                     span_variant ? std::string(variant_text(span_variant->kind)) : std::string("FP16"),
                     backend_name, reduce, work.width * factor, work.height * factor);
}

UpscaleSetup ChainEngines::upscale(const PlaySettings& settings, std::shared_ptr<LiveSettings> live,
                                   const MasterClock* clock, int width, int height,
                                   std::vector<RingSlotDesc> slots) const {
  const WorkSize sized = chain_work_size(settings, width, height);
  // Shot by shot in playback only (the clock and the pre-analysis shots): the export keeps RIFE.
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
      .span_reuse = SpanReuseSetup{.check = span_tiles_check},
      .rife = rife.get(),
      .rife_motion = rife_motion.get(),
      .rife_planes = rife_planes,
      .distil_drba = drba_by_shot && !by_shot ? nullptr : drba.get(),
      .drba_motion = drba_motion,
      .drba_by_shot = by_shot,
      .temporal_by_shot = shot_plan && temporal_fix != nullptr && clock != nullptr,
      .drba_fused = drba_fused,
      .rife_factor = factor_of(settings),
      .one_lane = one_lane,
      .span_early = clock != nullptr,
      .live = std::move(live),
      .clock = clock,
      .source_width = width,
      .source_height = height,
      .work_width = sized.width,
      .work_height = sized.height,
      .rife_width = motion.width,
      .rife_height = motion.height,
      .warp_after_span = warp_after_span(settings.span_order, sized.height * kSpanFactor, order_factor),
      // In playback (clock present), an instant already past is neither computed nor written, in Fast as at a
      // constant step: the frame would be thrown away by presentation.
      .late_fate = clock != nullptr,
      .smooth_drawings = held_extras().smooth_drawings,
      .gmfss = {.use = gmfss_use,
                .pair = gmfss_pair.get(),
                .fusion = gmfss_fusion.get(),
                .direct_splats = reference_card},
      .warp =
          settings.cubic_warp && rife_motion ? kernels::RifeWarp::CatmullRom : kernels::RifeWarp::Bilinear,
      // Global motion (kernels/spec/warp_pan.h), always: the warp of motion RIFE and of motion DistilDRBA.
      // The former "Stable slow pans" box (steady_slow_pans) is retired: negligible cost, and no known case
      // where turning it off helps.
      .pan_lock = rife_motion || drba_motion,
      .slots = std::move(slots)};
}

// --- Opening: refused stages and successive attempts ---

namespace {

using Prepared = std::expected<std::optional<ChainEngines>, StageFailure>;

Prepared prepare_chain_once(Player& p, const PlaySettings& settings);

// The opening's shape (chain_shape.h): the ring of these settings and the warp order the loaded engines took
// (c.order_factor), with the screen and the source they come from.
void note_opened(ChainEngines& c, const Player& p, const PlaySettings& settings) {
  c.opened = {.display_hz = display_refresh_hz(p.screen.window()),
              .source_fps = fps_of(p.video.frame_rate),
              .output_height = c.work.height * kSpanFactor,
              .span = c.engine != nullptr,
              .rife_loaded = c.interpolates()};
  c.opened.drba = c.use_drba();  // shot by shot: RIFE stays the chain's engine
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

namespace {

// A decoder that crops the source: said in the log and on screen, the export being unavailable.
void note_decode_crop(Player& p) {
  if (!p.video.decoded_crop()) return;
  log_channel("app")->warn("source {}x{}: decode crop to {}x{} (export unavailable)", p.video.width,
                           p.video.height, p.video.decoded_width(), p.video.decoded_height());
  const auto crop =
      i18n::ui_tr_format("Source {}x{}: playback crops to {}x{}; export unavailable", p.video.width,
                         p.video.height, p.video.decoded_width(), p.video.decoded_height());
  p.notice = p.notice.empty() ? crop : p.notice + i18n::Translated::data(" · ") + crop;
}

// What the preparation leaves aside, in the log: the stage or the part (TemporalFix) and what happened.
void log_stage_note(spdlog::logger& log, const StageNote& note) {
  const bool temporal = note.part == StagePart::TemporalFix;
  const char* what = temporal                            ? "temporal stabilization"
                     : note.stage == ChainStage::Upscale ? "SPAN"
                                                         : "interpolation";
  const char* change = note.change == StageChange::Cancelled ? "build cancelled, playing without it"
                                                             : "refused, playing without it";
  log.warn("{}: {} ({})", what, change, note.refusal.detail);
}

}  // namespace

std::string library_name(const Player& p) {
  return p.library ? core::to_utf8(p.library->path().filename()) : std::string();
}

std::expected<std::optional<ChainEngines>, Refusal> prepare_chain(Player& p, const PlaySettings& settings,
                                                                  StageMemory* memory) {
  const auto log = log_channel("app");
  p.ui.preparing(settings);  // the menu opened during the preparation shows this chain (loading_settings.h)
  // Without session memory (export, benchmark), a memory of this call: the levels fall back, nothing else.
  StageMemory local;
  StageMemory& refused = memory != nullptr ? *memory : local;
  forget_report_fact("Kernel verdict");  // this opening's, set again if it runs under CUDA
  // One build instance for the whole opening, returned on the way out (not during playback).
  p.builder = std::make_shared<BackendLibrary::Instance>();
  const struct BuilderRelease {
    Player& p;
    ~BuilderRelease() {
      p.builder.reset();
      p.spare_backend.reset();
      return_free_memory();  // what the build left free in the allocator's arenas
    }
  } builder_release{p};
  // The refusal signature keeps the logical source: a model refused on an odd stream must not be refused on
  // another even stream of the crop's size.
  const int width = p.video.width;
  const int height = p.video.height;
  note_decode_crop(p);
  const StageRates rates{display_refresh_hz(p.screen.window()), fps_of(p.video.frame_rate)};
  // Interpolation at an anime frame rate only (source_fit.h), for playback as for the export. settings stays
  // the user's choice: the next video, at 23.976, is interpolated again.
  PlaySettings fitted = settings;
  if (motion_off_for_rate(settings, rates.source_fps)) {
    log->info("interpolation off: source at {:.3f} fps, not an anime cadence", rates.source_fps);
    fitted.rife_factor = 0;
    fitted.rife_auto = false;
    if (p.notice.empty())
      p.notice =
          i18n::ui_tr_format("Interpolation off: {:.2f} fps is not an anime frame rate", rates.source_fps);
  }
  forget_chain_facts();
  // Each round remembers one more refusal: TemporalFix, SPAN and interpolation, each possibly once under CUDA
  // and once more under Vulkan after a verdict move, then a last attempt without them. The move itself is not
  // a refusal and takes no round.
  constexpr int kAttempts = 7;
  std::optional<StageFailure> last;
  bool moved_to_vulkan = false;  // by a refused verdict, in an earlier round
  for (int attempt = 0; attempt < kAttempts; ++attempt) {
    // Read at each round: the verdict can move the chain from CUDA to Vulkan between two rounds, and a
    // refusal is remembered under the module it was tried on.
    const std::string library = library_name(p);
    std::optional<StagePlan> plan =
        plan_stages(fitted, refused, width, height, library, p.options.file, memory != nullptr, rates);
    if (!plan) break;  // a refused stage that only playback can leave aside
    for (const StageNote& note : plan->notes) log_stage_note(*log, note);
    auto chain = prepare_chain_once(p, plan->settings);
    if (chain) {
      if (*chain) {
        ChainEngines& c = **chain;
        c.moved_to_vulkan = moved_to_vulkan;
        note_opened(c, p, plan->settings);
        // The fused one falling back to the whole network is said on screen, not only in the log; once, at
        // its refusal, not at each reopening that takes up the remembered fallback.
        if (p.notice.empty() && c.fallback_fresh) p.notice = fused_refusal_notice(c.opened);
        c.played = std::move(plan->settings);
        c.stage_notes.insert(c.stage_notes.begin(), plan->notes.begin(), plan->notes.end());
      }
      return std::move(*chain);
    }
    StageFailure& failure = chain.error();
    if (failure.refusal.key == kWindowClosedKey) return std::nullopt;  // window closed, like "q"
    // The verdict moved the chain to Vulkan: the same round again on it, nothing remembered, or, for a
    // preset in playback, an empty chain marked moved at once (run_chain derives it again for Vulkan's tier).
    if (restarts_on_vulkan(failure)) {
      if (after_vulkan_move(settings, memory != nullptr) == AfterVulkanMove::Rederive) {
        log->info("kernel verdict: the chain is derived again for Vulkan before it loads");
        ChainEngines moved;
        moved.moved_to_vulkan = true;
        return std::optional<ChainEngines>(std::move(moved));
      }
      if (!std::exchange(moved_to_vulkan, true)) --attempt;  // one move, which takes no round
      continue;
    }
    // A dropped video stops the whole preparation: nothing is remembered, playback moves to it. A lost device
    // is not a stage refusal: the whole chain stops, the restart follows.
    if (!failure.stage || preparation_stopped(failure.refusal) ||
        failure.refusal.code == RefusalCode::DeviceLost)
      return std::unexpected(std::move(failure.refusal));
    // The refusal remembered under the signature of the stage as it was tried: what follows (this round, the
    // next video, a reopening) does not rebuild it.
    const ChainStage stage = *failure.stage;
    log->warn("{} refused: {}", stage == ChainStage::Upscale ? "SPAN" : "interpolation",
              failure.refusal.detail);
    // The end of the build log goes with "Report a problem". A cancellation is not a failure to report.
    if (!watch_now(failure.refusal)) note_build_failure(name(failure.refusal.code), failure.refusal.detail);
    // TemporalFix refused alone (a verdict without Vulkan) goes like its refusal in playback: SPAN stays.
    const std::string signature =
        !failure.temporal_fix        ? stage_signature(stage, plan->settings, width, height, library, rates)
        : watch_now(failure.refusal) ? temporal_cancel_signature(library)
                                     : temporal_refusal_signature(library, width, height);
    refused.remember({.stage = stage,
                      .signature = signature,
                      .refusal = failure.refusal,
                      .cancelled = watch_now(failure.refusal),
                      .file = p.options.file});
    last = std::move(failure);
  }
  return std::unexpected(last ? std::move(last->refusal)
                              : Refusal{RefusalCode::BuilderFailed, "chain refused"});
}

// --- Loading helpers ---

namespace {

// What the loaded DistilDRBA took: the fused one, or the whole one after a refusal of the fused one.
void note_drba_fused(ChainEngines& c, const DrbaFusedUse& fused, bool tried) {
  c.drba_fused = fused.used;
  c.drba_fused_refused = fused.refused;
  if (fused.used)
    log_channel("app")->info("fused DistilDRBA: four pieces and glue kernels");
  else if (tried)
    log_channel("app")->warn("fused DistilDRBA unavailable ({}): whole DistilDRBA", fused.declined);
}

// GMFSS alone gains from the three lanes (−3.6 % per instant on a 4070 Ti, three series); --one-lane keeps a
// single lane, for profiling. Then shot by shot (settle_shot_plan).
void settle_chain(ChainEngines& c, const PlayOptions& o) {
  if (c.gmfss_use == GmfssUse::Only && !o.one_lane) c.one_lane = false;
  settle_shot_plan(c);
}

}  // namespace

void take_trials(ChainEngines& c, const PlayOptions& o) {
  // A single lane except for GMFSS alone (settle_chain): on a 4070 Ti in native CUDA (SPAN ×2 to 4K, RIFE,
  // TemporalFix), the three lanes make 149.7 frames per second in motion against 157.6 with one queue.
  c.one_lane = true;
  c.skip_held = o.skip_held;
  c.span_tiles_check = o.span_tiles_check;
  c.shot_plan = o.shot_plan;
}

namespace {

// A refusal from the stage that returns it: the chain can be prepared without it (stage_fallback.h).
std::unexpected<StageFailure> stage_refused(Refusal refusal, std::optional<ChainStage> stage) {
  return std::unexpected(StageFailure{.refusal = std::move(refusal), .stage = stage});
}

// --- SPAN ---

// The variant of this kind: the native package drawn from the ONNX, or the INT8 SPAN placed next to it;
// nothing if it is missing or cannot be made (ArtCNN, disk, other SHA).
std::optional<SpanVariant> usable_variant(SpanVariantKind kind, const ModelChoice& model,
                                          const std::filesystem::path& variants) {
  auto native = kind == SpanVariantKind::Int8 ? int8_variant(model.path, variants)
                                              : native_variant(kind, model.path, variants);
  if (!native) log_channel("app")->info("SPAN {}: {}", variant_text(kind), native.error().detail);
  // INT8 is a precision given up for speed: its loss is in its receipt, its gain is not measured.
  if (native && kind == SpanVariantKind::Int8)
    log_channel("app")->info(
        "SPAN INT8: a speed option, loss against FP16 in its receipt (tools/span/models: "
        "38.5 to 41.8 dB on average), speed gain not measured");
  return native ? std::optional<SpanVariant>(std::move(*native)) : std::nullopt;
}

// The level's SPAN variant (precision.h, span_variants.h): Performance the INT8 under Vulkan; Balanced the
// native FP16; Quality the native SPAN with f32 sums, then the native FP16 as a fallback (RTX 40 and 50).
// Each variant refused at load time (another GPU, a size the kernels do not take, a CUDA error, a load-time
// check) gives way to the next, and the last to the chosen SPAN as is. False: the window closed.
std::expected<bool, StageFailure> load_span(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                            const PlaySettings& settings) {
  if (!c.model) return true;  // nothing to load: the caller only comes with a model
  const auto log = log_channel("app");
  const std::filesystem::path variants = paths::derived_models(p.paths);
  const gpu::BackendCaps caps = c.backend->capabilities();
  const PrecisionTier tier = settings.span_precision;
  const SpanVariantCaps span_caps = span_loading_caps(caps, *c.model, c.work);
  const std::vector<SpanVariantKind> wanted = span_variant_order(tier, span_caps);
  const auto prepare_span = [&] {
    return prepare_engine(
        p, init, *c.backend, c.span_variant ? c.span_variant->onnx : c.model->path,
        gpu::Shape{.dims = {1, 3, c.work.height, c.work.width}},
        EngineLabel{
            .name = c.span_variant ? std::format("SPAN {}", variant_text(c.span_variant->kind)) : "SPAN",
            .model = core::to_utf8(c.model->path.stem()),
            .width = c.work.width,
            .height = c.work.height},
        gpu::Lane::Upscale);
  };
  using Loaded = decltype(prepare_span());
  std::optional<Loaded> loaded;
  InnerFallbacks inner(p.stages, c.stage_notes, c.fallback_fresh);
  for (const SpanVariantKind kind : wanted) {
    std::optional<SpanVariant> found = usable_variant(kind, *c.model, variants);
    if (!found) continue;
    const std::string key = inner_key(std::format("span-variant {}", variant_text(kind)), library_name(p),
                                      c.model->path, c.work.width, c.work.height);
    if (inner.refused(ChainStage::Upscale, key) != nullptr) continue;
    c.span_variant = std::move(found);
    loaded = prepare_span();
    if (*loaded) break;
    // "Cancel and watch" is not a refusal of the variant: no other is built.
    if (!engine_may_retry(loaded->error()))
      return stage_refused(std::move(loaded->error()), ChainStage::Upscale);
    log->warn("SPAN {} refused ({}): next variant or FP16 SPAN", variant_text(kind), loaded->error().detail);
    inner.failed(ChainStage::Upscale, key, loaded->error());
    c.span_variant.reset();
    loaded.reset();
  }
  // The native FP16, fallback of each level (span_variant_order), does not deliver the requested level.
  const bool tier_kept = c.span_variant && c.span_variant->kind != SpanVariantKind::Fp16Native;
  if (!tier_kept && tier != PrecisionTier::Balanced) warn_span_fallback(*log, tier);
  if (!loaded) loaded = prepare_span();
  if (!*loaded) return stage_refused(std::move(loaded->error()), ChainStage::Upscale);
  if (!**loaded) return false;
  c.engine = std::move(***loaded);
  return true;
}

// The chain released and moved to Vulkan after a refused verdict (chain_verdict.h): the round starts again
// there. Without Vulkan to take it over, the refused stage goes (prepare_chain remembers it and prepares
// the chain without it, "Retry" brings it back); a refusal no stage carries (the ingestion, a kept crash)
// leaves the CUDA chain, said on screen.
std::optional<StageFailure> moved_to_vulkan(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                            const ChainVerdict& refused) {
  if (auto moved = move_chain_to_vulkan(p, init, c, refused.judgement); !moved) {
    const auto log = log_channel("app");
    const i18n::Translated said =
        refused.stage
            ? i18n::ui_tr(
                  "Our CUDA kernels were refused on this card and Vulkan cannot take over: playing "
                  "without the refused stage (see log)")
            : i18n::ui_tr("Our CUDA kernels were refused on this card and Vulkan cannot take over (see log)");
    p.notice = p.notice.empty() ? said : p.notice + i18n::Translated::data(" · ") + said;
    if (refused.stage) {
      log->warn("kernel verdict: no Vulkan to take over ({}); {} goes", moved.error().detail,
                refused.judgement.refused);
      return refused.stage;
    }
    log->warn("kernel verdict: no Vulkan to take over ({}); the CUDA chain stays", moved.error().detail);
    return std::nullopt;
  }
  return moved_to_vulkan_failure();
}

// SPAN, then a refusal of its kernels already kept on this card: the other networks are not loaded under CUDA
// for nothing.
std::expected<bool, StageFailure> load_judged_span(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                   const PlaySettings& settings) {
  auto loaded = load_span(p, init, c, settings);
  if (!loaded || !*loaded || !span_refusal_kept(p, init, c)) return loaded;
  const std::string label = std::format("SPAN {}x{} (verdict kept)", c.work.width, c.work.height);
  const ChainVerdict kept{
      .judgement = {.check = KernelCheck::Refused, .refused = label},
      .stage = StageFailure{
          .refusal = {.code = RefusalCode::FeatureUnavailable,
                      .detail = std::format("kernel verdict: {} refused, no Vulkan to take over", label)},
          .stage = ChainStage::Upscale}};
  if (auto moved = moved_to_vulkan(p, init, c, kept)) return std::unexpected(std::move(*moved));
  return true;
}

// The loaded chain refused as a whole: GMFSS alone without any engine, or a native network that the verdict
// refuses against the Vulkan reference (the chain then moves to Vulkan).
std::optional<StageFailure> loaded_chain_refused(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                 const PlaySettings& settings, bool gmfss_only) {
  if (gmfss_only && !c.interpolates())
    return stage_refused(
               Refusal{RefusalCode::FieldMissing, "GMFSS alone: no GMFSS engine and no fallback RIFE loaded"},
               ChainStage::Motion)
        .error();
  const ChainVerdict judged = check_chain_kernels(p, init, c, settings);
  if (!moves_to_vulkan(judged.judgement)) return std::nullopt;
  return moved_to_vulkan(p, init, c, judged);
}

// --- DistilDRBA ---

// Fused DistilDRBA (kernels/spec/drba_fused.h): four small engines and glue kernels in place of the whole
// engine, when the backend can do it, the setting wants it and the level is Balanced; any failure keeps the
// whole engine. A refusal remembered for the session declines it without rebuilding.
DrbaFusedUse drba_fused_use(const ChainEngines& c, const PlaySettings& settings, InnerFallbacks& inner,
                            const std::string& fused_key) {
  DrbaFusedUse fused;
  fused.declined = drba_fused_declined(settings, c.backend->capabilities().drba_fused);
  if (settings.drba_fused && !fused.declined.empty())
    log_channel("app")->info("fused DistilDRBA not used: {}", fused.declined);
  if (!fused.declined.empty()) return fused;
  if (const Refusal* before = inner.refused(ChainStage::Motion, fused_key)) {
    fused.declined = before->detail;
    fused.refused = before->code;
  }
  return fused;
}

// The DistilDRBA engine, the motion variant first when the warp follows SPAN, or without upscaling; sets
// drba_motion and drba_size.
std::expected<std::optional<std::unique_ptr<gpu::Engine>>, Refusal> build_drba(Player& p,
                                                                               const gpu::BackendInit& init,
                                                                               ChainEngines& c,
                                                                               const PlaySettings& settings,
                                                                               DrbaFusedUse* fused) {
  // Warp after SPAN: the motion variant, one SPAN per source instead of one per created frame. Without
  // upscaling too (except GMFSS): the warp then reads the graded copies of each source (upscale_start.cpp,
  // graded_copies) and the HDR grade runs once per source instead of for each displayed frame; the image
  // variant returned frames that the screen graded every one of, 165 times per second at 165 Hz. The same
  // graph, whose final warp is redone identically (onnx::with_drba_motion_outputs).
  const bool upscaled_motion =
      settings.upscale && warp_after_span(settings.span_order, c.work.height * kSpanFactor, c.order_factor);
  const bool unscaled_motion = !settings.upscale && gmfss_wanted(settings) == GmfssUse::Off;
  bool motion = upscaled_motion || unscaled_motion;
  // The motion variant estimates at motion RIFE's size (720p for larger work), like RIFE; without a motion
  // variant, the image is redone at the work size. Without upscaling, the estimate stays at the work size,
  // like the image variant it replaces.
  const bool smaller = upscaled_motion && c.rife_size.height < c.work.height;
  const WorkSize at = smaller ? c.rife_size : c.work;
  auto loaded =
      prepare_distil_drba(p, init, *c.backend, c.model_places, at.width, at.height, fused, &motion, smaller);
  // Without a motion variant, the image is made at the work size: nothing was built lower.
  if (smaller &&
      ((!loaded && loaded.error().key == kDrbaImageElsewhereKey) || (loaded && *loaded && !motion))) {
    if (fused != nullptr) *fused = DrbaFusedUse{.declined = fused->declined};
    loaded =
        prepare_distil_drba(p, init, *c.backend, c.model_places, c.work.width, c.work.height, fused, &motion);
  }
  c.drba_motion = loaded && *loaded && motion;
  c.drba_size = c.drba_motion ? at : c.work;
  if (c.drba_motion && smaller)
    log_channel("app")->info("DistilDRBA motion: estimated at {}x{}, warp at {}x{}", at.width, at.height,
                             c.work.width, c.work.height);
  return loaded;
}

// The mixed path can keep RIFE if DistilDRBA is refused. The direct CUDA choice propagates the refusal to the
// player. False: preparation cancelled; true: loaded, or refused with the mixed path's fallback.
std::expected<bool, StageFailure> load_drba(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                            const PlaySettings& settings, InnerFallbacks& inner,
                                            const std::string& library) {
  const auto log = log_channel("app");
  const bool direct = c.backend_name == "cuda";
  const std::string drba_key = inner_key("drba", library, {}, c.work.width, c.work.height);
  // A missing model is not a kernel that fails: RIFE takes its place under CUDA too, rather than the whole
  // interpolation going for the session.
  if (!c.drba_found && c.rife_model) {
    log->warn("DistilDRBA: model not found in the motion folders, RIFE instead");
    p.ui.controls().warn(i18n::ui_tr("DistilDRBA unavailable: using RIFE"), host_now_us());
    return true;
  }
  if (!direct && inner.refused(ChainStage::Motion, drba_key) != nullptr) {
    log->info("DistilDRBA refused earlier in the session: {}",
              c.rife_model ? "RIFE" : "without interpolation");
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
  // Cancelled, the build does not hand over to RIFE: interpolation goes, SPAN stays.
  if (!loaded && (direct || !engine_may_retry(loaded.error())))
    return stage_refused(std::move(loaded.error()), ChainStage::Motion);
  if (!loaded) {
    log->warn("{} ; {}", loaded.error().detail, c.rife_model ? "RIFE instead" : "without interpolation");
    inner.failed(ChainStage::Motion, drba_key, loaded.error());
    p.ui.controls().warn(c.rife_model ? i18n::ui_tr("DistilDRBA unavailable: using RIFE")
                                      : i18n::ui_tr("DistilDRBA unavailable"),
                         host_now_us());
    return true;
  }
  if (!*loaded) return false;
  c.drba = std::move(**loaded);
  // The graph prepare_distil_drba took at this size, for the verdict's reference.
  if (direct) {
    if (const auto found = find_distil_drba(c.model_places))
      c.native_networks.push_back({.role = NativeRole::Drba,
                                   .model = found->path,
                                   .size = c.drba_size,
                                   .geometry = kernels::rife_geometry(c.drba_size.width, c.drba_size.height),
                                   .motion = c.drba_motion});
  }
  return true;
}

// --- One preparation of the chain ---

// The chosen engine: in the log and in the problem report.
void announce_backend(spdlog::logger& log, const gpu::Backend& backend, const GpuFacts& facts,
                      const std::filesystem::path& library) {
  const auto& caps = backend.capabilities();
  log.info("backend {} ({}) from {}/{}", caps.name, caps.device_name,
           core::to_utf8(library.parent_path().filename()), core::to_utf8(library.filename()));
  note_report_fact("Backend", std::format("{} on {} · {}", caps.name, caps.device_name, caps.driver_version));
  if (caps.name != "cuda" && rebar_inactive(facts))
    log.warn("Resizable BAR inactive: enable Above 4G Decoding and Resizable BAR in the BIOS");
}

// Where motion RIFE estimates. Beyond 720 work rows (4K without reduction), on a copy reduced to 720p, the
// warp deforming the work frames: the motion variant only.
WorkSize motion_size(const media::TrackInfo& video, const WorkSize& work, const PlaySettings& settings,
                     bool rife_image) {
  if (rife_image) return work;
  return rife_motion_reduced(work, settings.motion_720p)
             ? work_size(video.decoded_width(), video.decoded_height(), kRifeMotionHeight)
             : work;
}

// The interpolation an opening wants, decided before its backend exists.
struct WantedMotion {
  bool drba = false;        // DistilDRBA chosen, or shot by shot
  bool shots_drba = false;  // the shot-by-shot Auto: DistilDRBA in addition to RIFE
  bool gmfss_only = false;
};

// The engines of an opening on c's backend: SPAN (and a kept refusal of it), TemporalFix, DistilDRBA, RIFE
// or GMFSS, the shot-by-shot settlement, then the verdict.
Prepared load_engines(Player& p, const gpu::BackendInit& init, ChainEngines& c, const PlaySettings& settings,
                      const WantedMotion& wanted);

// BackendLibrary::create refused at an opening: the other installed engines, like at the first opening, the
// first that creates replacing p.library for the session (said on screen). A lost device or a closed
// window is returned as it is, like the refusal when no other engine creates.
std::expected<BackendLibrary::Instance, Refusal> other_backend(Player& p, const gpu::BackendInit& init,
                                                               const Refusal& refused) {
  const auto log = log_channel("app");
  if (refused.code == RefusalCode::DeviceLost || refused.code == RefusalCode::Cancelled)
    return std::unexpected(refused);
  const std::string current = library_name(p);
  log->warn("backend {} refused at this opening ({}: {}): the other engines are tried", current,
            name(refused.code), refused.detail);
  std::vector<std::filesystem::path> others = backend_candidates(p.paths);
  std::erase_if(others, [&](const std::filesystem::path& path) {
    return p.library && path.filename() == p.library->path().filename();
  });
  if (others.empty()) return std::unexpected(refused);
  auto library = run_pumped<std::shared_ptr<BackendLibrary>>(
      "backend", [others, init] { return BackendLibrary::choose(others, init); });
  if (!library) {
    log->warn("no other engine opens: {}", library.error().detail);
    if (library.error().code == RefusalCode::DeviceLost || library.error().code == RefusalCode::Cancelled)
      return std::unexpected(std::move(library.error()));
    return std::unexpected(refused);
  }
  auto backend = run_pumped<BackendLibrary::Instance>(
      "backend", [library = *library, init] { return BackendLibrary::create(library, init); });
  if (!backend) return std::unexpected(refused);
  p.library = std::move(*library);
  note_engine_facts(library_name(p), std::format("{}: {} ({})", current, refused.detail, name(refused.code)));
  log->warn("backend {} in place of {} for this session", library_name(p), current);
  const i18n::Translated said = i18n::ui_tr("The engine did not start: another one plays (see log)");
  p.notice = p.notice.empty() ? said : p.notice + i18n::Translated::data(" · ") + said;
  return backend;
}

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
                  .detail = std::format("SPAN unshuffle: odd work size {}x{}; no implicit reduction",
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
  // Spline36 only holds 32 taps: beyond a ratio of about 5.3 the filter is truncated.
  constexpr double kSplineMaxRatio = 5.3;
  if (reduced && settings.downscale == Downscale::Spline36 &&
      static_cast<double>(decoded.width) / c.work.width > kSplineMaxRatio)
    log->warn(
        "Spline36 reduction from {}x{} to {}x{}: ratio beyond 5.3, truncated filter; Area or a "
        "higher work height avoids it",
        decoded.width, decoded.height, c.work.width, c.work.height);
  const GpuFacts gpu = gpu_facts(p.screen);
  log->info("GPU: {}", gpu_line(gpu));
  note_gpu_facts(gpu, settings, p.screen.device());
  c.reference_card = reference_card(gpu.name);
  if (auto told = note_render_device(p.screen.window(), p.display ? p.display->connector : std::string(),
                                     p.screen.device());
      told && p.notice.empty())
    p.notice = std::move(*told);
  const std::span<const std::string_view> rife_order = rife_preference(gpu);
  auto rife_found = choose_rife_model(p.options, p.paths.home, settings, rife_order, p.paths.models);
  if (rife_found) c.rife_choice = std::move(*rife_found);
  if (c.rife_choice) c.rife_model = c.rife_choice->path;
  c.model_places = motion_model_dirs(p.paths, c.rife_choice, p.options.gmfss_dir);
  c.drba_found = find_distil_drba(c.model_places).has_value();
  const bool shots_drba = drba_for_shots(c, settings);  // the shot-by-shot Auto, in addition to RIFE
  const bool want_drba =
      settings.rife_factor >= 2 && (settings.motion_engine == MotionEngine::DistilDrba || shots_drba);
  const bool want_gmfss_only = gmfss_wanted(settings) == GmfssUse::Only;
  if (settings.rife_factor >= 2 && !c.rife_model && !(want_drba && c.drba_found) && !want_gmfss_only)
    return stage_refused(std::move(rife_found.error()), ChainStage::Motion);
  const WantedMotion wanted{.drba = want_drba, .shots_drba = shots_drba, .gmfss_only = want_gmfss_only};
  show_loading(p.screen, p.ui, i18n::ui_tr("Loading"));
  const gpu::BackendInit init = chain_backend_init(p, settings, c.order_factor, c.reference_card);
  // On a refusal, the backend outlives its engines in p.spare_backend.
  const struct SpareBackend {
    Player& p;
    ChainEngines& c;
    ~SpareBackend() {
      if (!c.backend) return;
      c.backend->drain();  // like ~ChainEngines, before its engines go
      p.spare_backend = std::move(c.backend);
    }
  } spare{p, c};
  if (p.spare_backend) {
    c.backend = std::move(p.spare_backend);
  } else {
    auto backend = run_pumped<BackendLibrary::Instance>(  // the window pumped
        "backend", [library = p.library, init] { return BackendLibrary::create(library, init); });
    if (!backend) backend = other_backend(p, init, backend.error());
    if (!backend) return stage_refused(std::move(backend.error()), std::nullopt);
    c.backend = std::move(*backend);
  }
  c.backend_name = c.backend->capabilities().name;
  announce_backend(*log, *c.backend, gpu, p.library->path());
  if (c.backend_name != "cuda") return load_engines(p, init, c, settings, wanted);
  // A loss of the CUDA context while loading (a load-time check of a native kernel that faults) is kept like
  // one in playback: the relaunch, or the next launch, plays this chain under Vulkan instead of losing the
  // device again before any verdict.
  const KernelVerdictKey crash_at = preparation_crash_key(p, c);
  if (preparation_crash_kept(p, crash_at)) {
    const ChainVerdict kept{.judgement = {.check = KernelCheck::Refused,
                                          .crashed = true,
                                          .refused = "a device loss while loading the CUDA chain (kept)"}};
    if (auto moved = moved_to_vulkan(p, init, c, kept)) return std::unexpected(std::move(*moved));
  }
  Prepared loaded = load_engines(p, init, c, settings, wanted);
  if (!loaded) static_cast<void>(keep_preparation_loss(p, crash_at, loaded.error().refusal));
  return loaded;
}

Prepared load_engines(Player& p, const gpu::BackendInit& init, ChainEngines& c, const PlaySettings& settings,
                      const WantedMotion& wanted) {
  const media::TrackInfo& video = p.video;
  const bool want_drba = wanted.drba;
  const bool shots_drba = wanted.shots_drba;
  const bool want_gmfss_only = wanted.gmfss_only;
  if (c.model) {
    auto upscaled = load_judged_span(p, init, c, settings);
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
    c.drba_by_shot = shots_drba && c.drba != nullptr;  // RIFE loads too
  }
  auto rife = load_motion(p, init, c, settings, inner, library);
  if (!rife) return std::unexpected(std::move(rife.error()));
  if (!*rife) return std::nullopt;
  // Shot by shot may return DistilDRBA: decided before the verdict, which then neither builds its reference
  // nor names it in the crash key.
  settle_chain(c, p.options);
  if (!c.drba)
    std::erase_if(c.native_networks, [](const NativeNetwork& n) { return n.role == NativeRole::Drba; });
  if (auto failed = loaded_chain_refused(p, init, c, settings, want_gmfss_only))
    return std::unexpected(std::move(*failed));
  return std::optional<ChainEngines>(std::move(c));
}

}  // namespace

}  // namespace kirari::app::play
