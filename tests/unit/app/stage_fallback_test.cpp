// Refused stages that no longer cut playback: what the preparation tries according to the refusals
// remembered.
#include "app/play/live/stage_fallback.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/player/links.h"
#include "app/play/player/player_engines.h"
#include "app/play/ui/visible_error.h"

namespace kirari::app::play {
namespace {

constexpr int kWidth = 1920;
constexpr int kHeight = 1080;
constexpr std::string_view kLibrary = "libkirari_backend_cuda.so";

PlaySettings chain(PrecisionTier span) {
  PlaySettings s;
  s.upscale = true;
  s.rife_factor = 2;
  s.span_precision = span;
  return s;
}

void refuse(StageMemory& memory, ChainStage stage, const PlaySettings& tried, bool cancelled = false,
            const std::filesystem::path& file = "ep01.mkv") {
  Refusal why{RefusalCode::BuilderTimeout, "construction au-delà de 20 min"};
  if (cancelled)
    why = Refusal{.code = RefusalCode::Cancelled, .detail = "annulé", .key = std::string(kWatchNowKey)};
  memory.remember({.stage = stage,
                   .signature = stage_signature(stage, tried, kWidth, kHeight, kLibrary),
                   .refusal = why,
                   .cancelled = cancelled,
                   .file = file});
}

std::optional<StagePlan> plan(const PlaySettings& wanted, const StageMemory& memory, bool allow_drop = true,
                              const std::filesystem::path& file = "ep01.mkv") {
  return plan_stages(wanted, memory, kWidth, kHeight, kLibrary, file, allow_drop);
}

TEST_CASE("Étages : rien de refusé, la chaîne demandée telle quelle", "[app][stages]") {
  const PlaySettings wanted = chain(PrecisionTier::Quality);
  const auto tried = plan(wanted, StageMemory{});
  REQUIRE(tried);
  CHECK(tried->settings == wanted);
  CHECK(tried->notes.empty());
}

TEST_CASE("Étages : le refus SPAN d'une source impaire ne vaut pas pour sa taille de recadrage paire",
          "[app][stages][geometry]") {
  PlaySettings wanted = chain(PrecisionTier::Balanced);
  wanted.work_height = 0;
  StageMemory memory;
  const auto odd = stage_signature(ChainStage::Upscale, wanted, 1919, 1079, kLibrary);
  const auto even = stage_signature(ChainStage::Upscale, wanted, 1918, 1078, kLibrary);
  CHECK(odd != even);
  memory.remember({.stage = ChainStage::Upscale,
                   .signature = odd,
                   .refusal = {.code = RefusalCode::ShapeInvalid,
                               .detail = "SPAN : taille logique impaire",
                               .key = std::string(kSpanOddSizeKey)},
                   .file = "ep01.mkv"});
  const auto rejected = plan_stages(wanted, memory, 1919, 1079, kLibrary, "ep01.mkv", true);
  REQUIRE(rejected);
  CHECK_FALSE(rejected->settings.upscale);
  const auto allowed = plan_stages(wanted, memory, 1918, 1078, kLibrary, "ep01.mkv", true);
  REQUIRE(allowed);
  CHECK(allowed->settings.upscale);
  CHECK(allowed->notes.empty());
}

TEST_CASE("Étages : un arrêt de préparation n'autorise aucun autre moteur", "[app][stages]") {
  CHECK_FALSE(engine_may_retry({RefusalCode::DeviceLost, "appareil perdu"}));
  CHECK_FALSE(engine_may_retry({RefusalCode::Cancelled, "arrêt"}));
  CHECK_FALSE(engine_may_retry(dropped_video_refusal()));
  CHECK_FALSE(engine_may_retry(settings_changed_refusal()));
  CHECK(engine_may_retry({RefusalCode::FormatUnsupported, "forme"}));
  CHECK(engine_may_retry({RefusalCode::GpuMemoryExhausted, "mémoire"}));
}

TEST_CASE("Étages : annuler TemporalFix sans SPAN ne relance ni TemporalFix ni mouvement", "[app][stages]") {
  PlaySettings wanted = chain(PrecisionTier::Balanced);
  wanted.upscale = false;
  wanted.temporal_fix = TemporalFix::Light;
  StageMemory memory;
  memory.remember({.stage = ChainStage::Upscale,
                   .signature = temporal_cancel_signature(kLibrary),
                   .refusal = {RefusalCode::Cancelled, "annulé"},
                   .cancelled = true,
                   .file = "ep01.mkv"});
  const auto tried = plan(wanted, memory);
  REQUIRE(tried);
  CHECK(tried->settings.temporal_fix == TemporalFix::Off);
  CHECK(tried->settings.rife_factor == 0);
  CHECK_FALSE(tried->settings.upscale);
  CHECK_FALSE(plan(wanted, memory, false));
}

TEST_CASE("Étages : annulation TemporalFix après un refus SPAN permanent reste propre à la vidéo",
          "[app][stages]") {
  PlaySettings wanted = chain(PrecisionTier::Balanced);
  wanted.temporal_fix = TemporalFix::Light;
  wanted.work_height = GENERATE(0, 720);
  StageMemory memory;
  refuse(memory, ChainStage::Upscale, wanted);
  const auto without_span = plan(wanted, memory);
  REQUIRE(without_span);
  CHECK_FALSE(without_span->settings.upscale);
  CHECK(without_span->settings.temporal_fix == TemporalFix::Light);
  CHECK(without_span->settings.work_height == 0);
  memory.remember({.stage = ChainStage::Upscale,
                   .signature = temporal_cancel_signature(kLibrary),
                   .refusal = {RefusalCode::Cancelled, "annulé"},
                   .cancelled = true,
                   .file = "ep01.mkv"});
  const auto cancelled = plan(wanted, memory);
  REQUIRE(cancelled);
  CHECK(cancelled->settings.temporal_fix == TemporalFix::Off);
  CHECK(cancelled->settings.rife_factor == 0);
  const auto next = plan(wanted, memory, true, "ep02.mkv");
  REQUIRE(next);
  CHECK_FALSE(next->settings.upscale);
  CHECK(next->settings.temporal_fix == TemporalFix::Light);
  CHECK(next->settings.rife_factor == 2);
}

TEST_CASE("Étages : RIFE refusé, la lecture continue avec SPAN seul (A29-01, A31-04)", "[app][stages]") {
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  StageMemory memory;
  refuse(memory, ChainStage::Motion, wanted);
  const auto tried = plan(wanted, memory);
  REQUIRE(tried);
  CHECK(tried->settings.upscale);
  CHECK(tried->settings.rife_factor == 0);
  REQUIRE(tried->notes.size() == 1);
  CHECK(tried->notes[0].change == StageChange::Dropped);
  CHECK_FALSE(stage_notice(tried->notes).empty());
  // Export and the bench do not leave a stage aside: nothing to play.
  CHECK_FALSE(plan(wanted, memory, false));
}

TEST_CASE("Étages : SPAN refusé, la source gardée à sa taille, l'interpolation continue", "[app][stages]") {
  PlaySettings wanted = chain(PrecisionTier::Balanced);
  wanted.work_height = 720;
  StageMemory memory;
  refuse(memory, ChainStage::Upscale, wanted);
  const auto tried = plan(wanted, memory);
  REQUIRE(tried);
  CHECK_FALSE(tried->settings.upscale);
  CHECK(tried->settings.work_height == 0);  // the source is no longer reduced for a missing SPAN
  CHECK(tried->settings.rife_factor == 2);
  CHECK(chain_work_size(tried->settings, 1919, 1079) == WorkSize{1919, 1079});
  CHECK_FALSE(plan(wanted, memory, false));  // export refuses the requested chain, no silent fallback
}

TEST_CASE("Étages : un refus ne fait retomber que son étage (A08-16)", "[app][stages]") {
  const PlaySettings wanted = chain(PrecisionTier::Quality);
  StageMemory memory;
  refuse(memory, ChainStage::Motion,
         wanted);  // RIFE refused: interpolation goes, SPAN stays at the Quality notch
  const auto tried = plan(wanted, memory);
  REQUIRE(tried);
  CHECK(tried->settings.span_precision == PrecisionTier::Quality);
  CHECK(tried->settings.rife_factor == 0);
  REQUIRE(tried->notes.size() == 1);
  CHECK(tried->notes[0].change == StageChange::Dropped);
}

TEST_CASE("Étages : « Annuler et regarder » ne coupe que l'étage annulé, et pour sa vidéo (A31-05, A08-01)",
          "[app][stages]") {
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  StageMemory memory;
  refuse(memory, ChainStage::Motion, wanted, true);
  const auto tried = plan(wanted, memory);
  REQUIRE(tried);
  CHECK(tried->settings.upscale);  // SPAN already ready stays
  CHECK(tried->settings.rife_factor == 0);
  REQUIRE(tried->notes.size() == 1);
  CHECK(tried->notes[0].change == StageChange::Cancelled);
  // The next video tries again.
  const auto next = plan(wanted, memory, true, "ep02.mkv");
  REQUIRE(next);
  CHECK(next->settings.rife_factor == 2);
  CHECK(
      watch_now(memory
                    .find(ChainStage::Motion,
                          stage_signature(ChainStage::Motion, wanted, kWidth, kHeight, kLibrary), "ep01.mkv")
                    ->refusal));
}

TEST_CASE("Étages : « Annuler et regarder » sur SPAN vaut pour toute la préparation de la vidéo (B29-02)",
          "[app][stages]") {
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  StageMemory memory;
  refuse(memory, ChainStage::Upscale, wanted, true);
  const auto tried = plan(wanted, memory);
  REQUIRE(tried);
  CHECK_FALSE(tried->settings.upscale);
  // Interpolation, at another working size, would ask for a second build: it goes too.
  CHECK(tried->settings.rife_factor == 0);
  REQUIRE(tried->notes.size() == 2);
  CHECK(tried->notes[1].stage == ChainStage::Motion);
  CHECK(tried->notes[1].change == StageChange::Cancelled);
  // The next video tries both again.
  const auto next = plan(wanted, memory, true, "ep02.mkv");
  REQUIRE(next);
  CHECK(next->settings.upscale);
  CHECK(next->settings.rife_factor == 2);
  // A SPAN refusal (not a cancellation) leaves interpolation, as before.
  StageMemory refused;
  refuse(refused, ChainStage::Upscale, wanted);
  CHECK(plan(wanted, refused)->settings.rife_factor == 2);
}

TEST_CASE("Étages : le refus de l'interpolation suit l'ordre du warp, pas le facteur brut (B09-05)",
          "[app][stages]") {
  PlaySettings five = chain(PrecisionTier::Balanced);
  five.rife_factor = 5;
  five.rife_auto = false;  // a factor chosen by hand: it fixes the warp order (order_factor)
  StageMemory memory;
  refuse(memory, ChainStage::Motion, five);
  // Auto rewrites the factor on another screen (×5 → ×4): same warp order, same engine, no new build.
  PlaySettings four = five;
  four.rife_factor = 4;
  CHECK(plan(four, memory)->settings.rife_factor == 0);
  // ×5/2 (×2.5) is not ×5: the warp goes before SPAN there at 1080p output.
  PlaySettings half = five;
  half.rife_factor_den = 2;
  half.work_height = 540;
  CHECK(stage_signature(ChainStage::Motion, half, kWidth, kHeight, kLibrary) != stage_signature(
                                                                                    ChainStage::Motion,
                                                                                    [&] {
                                                                                      PlaySettings s = half;
                                                                                      s.rife_factor_den = 1;
                                                                                      return s;
                                                                                    }(),
                                                                                    kWidth, kHeight,
                                                                                    kLibrary));
}

TEST_CASE("Étages : l'interpolation refusée avec l'échelle par paire revient sans elle", "[app][stages]") {
  PlaySettings half = chain(PrecisionTier::Balanced);
  half.pair_scale = true;
  StageMemory memory;
  refuse(memory, ChainStage::Motion, half);
  CHECK(plan(half, memory)->settings.rife_factor == 0);
  PlaySettings full = half;
  full.pair_scale = false;
  CHECK(plan(full, memory)->settings.rife_factor == half.rife_factor);
}

TEST_CASE("Étages : un refus vaut pour la séance, « Réessayer » l'oublie", "[app][stages]") {
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  StageMemory memory;
  refuse(memory, ChainStage::Upscale, wanted);
  CHECK_FALSE(plan(wanted, memory, true, "ep02.mkv")->settings.upscale);  // not 20 more minutes
  // Another model is another build: tried.
  PlaySettings other = wanted;
  other.model = "2x_AnimeJaNai_HD_V3_Compact.onnx";
  CHECK(plan(other, memory)->settings.upscale);
  memory.forget();
  CHECK(plan(wanted, memory)->settings.upscale);
}

TEST_CASE("Étages : une annulation ne remplace ni un refus réel ni l'annulation d'une autre vidéo (B29-03)",
          "[app][stages]") {
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  SECTION("deux vidéos annulées gardent chacune leur annulation") {
    StageMemory memory;
    refuse(memory, ChainStage::Motion, wanted, true, "ep01.mkv");
    refuse(memory, ChainStage::Motion, wanted, true, "ep02.mkv");
    CHECK(plan(wanted, memory, true, "ep01.mkv")->settings.rife_factor == 0);
    CHECK(plan(wanted, memory, true, "ep02.mkv")->settings.rife_factor == 0);
    CHECK(plan(wanted, memory, true, "ep03.mkv")->settings.rife_factor == 2);
  }
  SECTION("une annulation après un refus réel laisse le refus valoir pour toutes les vidéos") {
    StageMemory memory;
    refuse(memory, ChainStage::Motion, wanted);
    refuse(memory, ChainStage::Motion, wanted, true, "ep01.mkv");
    CHECK(plan(wanted, memory, true, "ep02.mkv")->settings.rife_factor == 0);
  }
  SECTION("un refus réel recouvre les annulations de sa signature") {
    StageMemory memory;
    refuse(memory, ChainStage::Motion, wanted, true, "ep01.mkv");
    refuse(memory, ChainStage::Motion, wanted);
    const auto next = plan(wanted, memory, true, "ep02.mkv");
    REQUIRE(next);
    CHECK(next->settings.rife_factor == 0);
    REQUIRE(next->notes.size() == 1);
    CHECK(next->notes[0].change == StageChange::Dropped);
  }
}

}  // namespace
TEST_CASE("B08-02 : un repli interne refusé est retenu pour la séance, au panneau, et oublié par Réessayer",
          "[stage_fallback]") {
  StageMemory memory;
  const std::string key = inner_key("rife-fused", kLibrary, "rife.onnx", 1920, 1088);
  const Refusal why{RefusalCode::BuilderFailed, "trtexec : mémoire"};
  {
    // The first opening: the fused model is built, fails, the refusal is remembered and new.
    std::vector<StageNote> notes;
    bool fresh = false;
    InnerFallbacks inner(&memory, notes, fresh);
    CHECK(inner.refused(ChainStage::Motion, key) == nullptr);
    inner.failed(ChainStage::Motion, key, why);
    CHECK(fresh);
    REQUIRE(notes.size() == 1);
    CHECK(notes[0].change == StageChange::Fallback);
    CHECK_FALSE(memory.empty());
  }
  {
    // The next reopening: the build is skipped, the panel still says so, the on-screen notice does not.
    std::vector<StageNote> notes;
    bool fresh = false;
    InnerFallbacks inner(&memory, notes, fresh);
    const Refusal* before = inner.refused(ChainStage::Motion, key);
    REQUIRE(before != nullptr);
    CHECK(before->code == RefusalCode::BuilderFailed);
    CHECK_FALSE(fresh);
    REQUIRE(notes.size() == 1);
    CHECK_FALSE(stage_panel_note(notes).empty());
    CHECK(stage_notice(notes).empty());
    // Another size is another engine: it is tried.
    CHECK(inner.refused(ChainStage::Motion, inner_key("rife-fused", kLibrary, "rife.onnx", 1280, 736)) ==
          nullptr);
  }
  memory.forget();  // "Retry"
  CHECK(memory.empty());
  std::vector<StageNote> notes;
  bool fresh = false;
  InnerFallbacks inner(&memory, notes, fresh);
  CHECK(inner.refused(ChainStage::Motion, key) == nullptr);
}

TEST_CASE("B08-02 : « Annuler et regarder » n'est pas retenu comme un repli", "[stage_fallback]") {
  StageMemory memory;
  std::vector<StageNote> notes;
  bool fresh = false;
  InnerFallbacks inner(&memory, notes, fresh);
  inner.failed(ChainStage::Upscale, "k",
               Refusal{.code = RefusalCode::Cancelled, .detail = "annulé", .key = std::string(kWatchNowKey)});
  CHECK(memory.empty());
  CHECK(notes.empty());
  CHECK_FALSE(fresh);
}

TEST_CASE("B31-02 : l'anneau refusé retire l'interpolation, puis SPAN, pour la réouverture",
          "[stage_fallback]") {
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  const Refusal ring{.code = RefusalCode::GpuMemoryExhausted,
                     .detail = "anneau 3840x2160 x 6",
                     .key = std::string(kRingRefusalKey)};
  // A refusal after the preparation: interpolation goes first.
  REQUIRE(retreat_stage(&memory, ring, wanted, true, true, kWidth, kHeight, kLibrary, "ep01.mkv") ==
          ChainStage::Motion);
  auto plan = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep01.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.rife_factor == 0);
  CHECK(plan->settings.upscale);
  REQUIRE(plan->notes.size() == 1);
  CHECK(plan->notes[0].change == StageChange::Dropped);
  // The chain reopened without interpolation refuses again: SPAN goes in turn.
  REQUIRE(retreat_stage(&memory, ring, plan->settings, false, true, kWidth, kHeight, kLibrary, "ep01.mkv") ==
          ChainStage::Upscale);
  plan = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep01.mkv", true);
  REQUIRE(plan);
  CHECK_FALSE(plan->settings.upscale);
  // Nothing left to remove: the refusal stops the video as before.
  CHECK_FALSE(
      retreat_stage(&memory, ring, plan->settings, false, false, kWidth, kHeight, kLibrary, "ep01.mkv"));
}

TEST_CASE("B31-02 : un appareil perdu ou sans mémoire de séance ne retire rien", "[stage_fallback]") {
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  CHECK_FALSE(retreat_stage(&memory, Refusal{RefusalCode::DeviceLost, "perdu"}, wanted, true, true, kWidth,
                            kHeight, kLibrary, "ep01.mkv"));
  CHECK_FALSE(retreat_stage(
      nullptr,
      Refusal{.code = RefusalCode::GpuMemoryExhausted, .detail = "x", .key = std::string(kRingRefusalKey)},
      wanted, true, true, kWidth, kHeight, kLibrary, "ep01.mkv"));
  CHECK(memory.empty());
}

// A GPU stage refusal that comes from no engine (ingestion of a format the backend does not read) removes
// nothing: the video stops as before, and the next ones play the requested chain.
TEST_CASE("C09-01 : un refus d'ingestion d'une vidéo ne retire rien aux vidéos suivantes",
          "[stage_fallback]") {
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  const Refusal ingest{.code = RefusalCode::FormatUnsupported,
                       .detail = "ingestion : format ou matrice non pris en charge",
                       .key = fatal_stage_key("")};
  CHECK_FALSE(retreat_stage(&memory, ingest, wanted, true, true, kWidth, kHeight, kLibrary, "bizarre.mkv"));
  CHECK(memory.empty());
  const auto next = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep02.mkv", true);
  REQUIRE(next);
  CHECK(next->settings.rife_factor == wanted.rife_factor);
  CHECK(next->settings.upscale);
  CHECK(next->notes.empty());
}

TEST_CASE("C09-01 : un refus d'un réseau en lecture ne retire que son étage", "[stage_fallback]") {
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  // SPAN refused: SPAN goes, interpolation stays.
  StageMemory memory;
  const Refusal span{
      .code = RefusalCode::VendorCallFailed, .detail = "enqueue", .key = fatal_stage_key(kSpanRefusalKey)};
  REQUIRE(retreat_stage(&memory, span, wanted, true, true, kWidth, kHeight, kLibrary, "ep01.mkv") ==
          ChainStage::Upscale);
  auto plan = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep01.mkv", true);
  REQUIRE(plan);
  CHECK_FALSE(plan->settings.upscale);
  CHECK(plan->settings.rife_factor == 2);
  // Interpolation refused: it goes alone.
  StageMemory other;
  const Refusal rife{
      .code = RefusalCode::VendorCallFailed, .detail = "enqueue", .key = fatal_stage_key(kMotionRefusalKey)};
  REQUIRE(retreat_stage(&other, rife, wanted, true, true, kWidth, kHeight, kLibrary, "ep01.mkv") ==
          ChainStage::Motion);
  plan = plan_stages(wanted, other, kWidth, kHeight, kLibrary, "ep01.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.upscale);
  CHECK(plan->settings.rife_factor == 0);
  // The named stage is not loaded: nothing to remove.
  StageMemory none;
  CHECK_FALSE(retreat_stage(&none, span, wanted, true, false, kWidth, kHeight, kLibrary, "ep01.mkv"));
}

TEST_CASE("Un refus de TemporalFix en lecture ne retire que lui, SPAN reste", "[stage_fallback]") {
  PlaySettings wanted = chain(PrecisionTier::Balanced);
  wanted.temporal_fix = TemporalFix::Normal;
  StageMemory memory;
  const Refusal temporal{.code = RefusalCode::VendorCallFailed,
                         .detail = "enqueue",
                         .key = fatal_stage_key(kTemporalRefusalKey)};
  CHECK(blamed_stage_key(temporal.key) == kTemporalRefusalKey);
  REQUIRE(retreat_stage(&memory, temporal, wanted, true, true, kWidth, kHeight, kLibrary, "ep01.mkv") ==
          ChainStage::Upscale);
  auto plan = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep01.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.upscale);
  CHECK(plan->settings.temporal_fix == TemporalFix::Off);
  CHECK(plan->settings.rife_factor == 2);
  REQUIRE(plan->notes.size() == 1);
  CHECK(plan->notes[0].change == StageChange::Fallback);
  // The next video of the same size does not rebuild it; another size tries it again.
  plan = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep02.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.temporal_fix == TemporalFix::Off);
  plan = plan_stages(wanted, memory, kWidth / 2, kHeight / 2, kLibrary, "ep03.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.temporal_fix == TemporalFix::Normal);
  // TemporalFix already off: nothing to remove.
  StageMemory none;
  PlaySettings off = wanted;
  off.temporal_fix = TemporalFix::Off;
  CHECK_FALSE(retreat_stage(&none, temporal, off, true, true, kWidth, kHeight, kLibrary, "ep01.mkv"));
  CHECK(none.empty());
}

// An interpolation refusal's signature takes the warp order the chain takes (order_factor).
TEST_CASE("C09-03 : la signature de l'interpolation suit l'ordre réel du warp en Auto", "[stage_fallback]") {
  PlaySettings s = chain(PrecisionTier::Balanced);
  s.rife_auto = true;
  s.rife_factor = 3;
  s.span_order = SpanOrder::Auto;
  // Source 960 × 540, 1080-line output, Stable Auto up to ×3: on 60 Hz, ×2 at most, the warp before SPAN.
  const std::string at60 =
      stage_signature(ChainStage::Motion, s, 960, 540, kLibrary, {.display_hz = 60.0, .source_fps = 23.976});
  CHECK(at60.ends_with("|warp-before"));
  // On 144 Hz, ×3: after SPAN, like the chain.
  const std::string at144 =
      stage_signature(ChainStage::Motion, s, 960, 540, kLibrary, {.display_hz = 144.0, .source_fps = 23.976});
  CHECK(at144.ends_with("|warp-after"));
  // Without SPAN, the order means nothing: before. The order is the signature's last field (#790, the
  // per-pair scale precedes it).
  s.upscale = false;
  CHECK(
      stage_signature(ChainStage::Motion, s, 960, 540, kLibrary, {.display_hz = 144.0, .source_fps = 23.976})
          .ends_with("|warp-before"));
}

TEST_CASE("C31-09 : une mémoire vidéo pleine ne retire l'étage que pour sa vidéo", "[stage_fallback]") {
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  memory.remember({.stage = ChainStage::Upscale,
                   .signature = stage_signature(ChainStage::Upscale, wanted, kWidth, kHeight, kLibrary),
                   .refusal = Refusal{RefusalCode::GpuMemoryExhausted, "un jeu tient la mémoire"},
                   .file = "ep01.mkv"});
  // The same video reopened stays without SPAN: no loop on the same refusal.
  auto same = plan(wanted, memory, true, "ep01.mkv");
  REQUIRE(same);
  CHECK_FALSE(same->settings.upscale);
  // The next episode tries SPAN again (before: removed for the whole session).
  auto next = plan(wanted, memory, true, "ep02.mkv");
  REQUIRE(next);
  CHECK(next->settings.upscale);
  CHECK(next->notes.empty());
  // The shortcut (holds) says the same thing as the menu (find): remembered for ep01 only.
  CHECK(memory.holds(ChainStage::Upscale, "ep01.mkv"));
  CHECK_FALSE(memory.holds(ChainStage::Upscale, "ep02.mkv"));
  // A real refusal with the same signature still applies to every video.
  refuse(memory, ChainStage::Upscale, wanted);
  next = plan(wanted, memory, true, "ep02.mkv");
  REQUIRE(next);
  CHECK_FALSE(next->settings.upscale);
}

TEST_CASE("C31-05 : un refus de l'affichage sans clé retire un étage, pas une annulation ni un fichier",
          "[stage_fallback]") {
  CHECK(display_retreats(Refusal{RefusalCode::GpuMemoryExhausted, "pl_tex_recreate"}));
  CHECK(display_retreats(Refusal{RefusalCode::VendorCallFailed, "pl_render_image"}));
  CHECK(display_retreats(Refusal{RefusalCode::VulkanCallFailed, "vkAllocateMemory"}));
  CHECK_FALSE(display_retreats(Refusal{RefusalCode::DeviceLost, "perdu"}));
  CHECK_FALSE(display_retreats(Refusal{RefusalCode::DecodeFailed, "paquet abîmé"}));
  CHECK_FALSE(
      display_retreats(Refusal{.code = RefusalCode::VendorCallFailed, .detail = "x", .key = "autre"}));
  // The fallback itself: interpolation first, as for a stage refusal.
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  CHECK(retreat_stage(&memory, Refusal{RefusalCode::VendorCallFailed, "pl_render_image"}, wanted, true, true,
                      kWidth, kHeight, kLibrary, "ep01.mkv") == ChainStage::Motion);
}

}  // namespace kirari::app::play
