// Refused stages that no longer cut playback: what the preparation tries according to the refusals
// remembered.
#include "app/play/live/stage_fallback.h"

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/export/export_checks.h"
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
  Refusal why{RefusalCode::BuilderTimeout, "build beyond 20 min"};
  if (cancelled)
    why = Refusal{.code = RefusalCode::Cancelled, .detail = "cancelled", .key = std::string(kWatchNowKey)};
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

TEST_CASE("Stages: nothing refused, the chain requested as is", "[app][stages]") {
  const PlaySettings wanted = chain(PrecisionTier::Quality);
  const auto tried = plan(wanted, StageMemory{});
  REQUIRE(tried);
  CHECK(tried->settings == wanted);
  CHECK(tried->notes.empty());
}

TEST_CASE("Stages: the SPAN refusal of an odd source does not apply to its even crop size",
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
                               .detail = "SPAN: odd logical size",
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

TEST_CASE("Stages: stopping a build allows no other engine", "[app][stages]") {
  CHECK_FALSE(engine_may_retry({RefusalCode::DeviceLost, "device lost"}));
  CHECK_FALSE(engine_may_retry({RefusalCode::Cancelled, "stop"}));
  CHECK_FALSE(engine_may_retry(dropped_video_refusal()));
  CHECK_FALSE(engine_may_retry(settings_changed_refusal()));
  CHECK(engine_may_retry({RefusalCode::FormatUnsupported, "shape"}));
  CHECK(engine_may_retry({RefusalCode::GpuMemoryExhausted, "memory"}));
}

TEST_CASE("Stages: cancelling TemporalFix without SPAN restarts neither TemporalFix nor motion",
          "[app][stages]") {
  PlaySettings wanted = chain(PrecisionTier::Balanced);
  wanted.upscale = false;
  wanted.temporal_fix = TemporalFix::Light;
  StageMemory memory;
  memory.remember({.stage = ChainStage::Upscale,
                   .signature = temporal_cancel_signature(kLibrary),
                   .refusal = {RefusalCode::Cancelled, "cancelled"},
                   .cancelled = true,
                   .file = "ep01.mkv"});
  const auto tried = plan(wanted, memory);
  REQUIRE(tried);
  CHECK(tried->settings.temporal_fix == TemporalFix::Off);
  CHECK(tried->settings.rife_factor == 0);
  CHECK_FALSE(tried->settings.upscale);
  CHECK_FALSE(plan(wanted, memory, false));
}

TEST_CASE("Stages: cancelling TemporalFix after a permanent SPAN refusal stays specific to the video",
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
  CHECK(chain_work_size(without_span->settings, 1920, 1080) == WorkSize{1920, 1080});
  memory.remember({.stage = ChainStage::Upscale,
                   .signature = temporal_cancel_signature(kLibrary),
                   .refusal = {RefusalCode::Cancelled, "cancelled"},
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

TEST_CASE("Stages: RIFE refused, playback continues with SPAN alone (A29-01, A31-04)", "[app][stages]") {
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

TEST_CASE("Stages: SPAN refused, the source kept at its size, interpolation continues", "[app][stages]") {
  PlaySettings wanted = chain(PrecisionTier::Balanced);
  wanted.work_height = 720;
  StageMemory memory;
  refuse(memory, ChainStage::Upscale, wanted);
  const auto tried = plan(wanted, memory);
  REQUIRE(tried);
  CHECK_FALSE(tried->settings.upscale);
  CHECK(tried->settings.rife_factor == 2);
  // The source is no longer reduced for a missing SPAN, only to the height chosen without upscaling.
  CHECK(chain_work_size(tried->settings, 1919, 1079) == WorkSize{1919, 1079});
  wanted.work_height_off = 540;
  const auto reduced = plan(wanted, memory);
  REQUIRE(reduced);
  CHECK(chain_work_size(reduced->settings, 1920, 1080) == WorkSize{960, 540});
  CHECK_FALSE(plan(wanted, memory, false));  // export refuses the requested chain, no silent fallback
}

TEST_CASE("Stages: a refusal only drops its own stage (A08-16)", "[app][stages]") {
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

TEST_CASE("Stages: \"Cancel and watch\" only cuts the cancelled stage, and for its video (A31-05, A08-01)",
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

TEST_CASE("Stages: \"Cancel and watch\" on SPAN applies to the whole build of the video (B29-02)",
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

TEST_CASE("Stages: the interpolation refusal follows the warp order, not the raw factor (B09-05)",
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

TEST_CASE("Stages: a refusal applies to the session, \"Retry\" forgets it", "[app][stages]") {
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

TEST_CASE("Stages: a cancellation replaces neither a real refusal nor another video's cancellation (B29-03)",
          "[app][stages]") {
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  SECTION("two cancelled videos each keep their cancellation") {
    StageMemory memory;
    refuse(memory, ChainStage::Motion, wanted, true, "ep01.mkv");
    refuse(memory, ChainStage::Motion, wanted, true, "ep02.mkv");
    CHECK(plan(wanted, memory, true, "ep01.mkv")->settings.rife_factor == 0);
    CHECK(plan(wanted, memory, true, "ep02.mkv")->settings.rife_factor == 0);
    CHECK(plan(wanted, memory, true, "ep03.mkv")->settings.rife_factor == 2);
  }
  SECTION("a cancellation after a real refusal lets the refusal apply to all videos") {
    StageMemory memory;
    refuse(memory, ChainStage::Motion, wanted);
    refuse(memory, ChainStage::Motion, wanted, true, "ep01.mkv");
    CHECK(plan(wanted, memory, true, "ep02.mkv")->settings.rife_factor == 0);
  }
  SECTION("a real refusal covers the cancellations of its signature") {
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
TEST_CASE("B08-02: a refused internal fallback is kept for the session, in the panel, and forgotten by Retry",
          "[stage_fallback]") {
  StageMemory memory;
  const std::string key = inner_key("rife-fused", kLibrary, "rife.onnx", 1920, 1088);
  const Refusal why{RefusalCode::BuilderFailed, "trtexec: memory"};
  {
    // The first opening: the fused model is built, fails, the refusal is remembered and new.
    std::vector<StageNote> notes;
    bool fresh = false;
    InnerFallbacks inner(&memory, "ep01.mkv", notes, fresh);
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
    InnerFallbacks inner(&memory, "ep01.mkv", notes, fresh);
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
  InnerFallbacks inner(&memory, "ep01.mkv", notes, fresh);
  CHECK(inner.refused(ChainStage::Motion, key) == nullptr);
}

TEST_CASE("a TemporalFix refused at preparation is said on screen, under its own name", "[stage_fallback]") {
  StageMemory memory;
  const std::string key = inner_key("temporal-fix-fused", kLibrary, "tfix.onnx", 1920, 1080);
  const Refusal why{RefusalCode::GpuMemoryExhausted, "out of memory"};
  {
    std::vector<StageNote> notes;
    bool fresh = false;
    InnerFallbacks inner(&memory, "ep01.mkv", notes, fresh);
    inner.failed(ChainStage::Upscale, key, why, StagePart::TemporalFix);
    const std::string said = stage_notice(notes).str();
    CHECK(said.find("Temporal stabilization") != std::string::npos);
    CHECK(said.find("Upscaling") == std::string::npos);
    CHECK(stage_panel_note(notes).find("Upscaling") == std::string::npos);
  }
  {
    // The next reopening takes the remembered refusal: in the panel only.
    std::vector<StageNote> notes;
    bool fresh = false;
    InnerFallbacks inner(&memory, "ep01.mkv", notes, fresh);
    REQUIRE(inner.refused(ChainStage::Upscale, key, StagePart::TemporalFix) != nullptr);
    CHECK(stage_notice(notes).empty());
    CHECK(stage_panel_note(notes).find("Temporal stabilization") != std::string::npos);
  }
  {
    // Fused, it leaves the place to its graph with the encoder's cache where there is one: nothing is missing
    // from the picture, on screen or in an exported file.
    std::vector<StageNote> notes;
    bool fresh = false;
    InnerFallbacks inner(&memory, "ep02.mkv", notes, fresh);
    inner.failed(ChainStage::Upscale, key, why, fused_temporal_part(true));
    CHECK(stage_notice(notes).empty());
    CHECK(stage_panel_note(notes).find("fallback engine") != std::string::npos);
    CHECK_FALSE(export_chain_gap({.temporal_fix_wanted = true, .temporal_fix = true, .notes = notes}));
    // That graph refused too: said by its name.
    inner.failed(ChainStage::Upscale, "temporal-fix", why, StagePart::TemporalFix);
    CHECK(stage_notice(notes).str().find("Temporal stabilization") != std::string::npos);
  }
  CHECK(fused_temporal_part(false) == StagePart::TemporalFix);
  // GMFSS replaced by RIFE says so, apart from a fallback of RIFE's own engine.
  std::vector<StageNote> notes;
  bool fresh = false;
  InnerFallbacks inner(&memory, "ep01.mkv", notes, fresh);
  inner.failed(ChainStage::Motion, "gmfss", Refusal{RefusalCode::BuilderFailed, "graph"}, StagePart::Gmfss);
  inner.failed(ChainStage::Motion, "rife-fused", Refusal{RefusalCode::BuilderFailed, "fused"});
  CHECK(notes.size() == 2);
  const std::string said = stage_notice(notes).str();
  CHECK(said.find("GMFSS") != std::string::npos);
  CHECK(said.find("fallback engine") == std::string::npos);
}

TEST_CASE("B08-02: \"Cancel and watch\" is not kept as a fallback", "[stage_fallback]") {
  StageMemory memory;
  std::vector<StageNote> notes;
  bool fresh = false;
  InnerFallbacks inner(&memory, "ep01.mkv", notes, fresh);
  inner.failed(
      ChainStage::Upscale, "k",
      Refusal{.code = RefusalCode::Cancelled, .detail = "cancelled", .key = std::string(kWatchNowKey)});
  CHECK(memory.empty());
  CHECK(notes.empty());
  CHECK_FALSE(fresh);
}

TEST_CASE("B31-02: the refused ring removes interpolation, then SPAN, for the reopening",
          "[stage_fallback]") {
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  const Refusal ring{.code = RefusalCode::GpuMemoryExhausted,
                     .detail = "ring 3840x2160 x 6",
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

TEST_CASE("B31-02: a lost device or one without session memory removes nothing", "[stage_fallback]") {
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  CHECK_FALSE(retreat_stage(&memory, Refusal{RefusalCode::DeviceLost, "lost"}, wanted, true, true, kWidth,
                            kHeight, kLibrary, "ep01.mkv"));
  CHECK_FALSE(retreat_stage(
      nullptr,
      Refusal{.code = RefusalCode::GpuMemoryExhausted, .detail = "x", .key = std::string(kRingRefusalKey)},
      wanted, true, true, kWidth, kHeight, kLibrary, "ep01.mkv"));
  CHECK(memory.empty());
}

// A GPU stage refusal that comes from no engine (ingestion of a format the backend does not read) removes
// nothing: the video stops as before, and the next ones play the requested chain.
TEST_CASE("C09-01: an ingestion refusal for one video removes nothing from the following videos",
          "[stage_fallback]") {
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  const Refusal ingest{.code = RefusalCode::FormatUnsupported,
                       .detail = "ingestion: format or matrix not supported",
                       .key = fatal_stage_key("")};
  CHECK_FALSE(retreat_stage(&memory, ingest, wanted, true, true, kWidth, kHeight, kLibrary, "bizarre.mkv"));
  CHECK(memory.empty());
  const auto next = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep02.mkv", true);
  REQUIRE(next);
  CHECK(next->settings.rife_factor == wanted.rife_factor);
  CHECK(next->settings.upscale);
  CHECK(next->notes.empty());
}

TEST_CASE("C09-01: a network refusal during playback only removes its own stage", "[stage_fallback]") {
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

TEST_CASE("A TemporalFix refusal during playback only removes it, SPAN stays", "[stage_fallback]") {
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
  // E11-01: said under its own name, on screen at this reopening; the panel does not blame SPAN.
  CHECK(plan->notes[0].part == StagePart::TemporalFix);
  CHECK(plan->notes[0].fresh);
  CHECK(stage_notice(plan->notes).str().find("Temporal stabilization") != std::string::npos);
  CHECK(stage_panel_note(plan->notes).find("Upscaling") == std::string::npos);
  // A setting that reloads the chain does not say it again: the panel keeps it.
  memory.note_said();
  plan = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep01.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.temporal_fix == TemporalFix::Off);
  REQUIRE(plan->notes.size() == 1);
  CHECK(stage_notice(plan->notes).empty());
  // The next video of the same size does not rebuild it; another size tries it again.
  plan = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep02.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.temporal_fix == TemporalFix::Off);
  REQUIRE(plan->notes.size() == 1);
  CHECK_FALSE(plan->notes[0].fresh);  // in the panel only
  CHECK(stage_notice(plan->notes).empty());
  plan = plan_stages(wanted, memory, kWidth / 2, kHeight / 2, kLibrary, "ep03.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.temporal_fix == TemporalFix::Normal);
  // So do another strength, and the half size of a full one.
  PlaySettings lighter = wanted;
  lighter.temporal_fix = TemporalFix::Light;
  plan = plan_stages(lighter, memory, kWidth, kHeight, kLibrary, "ep01.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.temporal_fix == TemporalFix::Light);
  PlaySettings full = wanted;
  full.temporal_fix_full = true;
  StageMemory after_full;
  REQUIRE(retreat_stage(&after_full, temporal, full, true, true, kWidth, kHeight, kLibrary, "ep01.mkv"));
  plan = plan_stages(wanted, after_full, kWidth, kHeight, kLibrary, "ep01.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.temporal_fix == TemporalFix::Normal);
  // TemporalFix already off: nothing to remove.
  StageMemory none;
  PlaySettings off = wanted;
  off.temporal_fix = TemporalFix::Off;
  CHECK_FALSE(retreat_stage(&none, temporal, off, true, true, kWidth, kHeight, kLibrary, "ep01.mkv"));
  CHECK(none.empty());
}

// Without SPAN (upscaling off, or Anime4K), TemporalFix still runs, at the size of the source: a refusal
// retires it instead of ending the video.
TEST_CASE("TemporalFix is retired without SPAN loaded, and last for a full memory", "[stage_fallback]") {
  const auto retired = [](const Refusal& refusal, PlaySettings played) {
    std::vector<std::string> gone;
    StageMemory memory;
    const PlaySettings wanted = played;
    while (retreat_stage(&memory, refusal, played, played.rife_factor >= 2, played.upscale, kWidth, kHeight,
                         kLibrary, "ep01.mkv")) {
      REQUIRE(gone.size() < 5);
      const auto plan = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep01.mkv", true);
      REQUIRE(plan);
      if (played.rife_factor >= 2 && plan->settings.rife_factor < 2) gone.emplace_back("interpolation");
      if (played.upscale && !plan->settings.upscale) gone.emplace_back("SPAN");
      if (plan->settings.temporal_fix != played.temporal_fix) gone.emplace_back("TemporalFix");
      played = plan->settings;
    }
    return gone;
  };
  using Names = std::vector<std::string>;
  PlaySettings bare = chain(PrecisionTier::Balanced);
  bare.upscale = false;
  bare.rife_factor = 0;
  bare.temporal_fix = TemporalFix::Normal;
  const Refusal temporal{.code = RefusalCode::VendorCallFailed,
                         .detail = "enqueue",
                         .key = fatal_stage_key(kTemporalRefusalKey)};
  const Refusal ring{.code = RefusalCode::GpuMemoryExhausted,
                     .detail = "ring 1920x1080 x 4",
                     .key = std::string(kRingRefusalKey)};
  const Refusal display{RefusalCode::GpuMemoryExhausted, "pl_tex_create"};
  CHECK(retired(temporal, bare) == Names{"TemporalFix"});
  CHECK(retired(ring, bare) == Names{"TemporalFix"});
  CHECK(retired(display, bare) == Names{"TemporalFix"});
  // The memory stays full: every stage goes in turn, the stabilization last. Interpolation, lighter without
  // SPAN, is tried again once.
  PlaySettings full = chain(PrecisionTier::Balanced);
  full.temporal_fix = TemporalFix::Normal;
  CHECK(retired(ring, full) == Names{"interpolation", "SPAN", "interpolation", "TemporalFix"});
}

// An interpolation refusal's signature takes the warp order the chain takes (order_factor).
TEST_CASE("C09-03: the interpolation signature follows the real warp order in Auto", "[stage_fallback]") {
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
  // Without SPAN, the order means nothing: before. The order is the signature's last field (#790).
  s.upscale = false;
  CHECK(
      stage_signature(ChainStage::Motion, s, 960, 540, kLibrary, {.display_hz = 144.0, .source_fps = 23.976})
          .ends_with("|warp-before"));
}

TEST_CASE("C31-09: a full video memory only removes the stage for its video", "[stage_fallback]") {
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  memory.remember({.stage = ChainStage::Upscale,
                   .signature = stage_signature(ChainStage::Upscale, wanted, kWidth, kHeight, kLibrary),
                   .refusal = Refusal{RefusalCode::GpuMemoryExhausted, "one set holds the memory"},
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
  // A real refusal with the same signature still applies to every video.
  refuse(memory, ChainStage::Upscale, wanted);
  next = plan(wanted, memory, true, "ep02.mkv");
  REQUIRE(next);
  CHECK_FALSE(next->settings.upscale);
}

TEST_CASE("The shortcut holds an interpolation off only where a reopening would refuse it",
          "[stage_fallback]") {
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  const auto refused = [&](const PlaySettings& s, int width, int height,
                           const std::filesystem::path& file = "ep01.mkv") {
    return motion_refused(s, memory, width, height, kLibrary, file);
  };
  CHECK_FALSE(refused(wanted, kWidth, kHeight));
  refuse(memory, ChainStage::Motion, wanted);
  CHECK(refused(wanted, kWidth, kHeight));
  CHECK(refused(wanted, kWidth, kHeight, "ep02.mkv"));
  // Another size, or another engine: never tried.
  CHECK_FALSE(refused(wanted, kWidth / 2, kHeight / 2));
  PlaySettings other = wanted;
  other.motion_engine = MotionEngine::DistilDrba;
  CHECK_FALSE(refused(other, kWidth, kHeight));
  // Cancelled or without memory: for its video only.
  memory.forget();
  refuse(memory, ChainStage::Motion, wanted, true);
  CHECK(refused(wanted, kWidth, kHeight));
  CHECK_FALSE(refused(wanted, kWidth, kHeight, "ep02.mkv"));
}

TEST_CASE("A refused stage stays refused after a live change of the reduction filter", "[stage_fallback]") {
  PlaySettings opened = chain(PrecisionTier::Balanced);
  opened.downscale = Downscale::Area;
  PlaySettings running = opened;
  running.downscale = Downscale::Hermite;
  const Refusal lost{
      .code = RefusalCode::VendorCallFailed, .detail = "enqueue", .key = fatal_stage_key(kMotionRefusalKey)};
  StageMemory memory;
  REQUIRE(retreat_stage(&memory, lost, opened, true, true, kWidth, kHeight, kLibrary, "ep01.mkv") ==
          ChainStage::Motion);
  const auto reopened = plan(running, memory);
  REQUIRE(reopened);
  CHECK(reopened->settings.rife_factor == 0);
}

TEST_CASE("A full video memory only keeps an internal fallback for its video", "[stage_fallback]") {
  StageMemory memory;
  std::vector<StageNote> notes;
  bool fresh = false;
  const std::string key = inner_key("gmfss", kLibrary, {}, kWidth, kHeight);
  InnerFallbacks first(&memory, "ep01.mkv", notes, fresh);
  first.failed(ChainStage::Motion, key, Refusal{RefusalCode::GpuMemoryExhausted, "a game holds the memory"},
               StagePart::Gmfss);
  // The same video reopened keeps RIFE: no build that fails again at each setting.
  CHECK(first.refused(ChainStage::Motion, key, StagePart::Gmfss) != nullptr);
  InnerFallbacks next(&memory, "ep02.mkv", notes, fresh);
  CHECK(next.refused(ChainStage::Motion, key, StagePart::Gmfss) == nullptr);
  // A derived model a full disk refuses: the same, the space can come back.
  const std::string fused = inner_key("rife-fused", kLibrary, {}, kWidth, kHeight);
  first.failed(ChainStage::Motion, fused, Refusal{RefusalCode::InsufficientSpace, "12 MiB free"});
  CHECK(first.refused(ChainStage::Motion, fused) != nullptr);
  CHECK(next.refused(ChainStage::Motion, fused) == nullptr);
  // A real refusal of the same engine holds for every video.
  next.failed(ChainStage::Motion, key, Refusal{RefusalCode::OperatorUnknown, "graph not taken"},
              StagePart::Gmfss);
  CHECK(first.refused(ChainStage::Motion, key, StagePart::Gmfss) != nullptr);
}

TEST_CASE("C31-05: a display refusal without a key removes a stage, not a cancellation or a file",
          "[stage_fallback]") {
  CHECK(display_retreats(Refusal{RefusalCode::GpuMemoryExhausted, "pl_tex_recreate"}));
  CHECK(display_retreats(Refusal{RefusalCode::VendorCallFailed, "pl_render_image"}));
  CHECK(display_retreats(Refusal{RefusalCode::VulkanCallFailed, "vkAllocateMemory"}));
  CHECK_FALSE(display_retreats(Refusal{RefusalCode::DeviceLost, "lost"}));
  CHECK_FALSE(display_retreats(Refusal{RefusalCode::DecodeFailed, "damaged packet"}));
  CHECK_FALSE(
      display_retreats(Refusal{.code = RefusalCode::VendorCallFailed, .detail = "x", .key = "other"}));
  // The fallback itself: interpolation first, as for a stage refusal.
  StageMemory memory;
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  CHECK(retreat_stage(&memory, Refusal{RefusalCode::VendorCallFailed, "pl_render_image"}, wanted, true, true,
                      kWidth, kHeight, kLibrary, "ep01.mkv") == ChainStage::Motion);
}

// E11-02: SPAN loads before TemporalFix; cancelling TemporalFix's build leaves SPAN's engine playing.
TEST_CASE("cancelling TemporalFix keeps a loaded SPAN", "[stage_fallback]") {
  PlaySettings wanted = chain(PrecisionTier::Balanced);
  wanted.temporal_fix = TemporalFix::Light;
  StageMemory memory;
  memory.remember(
      {.stage = ChainStage::Upscale,
       .signature = temporal_cancel_signature(kLibrary),
       .refusal = {.code = RefusalCode::Cancelled, .detail = "cancelled", .key = std::string(kWatchNowKey)},
       .cancelled = true,
       .file = "ep01.mkv"});
  const auto plan = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep01.mkv", true);
  REQUIRE(plan);
  CHECK(plan->settings.upscale);
  CHECK(plan->settings.work_height == wanted.work_height);
  CHECK(plan->settings.temporal_fix == TemporalFix::Off);
  // Interpolation would build after it: no second preparation screen for this video.
  CHECK(plan->settings.rife_factor == 0);
  const std::string notice = stage_notice(plan->notes).str();
  CHECK(notice.find("temporal stabilization") != std::string::npos);
  CHECK(notice.find("without upscaling") == std::string::npos);
  // The next video tries everything again.
  const auto next = plan_stages(wanted, memory, kWidth, kHeight, kLibrary, "ep02.mkv", true);
  REQUIRE(next);
  CHECK(next->settings == wanted);
}

// E11-15: lightening the interpolation with a plain warp or the smoothed drawings tries it again.
TEST_CASE("the interpolation signature counts the options that lighten it", "[stage_fallback]") {
  const PlaySettings wanted = chain(PrecisionTier::Balanced);
  const std::string base = stage_signature(ChainStage::Motion, wanted, kWidth, kHeight, kLibrary);
  PlaySettings lighter = wanted;
  lighter.cubic_warp = !wanted.cubic_warp;
  CHECK(stage_signature(ChainStage::Motion, lighter, kWidth, kHeight, kLibrary) != base);
  lighter = wanted;
  lighter.smooth_drawings = !wanted.smooth_drawings;
  CHECK(stage_signature(ChainStage::Motion, lighter, kWidth, kHeight, kLibrary) != base);
}

}  // namespace kirari::app::play
