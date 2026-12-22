// What stops an export (export_checks.h): a stage the preparation left out (F41-02) and a refusal of the
// source during the export (F41-01), which used to end in "Export done" on a file without the stage or
// shorter than the source.
#include "app/play/export/export_checks.h"

#include <deque>
#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/visible_error.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Export: a requested stage the preparation left out stops it", "[app][export]") {
  CHECK_FALSE(export_chain_gap({}));
  CHECK_FALSE(export_chain_gap({.temporal_fix_wanted = true, .temporal_fix = true}));
  CHECK_FALSE(export_chain_gap({.gmfss_wanted = true, .gmfss = true}));
  // TemporalFix's model missing: the preparation goes on without it, the export does not.
  CHECK(export_chain_gap({.temporal_fix_wanted = true, .temporal_fix = false}));
  // GMFSS refused: RIFE would play in its place.
  CHECK(export_chain_gap({.gmfss_wanted = true, .gmfss = false}));
  // DistilDRBA missing or refused: the same.
  CHECK_FALSE(export_chain_gap({.drba_wanted = true, .drba = true}));
  CHECK(export_chain_gap({.drba_wanted = true, .drba = false}));
  CHECK(export_chain_gap({.left_out = {"neither CUDA nor Vulkan chosen: no SPAN or RIFE"}}));
  const Refusal refused{RefusalCode::FeatureUnavailable, "shaders"};
  // Anime4K refused: the work frame without upscaling.
  CHECK(export_chain_gap(
      {.notes = {{.stage = ChainStage::Upscale, .change = StageChange::Dropped, .refusal = refused}}}));
  CHECK(export_chain_gap(
      {.notes = {{.stage = ChainStage::Motion, .change = StageChange::Cancelled, .refusal = refused}}}));
  CHECK(export_chain_gap({.notes = {{.stage = ChainStage::Upscale,
                                     .change = StageChange::Fallback,
                                     .refusal = refused,
                                     .part = StagePart::TemporalFix}}}));
}

TEST_CASE("Export: an engine's own fallback plays its stage and is said at the end", "[app][export]") {
  const std::vector<StageNote> notes{{.stage = ChainStage::Motion,
                                      .change = StageChange::Fallback,
                                      .refusal = Refusal{RefusalCode::FeatureUnavailable, "fused"}}};
  CHECK_FALSE(export_chain_gap({.notes = notes}));
  CHECK_FALSE(export_fallbacks(notes).empty());
  CHECK(export_fallbacks({}).empty());
}

TEST_CASE("Export: a recoverable refusal of the source fails it", "[app][export]") {
  std::deque<RingFrame> waiting;
  std::optional<StreamEnded> ended;
  std::optional<Refusal> failure;
  MainInbox::Message frame = RingFrame{.slot = 1, .pts_us = 0};
  take_export_message(frame, waiting, ended, failure);
  CHECK(waiting.size() == 1);
  // A read error that lasts: the source treats the rest of the file as its end and goes on.
  MainInbox::Message refusal = StageRefusal{
      .stage = "source",
      .refusal = Refusal{.code = RefusalCode::MediaUnreadable, .detail = "EIO", .recoverable = true},
      .fatal = false};
  take_export_message(refusal, waiting, ended, failure);
  MainInbox::Message end = StreamEnded{};
  take_export_message(end, waiting, ended, failure);
  CHECK(ended);
  REQUIRE(failure);
  CHECK(failure->code == RefusalCode::MediaUnreadable);
}

// An unfinished download: the container announces 40 s, the packets stop at 20 s, and nothing else says it.
TEST_CASE("Export: a source that stops well before its duration is said at the end", "[app][export]") {
  constexpr std::int64_t kSecond = 1'000'000;
  std::deque<RingFrame> waiting;
  std::optional<StreamEnded> ended;
  std::optional<Refusal> failure;
  MainInbox::Message end = StreamEnded{.read = {.played_us = 19'979'000, .all_us = 19'979'000}};
  take_export_message(end, waiting, ended, failure);
  CHECK_FALSE(failure);
  REQUIRE(ended);
  const i18n::Translated cut = export_cut_short(*ended, 40 * kSecond, 0);
  CHECK(cut.str().contains("0:19"));
  CHECK(cut.str().contains("0:40"));
  const FrenchUi french;
  CHECK(export_cut_short(*ended, 40 * kSecond, 0).str().contains("s'arrête à 0:19 sur 0:40"));
  // Whole, of an unknown duration, or whose duration covers a subtitle line left open past its end.
  CHECK(export_cut_short(*ended, 20 * kSecond, 0).empty());
  CHECK(export_cut_short(*ended, 0, 0).empty());
  CHECK(export_cut_short(*ended, 40 * kSecond, 20 * kSecond).empty());
}

// The gpu stage refuses a frame of another size without calling it fatal: playback reopens the chain on it. A
// file being exported has one size, the export says so instead of ending on what it has written.
TEST_CASE("Export: a source that changes size stops it, with its reason", "[app][export]") {
  std::deque<RingFrame> waiting;
  std::optional<StreamEnded> ended;
  std::optional<Refusal> failure;
  MainInbox::Message refusal =
      StageRefusal{.stage = "gpu", .refusal = Refusal{RefusalCode::SourceResized, "1280x720"}};
  take_export_message(refusal, waiting, ended, failure);
  REQUIRE(failure);
  CHECK(failure->code == RefusalCode::SourceResized);
  CHECK(visible_error(*failure).contains("exported file"));
  const FrenchUi french;
  CHECK(visible_error(*failure).contains("fichier exporté"));
}

}  // namespace
}  // namespace kirari::app::play
