// The episodes waiting for the lists, on disk (list_queue_store.h): a text file rewritten in one go.
#include "app/play/session/list_queue_store.h"

#include <cstddef>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "app/play/session/tsv_store.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

constexpr std::size_t kFields = 19;
constexpr std::size_t kWaitingSeries = 500;

bool flag(std::string_view field, bool& value) {
  value = field == "1";
  return value || field == "0";
}

std::optional<QueuedSend> parse_line(std::string_view line) {
  const std::vector<std::string_view> fields = tsv::fields(line);
  if (fields.size() < kFields || fields[8].empty()) return std::nullopt;
  QueuedSend queued;
  EpisodeName name{.title = std::string(fields[5])};
  FolderSeries& series = queued.series;
  int mal = -1;
  int offset = -1;
  if (!flag(fields[0], queued.watch.anilist) || !flag(fields[1], queued.watch.mal) ||
      !tsv::number(fields[2], name.episode) || !flag(fields[3], name.film) ||
      !flag(fields[4], name.special) || !tsv::number(fields[6], name.season) ||
      !tsv::number(fields[7], name.year) || !tsv::number(fields[9], series.anilist_id) ||
      !tsv::number(fields[10], mal) || !tsv::number(fields[11], series.episodes) ||
      !tsv::number(fields[14], series.name_season) || !tsv::number(fields[15], series.name_year) ||
      !tsv::number(fields[16], offset) || !tsv::number(fields[17], queued.numbers.lowest) ||
      !tsv::number(fields[18], queued.numbers.highest))
    return std::nullopt;
  queued.watch.name = std::move(name);
  queued.watch.file = core::path_from_utf8(fields[8]);
  if (mal > 0) series.mal_id = mal;
  series.title = std::string(fields[12]);
  series.name_title = std::string(fields[13]);
  if (offset >= 0) series.offset = offset;
  queued.later = tsv::later_fields(line, kFields);
  return queued;
}

// Nothing for a path no line can carry. The path is written as it is, already absolute, and not resolved
// (tsv::path_field): a share gone since would lose its episode or hold the closing, and a file reached by a
// link has its neighbours beside the link.
std::string line_of(const QueuedSend& queued) {
  const std::string path = core::to_utf8(queued.watch.file);
  if (path.empty() || path.find_first_of("\t\n\r") != std::string::npos || !queued.watch.name) return {};
  const EpisodeName& name = *queued.watch.name;
  const FolderSeries& series = queued.series;
  return std::format("{:d}\t{:d}\t{}\t{:d}\t{:d}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}{}\n",
                     queued.watch.anilist, queued.watch.mal, name.episode, name.film, name.special,
                     tsv::one_line(name.title), name.season, name.year, path, series.anilist_id,
                     series.mal_id.value_or(-1), series.episodes, tsv::one_line(series.title),
                     tsv::one_line(series.name_title), series.name_season, series.name_year,
                     series.offset.value_or(-1), queued.numbers.lowest, queued.numbers.highest, queued.later);
}

std::mutex& writers() {
  static std::mutex mutex;
  return mutex;
}

}  // namespace

std::vector<QueuedSend> read_waiting(const std::filesystem::path& store) {
  return tsv::read_entries(store, tsv::ReadFor::Lookup, parse_line).value_or(std::vector<QueuedSend>{});
}

std::expected<void, Refusal> keep_waiting(const std::filesystem::path& store,
                                          const std::vector<QueuedSend>& before,
                                          const std::vector<QueuedSend>& now) {
  const auto turn = tsv::write_turn(store, writers());
  if (!turn) return std::unexpected(turn.error());
  auto loaded = tsv::read_entries(store, tsv::ReadFor::Rewrite, parse_line);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  ListQueue kept(std::move(*loaded));
  for (const QueuedSend& one : before) kept.done(one);
  for (const QueuedSend& one : now) kept.add(one);
  std::vector<QueuedSend> entries = kept.entries();
  tsv::keep_last(entries, kWaitingSeries);
  std::string text;
  for (const QueuedSend& one : entries) text += line_of(one);
  if (!text.empty()) return core::write_text_atomically(store, text);
  std::error_code error;
  std::filesystem::remove(store, error);
  if (error) return refuse(RefusalCode::FileUnwritable, error.message());
  return {};
}

}  // namespace kirari::app::play
