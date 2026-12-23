// The real durations of engine preparations (build_history.h).
#include "app/play/ui/build_history.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <sstream>

#include "app/play/session/tsv_store.h"
#include "core/charconv.h"
#include "core/log.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

constexpr std::string_view kFileName = "build-times.tsv";
// Like expected_build_seconds: more pixels lengthen preparation as pixels^0.8; fewer hardly shorten it.
constexpr double kPixelExponent = 0.8;

std::vector<std::string_view> fields(std::string_view line) {
  std::vector<std::string_view> out;
  while (true) {
    const std::size_t tab = line.find('\t');
    out.push_back(line.substr(0, tab));
    if (tab == std::string_view::npos) break;
    line.remove_prefix(tab + 1);
  }
  return out;
}

template <class T>
bool number(std::string_view text, T& out) {
  return !text.empty() && core::from_chars(text.data(), text.data() + text.size(), out).ec == std::errc{};
}

bool same_key(const BuildKey& a, const BuildKey& b) {
  return a.model == b.model && a.width == b.width && a.height == b.height && a.backend == b.backend;
}

}  // namespace

std::vector<BuildRecord> parse_build_history(std::string_view text) {
  std::vector<BuildRecord> records;
  while (!text.empty()) {
    const std::size_t end = text.find('\n');
    std::string_view line = text.substr(0, end);
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty() || line.front() == '#') continue;
    const auto f = fields(line);
    if (f.size() != 5) continue;
    BuildRecord r;
    r.key.model = std::string(f[0]);
    r.key.backend = std::string(f[3]);
    if (r.key.model.empty() || !number(f[1], r.key.width) || !number(f[2], r.key.height) ||
        !number(f[4], r.seconds) || r.key.width <= 0 || r.key.height <= 0 || !std::isfinite(r.seconds) ||
        r.seconds <= 0.0 || r.seconds > 24.0 * 3600.0)
      continue;
    records.push_back(std::move(r));
  }
  return records;
}

std::string format_build_history(const std::vector<BuildRecord>& records) {
  // The most recent of each key, in the order of their last measurement.
  std::vector<BuildRecord> kept;
  for (auto it = records.rbegin(); it != records.rend() && kept.size() < kMaxBuildRecords; ++it)
    if (std::ranges::none_of(kept, [&](const BuildRecord& k) { return same_key(k.key, it->key); }))
      kept.push_back(*it);
  std::ranges::reverse(kept);
  std::string text = "# Real durations of engine preparations: model, width, height, backend, s\n";
  for (const BuildRecord& r : kept)
    text += std::format("{}\t{}\t{}\t{}\t{:.1f}\n", r.key.model, r.key.width, r.key.height, r.key.backend,
                        r.seconds);
  return text;
}

std::optional<double> recorded_build_seconds(const std::vector<BuildRecord>& records, const BuildKey& key) {
  const std::int64_t pixels = std::int64_t{key.width} * key.height;
  const BuildRecord* nearest = nullptr;
  std::int64_t nearest_gap = 0;
  for (const BuildRecord& r : records) {  // a key's last measurement wins
    if (r.key.model != key.model || r.key.backend != key.backend) continue;
    const std::int64_t gap = std::llabs(std::int64_t{r.key.width} * r.key.height - pixels);
    if (nearest == nullptr || gap <= nearest_gap) {
      nearest = &r;
      nearest_gap = gap;
    }
  }
  if (nearest == nullptr) return std::nullopt;
  const std::int64_t from = std::int64_t{nearest->key.width} * nearest->key.height;
  if (pixels <= from) return nearest->seconds;
  return nearest->seconds * std::pow(static_cast<double>(pixels) / static_cast<double>(from), kPixelExponent);
}

std::vector<BuildRecord> read_build_history(const std::filesystem::path& engines_dir) {
  auto text = core::read_text_file_if_present(engines_dir / kFileName);
  if (!text || !*text) return {};
  return parse_build_history(**text);
}

void record_build(const std::filesystem::path& engines_dir, const BuildKey& key, double seconds) {
  // Unreadable: refused, otherwise the rewrite would lose all the other durations.
  const auto text = tsv::read_text(engines_dir / kFileName, tsv::ReadFor::Rewrite);
  if (!text) {
    log_channel("app")->warn("{} not written: {}", kFileName, text.error().detail);
    return;
  }
  std::vector<BuildRecord> records = parse_build_history(*text);
  records.push_back({.key = key, .seconds = seconds});
  if (auto written = core::write_text_atomically(engines_dir / kFileName, format_build_history(records));
      !written)
    log_channel("app")->warn("{} not written: {}", kFileName, written.error().detail);
}

std::int64_t shown_remaining_seconds(double remaining) {
  const auto s = static_cast<std::int64_t>(std::ceil(std::max(remaining, 0.0)));
  if (s > 120) return (s + 59) / 60 * 60;
  if (s > 10) return (s + 4) / 5 * 5;
  return s;
}

}  // namespace kirari::app::play
