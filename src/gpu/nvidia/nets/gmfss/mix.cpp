// Les options des morceaux du GMFSS natif (nets/gmfss/mix.h).
#include "gpu/nvidia/nets/gmfss/mix.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <utility>

namespace kirari::gpu::cuda::gmfss_mix {

namespace {
constexpr std::string_view kHintHeader = "kirari-gmfss-mix 1\ndb ";
constexpr std::string_view kConvHeader = "kirari-gmfss-conv 1\n";
constexpr int kMaxConvLayers = 512;
template <typename T>
bool number(std::string_view text, T& value) {
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  return ec == std::errc{} && end == text.data() + text.size();
}

std::optional<std::array<int, 10>> conv_row(std::string_view line) {
  std::array<int, 10> row{};
  for (std::size_t i = 0; i < row.size(); ++i) {
    const auto split = line.find(' ');
    if (!number(line.substr(0, split), row[i]) || (split == line.npos) != (i + 1 == row.size()))
      return std::nullopt;
    if (split != line.npos) line.remove_prefix(split + 1);
  }
  return row;
}

bool valid_conv_row(const std::array<int, 10>& r) {
  const auto tile = [](int v) { return v == 16 || v == 32 || v == 64; };
  const auto flag = [](int v) { return v == 0 || v == 1; };
  return r[0] >= 0 && r[0] < kMaxConvLayers && r[1] >= 0 && r[1] < 3 && tile(r[2]) && tile(r[3]) &&
         (r[4] == 1 || r[4] == 2) && r[5] >= 1 && r[5] <= 4096 && r[6] >= 0 && r[6] <= 4096 && flag(r[7]) &&
         flag(r[8]) && flag(r[9]);
}
}  // namespace

std::string conv_hints_text(std::span<const GmfssConvTuned> shapes) {
  std::string text(kConvHeader);
  for (const auto& s : shapes)
    text += std::format("{} {} {} {} {} {} {} {} {} {}\n", s.layer, s.sums, s.kc, s.ct, s.rows, s.ksplit,
                        s.bands, static_cast<int>(s.ahead), static_cast<int>(s.compact_encoder),
                        static_cast<int>(s.resident_residual));
  return text;
}

std::optional<std::vector<GmfssConvTuned>> parse_conv_hints(std::string_view text) {
  if (!text.starts_with(kConvHeader)) return std::nullopt;
  text.remove_prefix(kConvHeader.size());
  std::vector<GmfssConvTuned> out;
  int previous = -1;
  while (!text.empty()) {
    const auto newline = text.find('\n');
    if (newline == text.npos) return std::nullopt;
    const auto row = conv_row(text.substr(0, newline));
    if (!row || !valid_conv_row(*row)) return std::nullopt;
    const auto& r = *row;
    const int key = 3 * r[0] + r[1];
    if (key <= previous) return std::nullopt;
    previous = key;
    out.push_back({.layer = r[0],
                   .sums = r[1],
                   .kc = r[2],
                   .ct = r[3],
                   .rows = r[4],
                   .ksplit = r[5],
                   .bands = r[6],
                   .ahead = r[7] == 1,
                   .compact_encoder = r[8] == 1,
                   .resident_residual = r[9] == 1});
    text.remove_prefix(newline + 1);
  }
  if (out.empty()) return std::nullopt;
  return out;
}

std::string hint_text(const Hint& hint) {
  std::string text = std::format("{}{:.17g}\noptions", kHintHeader, hint.db);
  for (const int option : hint.options) text += std::format(" {}", option);
  return text + '\n';
}

std::optional<Hint> parse_hint(std::string_view text, const std::vector<bool>& heads) {
  if (heads.empty() || !text.starts_with(kHintHeader)) return std::nullopt;
  text.remove_prefix(kHintHeader.size());
  const auto split = text.find('\n');
  Hint hint;
  if (split == text.npos || !number(text.substr(0, split), hint.db) || !std::isfinite(hint.db) ||
      hint.db <= 0.0 || hint.db > 200.0)
    return std::nullopt;
  text.remove_prefix(split + 1);
  if (!text.starts_with("options ") || !text.ends_with('\n')) return std::nullopt;
  text.remove_prefix(8);
  text.remove_suffix(1);
  const auto allowed = candidates(heads);
  for (std::size_t p = 0; p < heads.size(); ++p) {
    const auto end = text.find(' ');
    int option = -1;
    if (!number(text.substr(0, end), option) || std::ranges::find(allowed[p], option) == allowed[p].end() ||
        (end == text.npos) != (p + 1 == heads.size()))
      return std::nullopt;
    hint.options.push_back(option);
    if (end != text.npos) text.remove_prefix(end + 1);
  }
  return hint;
}

bool hint_quality_holds(const Hint& hint, double min_db, double measured_db) {
  return std::isfinite(measured_db) && measured_db >= min_db && measured_db >= hint.db - 1.0;
}

bool hint_holds(const Hint& hint, double min_db, double measured_db, double trt_ms, double native_ms) {
  return hint_quality_holds(hint, min_db, measured_db) && std::isfinite(trt_ms) && std::isfinite(native_ms) &&
         beats(trt_ms, native_ms);
}

std::vector<std::vector<int>> candidates(const std::vector<bool>& heads) {
  std::vector<std::vector<int>> out;
  for (const bool head : heads) {
    std::vector<int> rungs{kF16, kMixed, kF32};
    if (head) rungs.insert(rungs.begin() + 1, kHeadF32);
    out.push_back(std::move(rungs));
  }
  return out;
}

native_mix::Options uniform(std::size_t pieces, int rung) {
  return native_mix::Options(pieces, rung);
}

std::vector<RifeNativePrecision> precisions(const native_mix::Options& options) {
  std::vector<RifeNativePrecision> out;
  out.reserve(options.size());
  for (const int o : options) out.push_back(kLadder[static_cast<std::size_t>(o)]);
  return out;
}

native_mix::Problem problem(native_mix::Grid times, const std::vector<bool>& heads, std::vector<double> peak,
                            std::vector<double> floor, double min_db) {
  return native_mix::Problem{.times = std::move(times),
                             .cands = candidates(heads),
                             .base = uniform(heads.size(), kF32),
                             .seeds = {uniform(heads.size(), kF16), uniform(heads.size(), kMixed)},
                             .peak = std::move(peak),
                             .floor = std::move(floor),
                             .min_db = min_db};
}

std::string mix_name(const std::vector<std::string>& pieces, const native_mix::Options& options) {
  std::string name;
  for (std::size_t p = 0; p < options.size() && p < pieces.size(); ++p) {
    if (p > 0) name += ", ";
    name += pieces[p] + " " + kLadderNames[static_cast<std::size_t>(options[p])];
  }
  return name;
}

}  // namespace kirari::gpu::cuda::gmfss_mix
