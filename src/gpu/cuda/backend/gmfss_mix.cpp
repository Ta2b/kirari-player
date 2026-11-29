// Les options des morceaux du GMFSS natif (gmfss_mix.h).
#include "gpu/cuda/backend/gmfss_mix.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <utility>

namespace kirari::gpu::cuda::gmfss_mix {

namespace {
constexpr std::string_view kHintHeader = "kirari-gmfss-mix 1\ndb ";
template <typename T>
bool number(std::string_view text, T& value) {
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  return ec == std::errc{} && end == text.data() + text.size();
}
}  // namespace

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
