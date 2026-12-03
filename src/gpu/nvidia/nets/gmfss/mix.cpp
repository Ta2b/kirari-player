// Les options des morceaux du GMFSS natif (nets/gmfss/mix.h).
#include "gpu/nvidia/nets/gmfss/mix.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <utility>

namespace kirari::gpu::cuda::gmfss_mix {

namespace {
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

std::vector<RifeNativePrecision> precisions(const std::vector<int>& options) {
  std::vector<RifeNativePrecision> out;
  out.reserve(options.size());
  for (const int o : options) out.push_back(kLadder[static_cast<std::size_t>(o)]);
  return out;
}

std::string mix_name(const std::vector<std::string>& pieces, const std::vector<int>& options) {
  std::string name;
  for (std::size_t p = 0; p < options.size() && p < pieces.size(); ++p) {
    if (p > 0) name += ", ";
    name += pieces[p] + " " + kLadderNames[static_cast<std::size_t>(options[p])];
  }
  return name;
}

}  // namespace kirari::gpu::cuda::gmfss_mix
