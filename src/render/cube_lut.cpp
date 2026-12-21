// 3D .cube LUT (cube_lut.h, docs/luts.md): parsing, repair of out-of-gamut entries, texture of the look hook,
// trilinear lookup of the stack and writing.
#include "render/cube_lut.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>

#include "core/text.h"

namespace kirari::render {
namespace {

// --- Parsing the .cube ---

Refusal refused(std::string detail) {
  return Refusal{RefusalCode::FileUnreadable, std::move(detail)};
}

// A decimal float (sign, digits, point, exponent), independent of the locale and of floating-point
// std::from_chars, which macOS's libc++ does not provide.
// The power of ten in two halves, each finite: a zero with a large exponent ("0e999") is a zero, not 0 × inf;
// a non-zero mantissa still overflows to inf and is refused.
bool read_float(std::string_view& text, float& out) {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
  std::size_t at = 0;
  bool negative = false;
  if (at < text.size() && (text[at] == '+' || text[at] == '-')) negative = text[at++] == '-';
  double mantissa = 0.0;
  int digits = 0;
  while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
    mantissa = mantissa * 10.0 + (text[at++] - '0');
    ++digits;
  }
  int exponent = 0;
  if (at < text.size() && text[at] == '.') {
    ++at;
    while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
      mantissa = mantissa * 10.0 + (text[at++] - '0');
      --exponent;
      ++digits;
    }
  }
  if (digits == 0) return false;
  if (at < text.size() && (text[at] == 'e' || text[at] == 'E')) {
    std::size_t probe = at + 1;
    bool exponent_negative = false;
    if (probe < text.size() && (text[probe] == '+' || text[probe] == '-'))
      exponent_negative = text[probe++] == '-';
    int value = 0;
    int exponent_digits = 0;
    while (probe < text.size() && text[probe] >= '0' && text[probe] <= '9') {
      value = std::min(value * 10 + (text[probe++] - '0'), 400);
      ++exponent_digits;
    }
    if (exponent_digits == 0) return false;
    exponent += exponent_negative ? -value : value;
    at = probe;
  }
  if (at < text.size() && text[at] != ' ' && text[at] != '\t') return false;
  out = static_cast<float>((negative ? -mantissa : mantissa) * std::pow(10.0, exponent / 2) *
                           std::pow(10.0, exponent - exponent / 2));
  if (!std::isfinite(out)) return false;
  text.remove_prefix(at);
  return true;
}

bool read_triple(std::string_view text, float (&out)[3]) {
  for (float& value : out) {
    if (!read_float(text, value)) return false;
  }
  return core::trim(text).empty();
}

// An infinite range would write "inf" into the shader (which would no longer compile); near zero, a black
// would give 0/0.
bool domain_usable(float lo, float hi) {
  const float span = hi - lo;
  return std::isfinite(lo) && std::isfinite(hi) && std::isfinite(span) && span >= 1e-6F;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<CubeLut, Refusal> parse_cube(std::string_view text) {
  if (text.size() > kLutMaxBytes) return std::unexpected(refused("LUT too large"));
  CubeLut lut;
  float domain_min[3] = {0.0F, 0.0F, 0.0F};
  float domain_max[3] = {1.0F, 1.0F, 1.0F};
  std::size_t expected = 0;
  bool in_data = false;
  std::size_t line_number = 0;
  while (!text.empty()) {
    const std::size_t end = text.find('\n');
    std::string_view line = core::trim(text.substr(0, end));
    text = end == std::string_view::npos ? std::string_view{} : text.substr(end + 1);
    ++line_number;
    if (line.empty() || line.front() == '#') continue;
    if (!in_data) {
      if (line.starts_with("TITLE")) {
        std::string_view title = core::trim(line.substr(5));
        if (title.size() >= 2 && title.front() == '"' && title.back() == '"')
          title = title.substr(1, title.size() - 2);
        lut.title = std::string(title);
        continue;
      }
      if (line.starts_with("LUT_1D_SIZE")) return std::unexpected(refused("1D LUT: only 3D LUTs are read"));
      if (line.starts_with("LUT_3D_SIZE")) {
        int size = 0;
        const std::string_view value = core::trim(line.substr(11));
        const auto [ptr, error] = std::from_chars(value.data(), value.data() + value.size(), size);
        if (error != std::errc{} || ptr != value.data() + value.size())
          return std::unexpected(refused(std::format("line {}: LUT_3D_SIZE unreadable", line_number)));
        if (size < kLutMinSize || size > kLutMaxSize)
          return std::unexpected(
              refused(std::format("LUT_3D_SIZE = {} ({} to {} points)", size, kLutMinSize, kLutMaxSize)));
        lut.size = size;
        expected =
            static_cast<std::size_t>(size) * static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
        lut.rgb.reserve(expected * 3);
        continue;
      }
      if (line.starts_with("DOMAIN_MIN") || line.starts_with("DOMAIN_MAX")) {
        auto& target = line.starts_with("DOMAIN_MIN") ? domain_min : domain_max;
        if (!read_triple(line.substr(10), target))
          return std::unexpected(refused(std::format("line {}: DOMAIN unreadable", line_number)));
        continue;
      }
      if (line.starts_with("LUT_3D_INPUT_RANGE")) {  // "min max" for the three channels
        std::string_view range = line.substr(18);
        float lo = 0.0F;
        float hi = 0.0F;
        if (!read_float(range, lo) || !read_float(range, hi) || !core::trim(range).empty() || !(hi > lo))
          return std::unexpected(refused(std::format("line {}: LUT_3D_INPUT_RANGE unreadable", line_number)));
        std::fill(std::begin(domain_min), std::end(domain_min), lo);
        std::fill(std::begin(domain_max), std::end(domain_max), hi);
        continue;
      }
      if (line.starts_with("LUT_") || line.starts_with("DOMAIN_"))
        return std::unexpected(refused(std::format("line {}: unknown keyword", line_number)));
      in_data = true;  // the first line that is neither a keyword nor a comment opens the data
    }
    if (lut.size == 0) return std::unexpected(refused("LUT_3D_SIZE missing before the data"));
    float rgb[3];
    if (!read_triple(line, rgb))
      return std::unexpected(refused(std::format("line {}: three numbers expected", line_number)));
    if (lut.rgb.size() >= expected * 3)
      return std::unexpected(refused(std::format("more than {} data lines", expected)));
    for (int c = 0; c < 3; ++c) {
      if (!domain_usable(domain_min[c], domain_max[c]))
        return std::unexpected(refused("DOMAIN_MAX must exceed DOMAIN_MIN by at least 1e-6"));
      lut.rgb.push_back(rgb[c]);  // the domain applies to the input, not to the output
    }
  }
  for (std::size_t c = 0; c < 3; ++c) {
    lut.domain_min[c] = domain_min[c];
    lut.domain_max[c] = domain_max[c];
  }
  if (lut.size == 0) return std::unexpected(refused("LUT_3D_SIZE missing"));
  if (lut.rgb.size() != expected * 3)
    return std::unexpected(refused(std::format("{} data lines instead of {}", lut.rgb.size() / 3, expected)));
  return lut;
}

// --- Repair and identity ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::size_t fill_unreachable(CubeLut& lut) {
  const auto n = static_cast<std::size_t>(lut.size);
  if (n < 2 || lut.rgb.size() != n * n * n * 3) return 0;
  const auto index = [&](std::size_t r, std::size_t g, std::size_t b) { return (b * n * n + g * n + r); };
  // Invalid: exactly black output while the input is not close to black (sum of indices > 3).
  std::vector<char> valid(n * n * n, 1);
  std::size_t invalid = 0;
  for (std::size_t b = 0; b < n; ++b)
    for (std::size_t g = 0; g < n; ++g)
      for (std::size_t r = 0; r < n; ++r) {
        const std::size_t i = index(r, g, b);
        if (r + g + b > 3 && lut.rgb[3 * i] == 0.0F && lut.rgb[3 * i + 1] == 0.0F &&
            lut.rgb[3 * i + 2] == 0.0F) {
          valid[i] = 0;
          ++invalid;
        }
      }
  const std::size_t total = invalid;
  while (invalid > 0) {  // one layer of neighbors per round, toward the inside of the black area
    std::vector<std::size_t> fill;
    std::vector<std::array<float, 3>> values;
    for (std::size_t b = 0; b < n; ++b)
      for (std::size_t g = 0; g < n; ++g)
        for (std::size_t r = 0; r < n; ++r) {
          if (valid[index(r, g, b)]) continue;
          std::array<float, 3> sum{0.0F, 0.0F, 0.0F};
          int count = 0;
          const std::array<std::array<int, 3>, 6> steps{
              {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}}};
          for (const auto& step : steps) {
            const auto rr = static_cast<long>(r) + step[0];
            const auto gg = static_cast<long>(g) + step[1];
            const auto bb = static_cast<long>(b) + step[2];
            if (rr < 0 || gg < 0 || bb < 0 || rr >= static_cast<long>(n) || gg >= static_cast<long>(n) ||
                bb >= static_cast<long>(n))
              continue;
            const std::size_t j = index(static_cast<std::size_t>(rr), static_cast<std::size_t>(gg),
                                        static_cast<std::size_t>(bb));
            if (!valid[j]) continue;
            for (std::size_t c = 0; c < 3; ++c) sum[c] += lut.rgb[3 * j + c];
            ++count;
          }
          if (count == 0) continue;
          fill.push_back(index(r, g, b));
          values.push_back({sum[0] / static_cast<float>(count), sum[1] / static_cast<float>(count),
                            sum[2] / static_cast<float>(count)});
        }
    if (fill.empty()) break;  // no valid neighbor left: the rest is left as is
    for (std::size_t k = 0; k < fill.size(); ++k) {
      for (std::size_t c = 0; c < 3; ++c) lut.rgb[3 * fill[k] + c] = values[k][c];
      valid[fill[k]] = 1;
    }
    invalid -= fill.size();
  }
  return total - invalid;
}

CubeLut identity_lut(int size) {
  CubeLut lut;
  lut.size = size;
  const auto n = static_cast<std::size_t>(size);
  lut.rgb.reserve(n * n * n * 3);
  for (int b = 0; b < size; ++b)
    for (int g = 0; g < size; ++g)
      for (int r = 0; r < size; ++r) {
        lut.rgb.push_back(static_cast<float>(r) / static_cast<float>(size - 1));
        lut.rgb.push_back(static_cast<float>(g) / static_cast<float>(size - 1));
        lut.rgb.push_back(static_cast<float>(b) / static_cast<float>(size - 1));
      }
  return lut;
}

// --- Hook texture ---

// In 32-bit floats. In half floats, each node of a PQ LUT would round by up to 0.25 10-bit code, and the 19
// slots of the shipped stack would add up to 2. The price: a text twice as long (8 digits per component) and
// a texture twice as heavy (33³ × 16 bytes per distinct LUT: 2.3 MB for the four of the stack).
std::string lut_texture_block(const CubeLut& lut, std::string_view name) {
  std::string out =
      std::format("//!TEXTURE {}\n//!SIZE {} {} {}\n//!FORMAT rgba32f\n//!FILTER LINEAR\n//!BORDER CLAMP\n",
                  name, lut.size, lut.size, lut.size);
  static constexpr char kHex[] = "0123456789abcdef";
  const std::size_t texels = lut.rgb.size() / 3;
  out.reserve(out.size() + texels * 32 + texels / 4 + 8);
  const auto put = [&](float value) {  // little-endian, like the texture in memory
    const auto bits = std::bit_cast<std::uint32_t>(value);
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
      const auto byte = static_cast<unsigned char>((bits >> shift) & 0xffU);
      out.push_back(kHex[byte >> 4U]);
      out.push_back(kHex[byte & 0xfU]);
    }
  };
  for (std::size_t i = 0; i < texels; ++i) {
    put(lut.rgb[3 * i]);
    put(lut.rgb[3 * i + 1]);
    put(lut.rgb[3 * i + 2]);
    put(1.0F);
    if (i % 4 == 3) out.push_back('\n');
  }
  out.push_back('\n');
  return out;
}

// --- Trilinear lookup and stack ---

std::array<float, 3> sample_lut(const CubeLut& lut, const std::array<float, 3>& c) {
  const int n = lut.size;
  std::array<int, 3> lo{};
  std::array<float, 3> t{};
  for (std::size_t k = 0; k < 3; ++k) {
    const float span = lut.domain_max[k] - lut.domain_min[k];
    const float in = span > 0.0F ? (c[k] - lut.domain_min[k]) / span : c[k];
    const float x = std::clamp(in, 0.0F, 1.0F) * static_cast<float>(n - 1);
    lo[k] = std::min(static_cast<int>(x), n - 2);
    t[k] = x - static_cast<float>(lo[k]);
  }
  const auto un = [](int v) { return static_cast<std::size_t>(v); };
  const auto at = [&](int r, int g, int b, std::size_t ch) {
    return lut.rgb[((((un(b) * un(n)) + un(g)) * un(n) + un(r)) * 3) + ch];
  };
  std::array<float, 3> out{};
  for (int corner = 0; corner < 8; ++corner) {
    const int dr = corner & 1;
    const int dg = (corner >> 1) & 1;
    const int db = (corner >> 2) & 1;
    const float w =
        (dr != 0 ? t[0] : 1.0F - t[0]) * (dg != 0 ? t[1] : 1.0F - t[1]) * (db != 0 ? t[2] : 1.0F - t[2]);
    for (std::size_t ch = 0; ch < 3; ++ch) out[ch] += w * at(lo[0] + dr, lo[1] + dg, lo[2] + db, ch);
  }
  return out;
}

bool LookChain::active() const {
  for (std::size_t slot = 0; slot < luts.size() && slot < mixes.size(); ++slot)
    if (luts[slot] != nullptr && luts[slot]->size >= 2 && mixes[slot] > 0.0) return true;
  return false;
}

std::array<float, 3> sample_chain(const LookChain& chain, std::array<float, 3> c) {
  for (std::size_t slot = 0; slot < chain.luts.size() && slot < chain.mixes.size(); ++slot) {
    const CubeLut* lut = chain.luts[slot];
    if (lut == nullptr || lut->size < 2 || chain.mixes[slot] <= 0.0) continue;
    const auto mix = static_cast<float>(std::min(chain.mixes[slot], 1.0));
    const std::array<float, 3> looked = sample_lut(*lut, c);
    for (std::size_t ch = 0; ch < 3; ++ch) {
      const float in = std::clamp(c[ch], 0.0F, 1.0F);
      c[ch] = in + ((std::clamp(looked[ch], 0.0F, 1.0F) - in) * mix);
    }
  }
  return c;
}

CubeLut compose_luts(std::span<const CubeLut* const> luts, std::span<const double> mixes, int size) {
  CubeLut out;
  out.size = size;
  out.title = "composed stack";
  const auto points = static_cast<std::size_t>(size);
  out.rgb.resize(points * points * points * 3);
  const float step = 1.0F / static_cast<float>(size - 1);
  std::size_t i = 0;
  for (int b = 0; b < size; ++b) {
    for (int g = 0; g < size; ++g) {
      for (int r = 0; r < size; ++r) {
        std::array<float, 3> c{static_cast<float>(r) * step, static_cast<float>(g) * step,
                               static_cast<float>(b) * step};
        c = sample_chain(LookChain{.luts = luts, .mixes = mixes}, c);
        for (const float v : c) out.rgb[i++] = std::clamp(v, 0.0F, 1.0F);
      }
    }
  }
  return out;
}

// --- Writing and name ---

std::string write_cube(const CubeLut& lut) {
  std::string out;
  out.reserve(lut.rgb.size() * 9 + 64);
  out += std::format("TITLE \"{}\"\nLUT_3D_SIZE {}\n", lut.title, lut.size);
  for (std::size_t i = 0; i + 2 < lut.rgb.size(); i += 3)
    out += std::format("{:.6f} {:.6f} {:.6f}\n", lut.rgb[i], lut.rgb[i + 1], lut.rgb[i + 2]);
  return out;
}

bool look_is_pq(std::string_view name, std::string_view title) {
  // Whole words, split on anything that is neither a letter nor a digit: "ete_2020" is a dated SDR LUT,
  // "Resolve_ST2084_look" a PQ LUT.
  constexpr std::array<std::string_view, 7> kWords{"pq",   "hdr",    "hdr10",  "st2084",
                                                   "2084", "bt2020", "rec2020"};
  for (const std::string_view text : {name, title}) {
    const std::string lowered = core::ascii_lower(text);
    std::size_t at = 0;
    while (at < lowered.size()) {
      const auto alnum = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; };
      while (at < lowered.size() && !alnum(lowered[at])) ++at;
      std::size_t end = at;
      while (end < lowered.size() && alnum(lowered[end])) ++end;
      if (std::ranges::find(kWords, std::string_view(lowered).substr(at, end - at)) != kWords.end())
        return true;
      at = end;
    }
  }
  return false;
}

}  // namespace kirari::render
