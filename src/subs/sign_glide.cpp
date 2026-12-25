// The signs that follow the interpolated picture; the contract is in sign_glide.h.
#include "subs/sign_glide.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <map>
#include <tuple>
#include <utility>

#include <ass/ass.h>

namespace kirari::subs {
namespace {

using Kind = SignShape::Value::Kind;

// Beyond, reading the lines at each output frame would cost more than the motion is worth.
constexpr std::size_t kMaxSignBytes = std::size_t{256} << 10;

// --- Reading a line ---

constexpr bool digit(char c) {
  return c >= '0' && c <= '9';
}

std::size_t number_length(std::string_view s) {
  std::size_t i = !s.empty() && s[0] == '-' ? 1 : 0;
  const std::size_t first = i;
  while (i < s.size() && digit(s[i])) ++i;
  std::size_t digits = i - first;
  if (i < s.size() && s[i] == '.') {
    const std::size_t point = i++;
    while (i < s.size() && digit(s[i])) ++i;
    digits += i - point - 1;
  }
  return digits > 0 ? i : 0;
}

std::optional<double> number(std::string_view s) {
  double value = 0.0;
  const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
  if (error != std::errc{} || end != s.data() + s.size()) return std::nullopt;
  return value;
}

struct Tag {
  std::string_view name;
  Kind kind;
};
// The longest names first: \fscx is not \fs, nor \frz \fr.
constexpr std::array kMoving = std::to_array<Tag>({
    {"iclip", Kind::Outline}, {"clip", Kind::Outline}, {"alpha", Kind::Color},  {"xbord", Kind::Number},
    {"ybord", Kind::Number},  {"xshad", Kind::Number}, {"yshad", Kind::Number}, {"bord", Kind::Number},
    {"shad", Kind::Number},   {"blur", Kind::Number},  {"fscx", Kind::Number},  {"fscy", Kind::Number},
    {"pos", Kind::Number},    {"org", Kind::Number},   {"pbo", Kind::Number},   {"frx", Kind::Angle},
    {"fry", Kind::Angle},     {"frz", Kind::Angle},    {"fax", Kind::Number},   {"fay", Kind::Number},
    {"fsp", Kind::Number},    {"1c", Kind::Color},     {"2c", Kind::Color},     {"3c", Kind::Color},
    {"4c", Kind::Color},      {"1a", Kind::Color},     {"2a", Kind::Color},     {"3a", Kind::Color},
    {"4a", Kind::Color},      {"fr", Kind::Angle},     {"fs", Kind::Number},    {"be", Kind::Number},
    {"c", Kind::Color},
});
// They move the line by its own clock, counted from its start.
constexpr std::array<std::string_view, 5> kAnimated{"t(", "move", "fad", "k", "K"};

class Reader {
 public:
  explicit Reader(std::string_view text) : text_(text) { shape_.frame.reserve(text.size()); }

  std::optional<SignShape> read() {
    while (at_ < text_.size()) {
      const std::size_t open = std::min(text_.find('{', at_), text_.size());
      words(text_.substr(at_, open - at_));
      at_ = open;
      if (open == text_.size()) break;
      const std::size_t close = text_.find('}', open);
      if (close == std::string_view::npos || !tags(text_.substr(open, close + 1 - open))) return std::nullopt;
      at_ = close + 1;
    }
    if (!placed_) return std::nullopt;
    return std::move(shape_);
  }

 private:
  void keep(std::string_view text) { shape_.frame += text; }
  void value(Kind kind, std::string_view text) {
    shape_.frame += kValueMark;
    shape_.values.push_back({.kind = kind, .text = text});
  }

  // The text shown must stay the same; a drawing (\p1) gives its coordinates.
  void words(std::string_view text) { drawing_ ? numbers(text, Kind::Number) : keep(text); }

  void numbers(std::string_view text, Kind kind) {
    for (std::size_t i = 0; i < text.size();) {
      if (const std::size_t length = number_length(text.substr(i)); length > 0) {
        value(kind, text.substr(i, length));
        i += length;
      } else {
        keep(text.substr(i++, 1));
      }
    }
  }

  // An override block, braces included.
  bool tags(std::string_view block) {
    std::size_t i = 0;
    while (i < block.size()) {
      const std::size_t slash = std::min(block.find('\\', i), block.size());
      keep(block.substr(i, slash - i));
      if (slash == block.size()) break;
      std::size_t end = std::min(block.find('\\', slash + 1), block.size() - 1);
      if (const std::size_t paren = block.find('(', slash); paren < end) {
        const std::size_t close = block.find(')', paren);
        if (close == std::string_view::npos) return false;
        end = close + 1;
      }
      if (!tag(block.substr(slash + 1, end - slash - 1))) return false;
      i = end;
    }
    return true;
  }

  bool tag(std::string_view tag) {
    keep("\\");
    for (const Tag& moving : kMoving) {
      if (!tag.starts_with(moving.name)) continue;
      const std::string_view argument = tag.substr(moving.name.size());
      keep(moving.name);
      if (moving.name == "pos") placed_ = true;
      if (moving.kind == Kind::Color) return color(argument);
      if (moving.kind == Kind::Outline) return clip(argument);
      if (argument.contains('+')) return false;  // relative to the size before it
      numbers(argument, moving.kind);
      return true;
    }
    if (std::ranges::any_of(kAnimated, [&](std::string_view name) { return tag.starts_with(name); }))
      return false;
    if (tag.size() >= 2 && tag[0] == 'p' && digit(tag[1])) drawing_ = tag[1] != '0';
    keep(tag);
    return true;
  }

  bool color(std::string_view argument) {
    value(Kind::Color, argument);
    return true;
  }

  bool clip(std::string_view argument) {
    if (argument.size() < 2) return false;
    if (argument.contains('m')) {
      value(Kind::Outline, argument);
    } else {
      numbers(argument, Kind::Whole);
    }
    return true;
  }

  std::string_view text_;
  std::size_t at_ = 0;
  bool placed_ = false;
  bool drawing_ = false;
  SignShape shape_;
};

// --- On the way between two lines ---

std::optional<std::uint32_t> color_value(std::string_view text) {
  while (!text.empty() && (text.front() == '&' || text.front() == 'H' || text.front() == 'h'))
    text.remove_prefix(1);
  while (!text.empty() && (text.back() == '&' || text.back() == ' ')) text.remove_suffix(1);
  std::uint32_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
  if (text.empty() || error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
  return value;
}

std::string color_between(std::uint32_t from, std::uint32_t to, double at) {
  std::uint32_t out = 0;
  for (unsigned shift = 0; shift < 32; shift += 8) {
    const double a = (from >> shift) & 0xFFU;
    const double b = (to >> shift) & 0xFFU;
    out |= static_cast<std::uint32_t>(std::lround(std::lerp(a, b, at))) << shift;
  }
  return std::format("&H{:X}&", out);
}

// The numbers of two outlines drawn with the same commands; a mask redrawn with other points takes the
// nearest of the two.
std::string outline_between(std::string_view from, std::string_view to, double at) {
  std::string out;
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < from.size() && j < to.size()) {
    const std::size_t a = number_length(from.substr(i));
    const std::size_t b = number_length(to.substr(j));
    if (a > 0 && b > 0) {
      const auto x = number(from.substr(i, a));
      const auto y = number(to.substr(j, b));
      if (!x || !y) break;
      out += *x == *y ? std::string(from.substr(i, a)) : std::format("{:.3f}", std::lerp(*x, *y, at));
      i += a;
      j += b;
    } else if (a == 0 && b == 0 && from[i] == to[j]) {
      out += from[i++];
      ++j;
    } else {
      break;
    }
  }
  if (i == from.size() && j == to.size()) return out;
  return std::string(at < 0.5 ? from : to);
}

std::optional<std::string> value_between(const SignShape::Value& from, const SignShape::Value& to,
                                         double at) {
  if (from.kind != to.kind) return std::nullopt;
  if (from.text == to.text) return std::string(from.text);
  if (from.kind == Kind::Outline) return outline_between(from.text, to.text, at);
  if (from.kind == Kind::Color) {
    const auto a = color_value(from.text);
    const auto b = color_value(to.text);
    if (!a || !b) return std::nullopt;
    return color_between(*a, *b, at);
  }
  const auto a = number(from.text);
  const auto b = number(to.text);
  if (!a || !b) return std::nullopt;
  if (from.kind == Kind::Angle)  // by the short way: 359° to 1° turns by 2°
    return std::format("{:.3f}", *a + std::remainder(*b - *a, 360.0) * at);
  const double value = std::lerp(*a, *b, at);
  return from.kind == Kind::Whole ? std::format("{}", std::lround(value)) : std::format("{:.3f}", value);
}

}  // namespace

std::optional<SignShape> sign_shape(std::string_view text) {
  return Reader(text).read();
}

std::optional<std::string> sign_between(const SignShape& from, const SignShape& to, double at) {
  if (from.frame != to.frame || from.values.size() != to.values.size()) return std::nullopt;
  std::string out;
  out.reserve(from.frame.size() + from.values.size() * 8);
  std::size_t next = 0;
  for (const char c : from.frame) {
    if (c != kValueMark) {
      out += c;
      continue;
    }
    if (next == from.values.size()) return std::nullopt;  // the mark itself in the text
    const auto value = value_between(from.values[next], to.values[next], at);
    if (!value) return std::nullopt;
    out += *value;
    ++next;
  }
  return out;
}

// --- On the track ---

namespace {

bool shown_at(const ASS_Event& event, long long ms) {
  return event.Start <= ms && ms < event.Start + event.Duration;
}

// The Effect column that moves a line by its own clock; any other content is a name from an editor.
bool scrolls(const ASS_Event& event) {
  const std::string_view effect(event.Effect != nullptr ? event.Effect : "");
  return effect.starts_with("Banner;") || effect.starts_with("Scroll ");
}

// The lines of one sign: same layer, style, margins and frame. Several at once (a border and its text, the
// strips of a gradient) go by the order of the script.
struct Sign {
  std::vector<std::pair<int, SignShape>> from;
  std::vector<std::pair<int, SignShape>> to;
  std::vector<int> passed;  // shown at now_ms, at neither end
};

}  // namespace

SignGlide::SignGlide(ass_track& track, long long from_ms, long long to_ms, double at, long long now_ms)
    : track_(track) {
  if (to_ms <= from_ms) return;
  using Key = std::tuple<int, int, int, int, int, std::string>;
  std::map<Key, Sign> signs;
  std::size_t bytes = 0;
  for (int i = 0; i < track.n_events; ++i) {
    const ASS_Event& event = track.events[i];
    const bool from = shown_at(event, from_ms);
    const bool to = shown_at(event, to_ms);
    if (from == to && (from || !shown_at(event, now_ms))) continue;
    if (event.Text == nullptr || scrolls(event)) continue;
    const std::string_view text(event.Text);
    bytes += text.size();
    if (bytes > kMaxSignBytes) return;
    auto shape = sign_shape(text);
    if (!shape) continue;
    Sign& sign = signs[{event.Layer, event.Style, event.MarginL, event.MarginR, event.MarginV, shape->frame}];
    if (from) {
      sign.from.emplace_back(i, std::move(*shape));
    } else if (to) {
      sign.to.emplace_back(i, std::move(*shape));
    } else {
      sign.passed.push_back(i);
    }
  }
  std::vector<std::pair<int, std::string>> moved;
  std::vector<int> hidden;
  for (const auto& [key, sign] : signs) {
    if (sign.from.empty() || sign.from.size() != sign.to.size()) continue;
    std::vector<std::pair<int, std::string>> lines;
    for (std::size_t k = 0; k < sign.from.size(); ++k) {
      if (auto line = sign_between(sign.from[k].second, sign.to[k].second, at))
        lines.emplace_back(sign.from[k].first, std::move(*line));
    }
    if (lines.size() != sign.from.size()) continue;
    std::ranges::move(lines, std::back_inserter(moved));
    for (const auto& [event, shape] : sign.to) hidden.push_back(event);
    std::ranges::copy(sign.passed, std::back_inserter(hidden));
  }
  texts_.reserve(moved.size());  // the events point into them
  for (auto& [event, line] : moved) show(event, now_ms, &texts_.emplace_back(std::move(line)));
  for (const int event : hidden) hide(event, now_ms);
}

void SignGlide::show(int event, long long now_ms, std::string* text) {
  ASS_Event& shown = track_.events[event];
  changed_.push_back({.event = event, .start = shown.Start, .duration = shown.Duration, .text = shown.Text});
  shown.Start = std::min(shown.Start, now_ms);
  shown.Duration = std::max(shown.Duration, now_ms + 1 - shown.Start);
  shown.Text = text->data();
}

void SignGlide::hide(int event, long long now_ms) {
  ASS_Event& hidden = track_.events[event];
  if (!shown_at(hidden, now_ms)) return;
  changed_.push_back(
      {.event = event, .start = hidden.Start, .duration = hidden.Duration, .text = hidden.Text});
  hidden.Duration = 0;
}

SignGlide::~SignGlide() {
  for (const Changed& before : changed_) {
    ASS_Event& event = track_.events[before.event];
    event.Start = before.start;
    event.Duration = before.duration;
    event.Text = before.text;
  }
}

}  // namespace kirari::subs
