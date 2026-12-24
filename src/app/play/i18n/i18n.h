// The interface's translation: the current language, tr() and tr_format() on English keys, the Translated
// type for what is displayed, and the French tables (i18n_fr_*.cpp).
#pragma once

#include <algorithm>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace kirari::app::play::i18n {

// Interface language. This module detects nothing and starts in English; the "Language" setting, which
// follows the system by default, is resolved by interface_language (system_language.h).
enum class Language { English, French };

Language language();
void set_language(Language language);
// The language's decimal separator: "2,5" in French, "2.5" in English.
char decimal_point();

// Setting code ("en", "fr"): an unknown code gives English.
Language language_from_code(std::string_view code);

// The interface text. The key is the English text (it is what is displayed in English); the French comes from
// the i18n_fr_*.cpp table. A key missing from the table is displayed as is; a test refuses any key used in
// src/app without a French entry.
const char* tr(const char* key);
// The same, for a key that is already a string_view of a literal (table labels).
std::string_view tr_view(std::string_view key);

// A real number that tr_format writes with the language's decimal separator: "2,5" in French, "2.5" in
// English, with the precision of the given format ({:.1f}).
struct LocalDecimal {
  double value = 0.0;
};

namespace detail {
template <typename T>
decltype(auto) localised(T&& value) {
  if constexpr (std::is_floating_point_v<std::remove_cvref_t<T>>) {
    return LocalDecimal{static_cast<double>(value)};
  } else {
    return std::forward<T>(value);
  }
}
}  // namespace detail

// A text with holes: the key is the English format, the French its own, same {} in the same order. Decimal
// numbers follow the language.
template <typename... Args>
std::string tr_format(const char* key, Args&&... args) {
  auto shown = std::tuple<decltype(detail::localised(std::forward<Args>(args)))...>(
      detail::localised(std::forward<Args>(args))...);
  return std::apply([&](auto&... each) { return std::vformat(tr(key), std::make_format_args(each...)); },
                    shown);
}

// A text shown on screen (brief message, preparation screen): it is only built by ui_tr or ui_tr_format,
// hence translated, or by Translated::data for what has no language (file, track or chapter name, number). A
// literal, a refusal detail or a hard-coded sentence do not pass.
class Translated {
 public:
  Translated() = default;
  // What has no language: shown as is. Never a sentence.
  static Translated data(std::string text) { return Translated(std::move(text)); }
  const std::string& str() const { return text_; }
  bool empty() const { return text_.empty(); }
  Translated operator+(const Translated& next) const { return Translated(text_ + next.text_); }

 private:
  explicit Translated(std::string text) : text_(std::move(text)) {}
  friend Translated ui_tr(const char* key);
  template <typename... Args>
  friend Translated ui_tr_format(const char* key, Args&&... args);
  std::string text_;
};

// tr() and tr_format() for a shown text.
inline Translated ui_tr(const char* key) {
  return Translated(tr(key));
}
template <typename... Args>
Translated ui_tr_format(const char* key, Args&&... args) {
  return Translated(tr_format(key, args...));
}

// The French tables: (English key, French text), all gathered by the lookup.
struct Entry {
  std::string_view english;
  std::string_view french;
};
std::span<const Entry> french_entries();

}  // namespace kirari::app::play::i18n

template <>
struct std::formatter<kirari::app::play::i18n::LocalDecimal> {
  constexpr auto parse(std::format_parse_context& context) {
    auto it = context.begin();
    while (it != context.end() && *it != '}') spec_.push_back(*it++);
    return it;
  }
  auto format(const kirari::app::play::i18n::LocalDecimal& number, std::format_context& context) const {
    std::string text = std::vformat("{:" + spec_ + "}", std::make_format_args(number.value));
    std::ranges::replace(text, '.', kirari::app::play::i18n::decimal_point());
    return std::ranges::copy(text, context.out()).out;
  }

 private:
  std::string spec_;
};
