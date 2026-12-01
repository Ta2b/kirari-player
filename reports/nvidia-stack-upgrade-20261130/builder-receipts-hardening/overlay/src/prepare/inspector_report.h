// Validation syntaxique bornée du rapport détaillé de trtexec, sans dépendance JSON supplémentaire.
#pragma once

#include <cstddef>
#include <string_view>

namespace kirari::prepare {
namespace detail {

class InspectorReport {
 public:
  explicit InspectorReport(std::string_view text) : rest_(text) {}

  bool complete() {
    if (!take('{')) return false;
    bool layers = false, io = false;
    do {
      std::string_view key;
      if (!string(&key) || !take(':')) return false;
      if (key == "Layers" || key == "I/O Tensors") {
        bool& seen = key == "Layers" ? layers : io;
        if (seen || !objects(key == "Layers" ? "LayerType" : "Name")) return false;
        seen = true;
      } else if (!value(1)) {
        return false;
      }
    } while (take(','));
    if (!take('}')) return false;
    space();
    return layers && io && rest_.empty();
  }

 private:
  static constexpr unsigned kMaxDepth = 64;
  std::string_view rest_;

  void space() {
    while (!rest_.empty() && std::string_view(" \t\r\n").find(rest_.front()) != std::string_view::npos)
      rest_.remove_prefix(1);
  }
  char front() const { return rest_.empty() ? '\0' : rest_.front(); }
  bool take(char c) {
    space();
    if (rest_.empty() || front() != c) return false;
    rest_.remove_prefix(1);
    return true;
  }
  bool literal(std::string_view word) {
    if (!rest_.starts_with(word)) return false;
    rest_.remove_prefix(word.size());
    return true;
  }
  bool string(std::string_view* raw = nullptr) {
    if (!take('"')) return false;
    const std::string_view start = rest_;
    while (!rest_.empty()) {
      const char c = front();
      rest_.remove_prefix(1);
      if (c == '"') {
        if (raw) *raw = start.substr(0, start.size() - rest_.size() - 1);
        return true;
      }
      if (static_cast<unsigned char>(c) < 0x20) return false;
      if (c != '\\') continue;
      if (rest_.empty()) return false;
      const char escaped = front();
      rest_.remove_prefix(1);
      if (std::string_view("\"\\/bfnrt").find(escaped) != std::string_view::npos) continue;
      if (escaped != 'u' || rest_.size() < 4) return false;
      for (char digit : rest_.substr(0, 4))
        if (std::string_view("0123456789abcdefABCDEF").find(digit) == std::string_view::npos) return false;
      rest_.remove_prefix(4);
    }
    return false;
  }
  static bool digit(char c) { return c >= '0' && c <= '9'; }
  bool digits() {
    if (!digit(front())) return false;
    do {
      rest_.remove_prefix(1);
    } while (digit(front()));
    return true;
  }
  bool number() {
    if (front() == '-') rest_.remove_prefix(1);
    if (front() == '0')
      rest_.remove_prefix(1);
    else if (!digits())
      return false;
    if (front() == '.') {
      rest_.remove_prefix(1);
      if (!digits()) return false;
    }
    if (front() == 'e' || front() == 'E') {
      rest_.remove_prefix(1);
      if (front() == '+' || front() == '-') rest_.remove_prefix(1);
      if (!digits()) return false;
    }
    return true;
  }
  bool object(unsigned depth, std::string_view required = {}) {
    if (!take('{')) return false;
    if (take('}')) return required.empty();
    bool seen = false;
    do {
      std::string_view key;
      if (!string(&key) || !take(':')) return false;
      if (!required.empty() && key == required) {
        std::string_view text;
        if (seen || !string(&text) || text.empty()) return false;
        seen = true;
      } else if (!value(depth)) {
        return false;
      }
    } while (take(','));
    return take('}') && (required.empty() || seen);
  }
  bool array(unsigned depth) {
    if (!take('[')) return false;
    if (take(']')) return true;
    do {
      if (!value(depth)) return false;
    } while (take(','));
    return take(']');
  }
  bool objects(std::string_view required) {
    if (!take('[')) return false;
    // Les deux listes de niveau racine ont au moins un objet chacune.
    do {
      if (!object(2, required)) return false;
    } while (take(','));
    return take(']');
  }
  bool value(unsigned depth) {
    if (depth > kMaxDepth) return false;
    space();
    switch (front()) {
      case '{':
        return object(depth + 1);
      case '[':
        return array(depth + 1);
      case '"':
        return string();
      case 't':
        return literal("true");
      case 'f':
        return literal("false");
      case 'n':
        return literal("null");
      default:
        return number();
    }
  }
};

}  // namespace detail

inline bool complete_inspector_report(std::string_view text) {
  return detail::InspectorReport(text).complete();
}

}  // namespace kirari::prepare
