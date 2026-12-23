// The cleaned log (log_redact.h): home directory replaced by "~", secrets hidden, absolute paths reduced to
// their file name, control characters escaped.
#include "core/log_redact.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <spdlog/details/log_msg.h>
#include <spdlog/sinks/sink.h>

#include "core/text.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "core/utf8_path.h"
#endif

namespace kirari {
namespace {

// --- Home folder ---

struct Home {
  std::mutex mutex;
  std::vector<std::string> forms;   // under mutex: the directory under each separator, and its short form
  std::vector<std::string> mounts;  // under mutex: "/run/media/<name>/", "/media/<name>/"
};

Home& home() {
  static Home state;
  return state;
}

// On Windows, paths are case-insensitive: "c:\users\jean" is the same directory.
constexpr bool kFoldCase =
#ifdef _WIN32
    true;
#else
    false;
#endif

char fold(char c) {
  return kFoldCase ? core::ascii_lower(c) : c;
}

bool same_at(std::string_view text, std::size_t at, std::string_view form) {
  if (at + form.size() > text.size()) return false;
  for (std::size_t i = 0; i < form.size(); ++i)
    if (fold(text[at + i]) != fold(form[i])) return false;
  return true;
}

// A directory name that continues after the form ("/home/al" in "/home/alice"): not a boundary.
bool name_char(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
         c == '-' || c == '~' || static_cast<unsigned char>(c) >= 0x80;
}

// The form ends at a component boundary: separator, end, space, punctuation. A dot is one only if it is not
// followed by a name character ("/home/jean." ends the sentence, "/home/jean.x" is another directory).
bool ends_component(std::string_view text, std::size_t after) {
  if (after == text.size()) return true;
  if (text[after] == '.') return after + 1 == text.size() || !name_char(text[after + 1]);
  return !name_char(text[after]);
}

// Replaces form with to where it ends at a component boundary.
void replace_all(std::string& text, std::string_view form, std::string_view to) {
  std::size_t at = 0;
  while (at + form.size() <= text.size()) {
    const std::size_t after = at + form.size();
    if (same_at(text, at, form) && ends_component(text, after)) {
      text.replace(at, form.size(), to);
      at += to.size();
    } else {
      ++at;
    }
  }
}

std::string user_of(std::string_view dir) {
  const std::size_t cut = dir.find_last_of("/\\");
  return std::string(cut == std::string_view::npos ? dir : dir.substr(cut + 1));
}

#ifdef _WIN32
// The 8.3 short form of the directory ("C:\Users\JEAN-P~1"), which GetTempPathW and others return.
std::string short_form(const std::string& dir) {
  const std::filesystem::path path = core::path_from_utf8(dir);
  const DWORD size = GetShortPathNameW(path.c_str(), nullptr, 0);
  if (size == 0) return {};
  std::wstring out(size, L'\0');
  const DWORD written = GetShortPathNameW(path.c_str(), out.data(), size);
  if (written == 0 || written >= size) return {};
  out.resize(written);
  return core::to_utf8(std::filesystem::path(out));
}
#endif

// --- Secrets ---

// The value after a secret's marker, up to a space, a quote, '&' or the end, becomes "<hidden>". "code=" is
// only an OAuth code after '?' or '&' (a URL): "exit code=1" stays readable.
void hide_secrets(std::string& text) {
  constexpr std::string_view kMarkers[] = {
      "access_token=", "refresh_token=", "client_secret=", "bearer ", "?code=", "&code="};
  constexpr std::string_view kHidden = "<hidden>";
  constexpr std::string_view kValueEnd = " \t\r\n\"'&,;)]}";
  const std::string lower = core::ascii_lower(text);
  std::string out;
  out.reserve(text.size());
  std::size_t copied = 0;
  for (std::size_t at = 0; at < lower.size(); ++at) {
    for (const std::string_view marker : kMarkers) {
      if (lower.compare(at, marker.size(), marker) != 0) continue;
      const std::size_t value = at + marker.size();
      std::size_t end = text.find_first_of(kValueEnd, value);
      if (end == std::string::npos) end = text.size();
      if (end == value) break;
      out.append(text, copied, value - copied).append(kHidden);
      copied = end;
      at = end - 1;
      break;
    }
  }
  if (copied == 0) return;
  out.append(text, copied);
  text = std::move(out);
}

// --- Path recognition ---

bool is_separator(char c) {
  return c == '/' || c == '\\';
}

// The control characters of a log line, except tab.
bool is_control(char c) {
  const auto byte = static_cast<unsigned char>(c);
  return (byte < 0x20 && c != '\t') || byte == 0x7F;
}

bool is_digit(char c) {
  return c >= '0' && c <= '9';
}

bool is_letter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

// What can precede a path: the start, a blank, an opening or joining punctuation, or a non-ASCII character
// (arrow, non-breaking space: its bytes are 0x80 and above). A deliberately broad list: an unrecognized path
// goes out in clear, with the user name, in a public issue.
bool opens_path(char before) {
  if (static_cast<unsigned char>(before) >= 0x80) return true;
  // A closing bracket too: "[ffmpeg]/mnt/Anime/a.mkv" is a path glued to a log tag.
  constexpr std::string_view kOpeners = " \t\n\"'([{)]}=:,;<>|@`*#!";
  return kOpeners.find(before) != std::string_view::npos;
}

// The bare home directory ("/home/name", "C:\\Users\\name", with no file after): reduced to "…/name" it would
// leave the user name; it becomes "~".
bool is_home_folder(std::string_view path) {
  std::string_view rest = path;
  if (rest.size() > 2 && rest[1] == ':') rest.remove_prefix(2);
  for (const std::string_view prefix : {"/home/", "/Users/", "/users/", "\\Users\\"}) {
    if (rest.starts_with(prefix)) {
      const std::string_view name = rest.substr(prefix.size());
      return !name.empty() && name.find_first_of("/\\") == std::string_view::npos;
    }
  }
  return false;
}

// The start of an absolute path at text[at]: "X:\", "X:/", "\\" (network), "//host" (network written with
// slashes, or after "smb:"), "\??\" (NT prefix), "\Users\" or "Users\" (without a drive), "/" followed by a
// name, "~/". "https://host" stays a URL: only the "smb:" scheme is a network path.
bool path_starts(std::string_view text, std::size_t at) {
  const char c = text[at];
  const char next = at + 1 < text.size() ? text[at + 1] : '\0';
  const std::string_view rest = text.substr(at);
  if (c == '/' && next == '/') {
    if (at + 2 >= text.size() || !name_char(text[at + 2])) return false;
    return at == 0 || text[at - 1] != ':' || (at >= 4 && core::ascii_lower(text.substr(at - 4, 4)) == "smb:");
  }
  if (c == '/') return next != '\0' && next != ' ' && next != '\n';
  if (c == '\\') return next == '\\' || rest.starts_with("\\??\\") || rest.starts_with("\\Users\\");
  if (c == '~') return is_separator(next);
  if (c == 'U' && rest.starts_with("Users\\")) return true;
  if (is_letter(c)) return next == ':' && at + 2 < text.size() && is_separator(text[at + 2]);
  return false;
}

// "10 /s": a rate, not a path, whatever separator comes later on the line ("10 /s, ratio 16/9").
bool is_rate(std::string_view text, std::size_t at) {
  if (at < 2 || text[at - 1] != ' ' || !is_digit(text[at - 2]) || !text.substr(at).starts_with("/s"))
    return false;
  return at + 2 == text.size() || !(name_char(text[at + 2]) || is_separator(text[at + 2]));
}

// Whether the file name has ended in text[from, to): an extension (".mkv", two to four letters or digits),
// then what cannot continue it.
bool name_ended(std::string_view text, std::size_t from, std::size_t to) {
  for (std::size_t dot = text.find('.', from); dot < to; dot = text.find('.', dot + 1)) {
    std::size_t after = dot + 1;
    std::size_t letters = 0;
    for (; after < to && (is_digit(text[after]) || is_letter(text[after])); ++after)
      if (is_letter(text[after])) ++letters;
    const std::size_t length = after - dot - 1;
    if (letters > 0 && length >= 2 && length <= 4 && after < to && !name_char(text[after])) return true;
  }
  return false;
}

// Whether text[at] separates two directories of the path whose last component starts at name. "24000/1001"
// and "3/4" are fractions, but only once the file name has ended: in "Season 1/01.mkv", the digits are names,
// and a fraction there would leave the directory in clear. "\" never writes a fraction.
bool separates(std::string_view text, std::size_t name, std::size_t at) {
  if (text[at] == '\\') return true;
  if (text[at] != '/') return false;
  const bool digits = at > name && at + 1 < text.size() && is_digit(text[at - 1]) && is_digit(text[at + 1]);
  return !digits || !name_ended(text, name, at);
}

// A directory separator in text[from, …) before the end of the line, a URL or the start of another path: the
// punctuation before it belongs to a directory name ("Re: Zero/", "Kaguya-sama, Love Is War/"). name: the
// start of the component that from continues. A separator inside a comment in parentheses ("(h264/aac)") is
// not one.
bool separator_follows(std::string_view text, std::size_t name, std::size_t from) {
  for (std::size_t i = from; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '\n') return false;
    if (text.substr(i).starts_with("://")) return false;
    if (c == '(' && i > 0 && text[i - 1] == ' ') {
      const std::size_t close = text.find_first_of(")\n", i);
      if (close != std::string_view::npos && text[close] == ')') i = close;
      continue;
    }
    if (c == ' ' && i + 1 < text.size() && path_starts(text, i + 1)) return false;
    if (separates(text, name, i)) return true;
  }
  return false;
}

// Whether the path ends at text[end], a character that a directory name can hold too: a log separator (",",
// ":", "·", ";"), a quote, the parenthesis that closes the one the path comes out of, or a comment in
// parentheses. A directory left after it would go out in clear in a public report: it only ends the path when
// no directory separator follows on the line. opener: the character before the path; name: the start of its
// last component.
bool ends_path(std::string_view text, char opener, std::size_t name, std::size_t end) {
  const char c = text[end];
  // A closing quote is followed by a blank or punctuation; "Journey's End/" goes on with a name.
  if ((c == '\'' || c == '"') && c == opener && (end + 1 == text.size() || !name_char(text[end + 1])))
    return true;
  const std::string_view rest = text.substr(end);
  // " (": "ep.mkv (24000/1001 fps)", not "Anime (2020)/ep.mkv" nor "Perso (old) of Marie\Anime\ep.mkv". A
  // separator inside the parenthesis ("(h264/aac)") does not count (separator_follows).
  constexpr std::array<std::string_view, 6> kSeparators{", ", ": ", " : ", " · ", "; ", " ("};
  const bool separator =
      std::ranges::any_of(kSeparators, [&](std::string_view mark) { return rest.starts_with(mark); });
  // A double quote also closes a text that the path does not open.
  const bool closes = c == '"' || (c == opener && c == '\'') || (c == ')' && opener == '(');
  return (separator || closes) && !separator_follows(text, name, end + 1);
}

struct PathSpan {
  std::size_t end = 0;         // after its last character
  std::size_t name = 0;        // the start of its file name
  std::size_t separators = 0;  // its directory separators
};

// The path that starts at text[at]: a directory name can contain spaces ("Données SSD") and punctuation
// ("Re: Zero", "Oshi no Ko (2023)", ends_path). The span also ends at an end of line or another path.
PathSpan path_span(std::string_view text, std::size_t at) {
  const char opener = at == 0 ? '\0' : text[at - 1];
  PathSpan span{.end = at, .name = at};
  for (std::size_t& end = span.end; end < text.size(); ++end) {
    if (text[end] == '\n' || ends_path(text, opener, span.name, end)) break;
    if (text[end] == ' ' && end + 1 < text.size() && path_starts(text, end + 1)) break;
    if (separates(text, span.name, end)) {
      span.name = end + 1;
      ++span.separators;
    }
  }
  return span;
}

// System directories, which carry no user data (the home directory is already replaced before): support wants
// to see them in full (which Vulkan ICD, which libcuda, Flatpak or system). The sandboxes' own trees too:
// Flatpak's runtime (/app, /run/host), NixOS's store, Snap's. Not /opt/, where a user may keep a media folder
// ("/opt/Anime Archive/").
bool is_system_path(std::string_view path) {
  for (const std::string_view prefix : {"/usr/", "/lib/", "/lib64/", "/etc/", "/dev/", "/sys/", "/proc/"})
    if (path.starts_with(prefix)) return true;
  for (const std::string_view prefix : {"/app/", "/run/host/", "/nix/store/", "/snap/"})
    if (path.starts_with(prefix)) return true;
  if (path.size() > 3 && path[1] == ':' && is_separator(path[2])) {
    const std::string lower = core::ascii_lower(path.substr(3, 20));
    for (const std::string_view prefix : {"windows\\", "windows/", "program files"})
      if (lower.starts_with(prefix)) return true;
  }
  return false;
}

// --- The cleaned sink ---

class RedactingSink final : public spdlog::sinks::sink {
 public:
  explicit RedactingSink(spdlog::sink_ptr inner) : inner_(std::move(inner)) {}

  void log(const spdlog::details::log_msg& msg) override {
    // As clean as the "Report a problem" report: the user attaches kirari.log when an error box tells them
    // to, without going through the button.
    const std::string text =
        reduce_log_paths(redact_log_text(std::string_view(msg.payload.data(), msg.payload.size())));
    spdlog::details::log_msg copy = msg;
    copy.payload = text;
    // A file name carries whatever it wants on Linux: a "\n" would write fake lines into the log attached to
    // a public report, an ESC sequence would scramble the terminal. Control characters are written "\xNN"; a
    // line that follows a "\n" is indented, so it can no longer pass for a log line (multi-line reports,
    // which are intended, stay readable).
    std::string clean;
    if (std::ranges::any_of(text, is_control)) {
      clean.reserve(text.size() + 8);
      for (const char c : text) {
        if (c == '\n')
          clean += "\n    ";
        else if (is_control(c))
          clean += std::format("\\x{:02X}", static_cast<unsigned char>(c));
        else
          clean += c;
      }
      copy.payload = clean;
    }
    inner_->log(copy);
  }
  void flush() override { inner_->flush(); }
  void set_pattern(const std::string& pattern) override { inner_->set_pattern(pattern); }
  void set_formatter(std::unique_ptr<spdlog::formatter> formatter) override {
    inner_->set_formatter(std::move(formatter));
  }

 private:
  spdlog::sink_ptr inner_;
};

}  // namespace

// --- Replacement and reduction ---

void set_log_home(std::string_view path) {
  std::string dir(path);
  while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
  std::vector<std::string> forms;
  std::vector<std::string> mounts;
  // "/" alone or a one-character directory: every path would be replaced.
  if (dir.size() > 3) {
    std::vector<std::string> bases{dir};
#ifdef _WIN32
    if (std::string brief = short_form(dir); !brief.empty() && brief != dir)
      bases.push_back(std::move(brief));
#endif
    for (const std::string& base : bases) {
      std::string slashes = base;
      std::ranges::replace(slashes, '\\', '/');
      std::string backslashes = base;
      std::ranges::replace(backslashes, '/', '\\');
      // The doubled backslashes of an escaped path ("C:\\Users\\jean").
      std::string doubled;
      for (const char c : backslashes) doubled.append(c == '\\' ? 2 : 1, c);
      forms.push_back(std::move(slashes));
      if (doubled != backslashes) forms.push_back(std::move(doubled));
      forms.push_back(std::move(backslashes));
    }
    // The user's mounted disks carry their name.
    if (const std::string user = user_of(dir); user.size() > 1)
      for (const std::string_view root : {"/run/media/", "/media/"})
        mounts.push_back(std::string(root) + user);
  }
  const std::scoped_lock lock(home().mutex);
  home().forms = std::move(forms);
  home().mounts = std::move(mounts);
}

std::string redact_log_text(std::string_view text) {
  std::string out(text);
  const std::scoped_lock lock(home().mutex);
  for (const std::string& form : home().forms) replace_all(out, form, "~");
  for (const std::string& mount : home().mounts)
    replace_all(out, mount, mount.substr(0, mount.find_last_of('/') + 1) + "<user>");
  // No call site logs a token today; this keeps a future "warn(url)" from publishing one in an issue.
  hide_secrets(out);
  return out;
}

std::string reduce_log_paths(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  std::size_t at = 0;
  while (at < text.size()) {
    const bool line_start = at == 0 || text[at - 1] == '\n';
    // "file:///home/name/a.mkv": the path starts after "file://".
    const bool after_scheme = at >= 7 && text.substr(at - 7, 7) == "file://";
    if (!(line_start || after_scheme || opens_path(text[at - 1])) || !path_starts(text, at) ||
        is_rate(text, at)) {
      out.push_back(text[at++]);
      continue;
    }
    const auto [end, name, separators] = path_span(text, at);
    if (is_system_path(text.substr(at, end - at))) {
      out.append(text.substr(at, end - at));
      at = end;
      continue;
    }
    // "/s", "/x": a single separator, not a directory.
    if (text[at] == '/' && separators < 2) {
      out.push_back(text[at++]);
      continue;
    }
    if (is_home_folder(text.substr(at, end - at))) {
      out += '~';
      at = end;
      continue;
    }
    out += "…/";
    out.append(text.substr(name, end - name));
    at = end;
  }
  return out;
}

spdlog::sink_ptr redacting_sink(spdlog::sink_ptr inner) {
  return std::make_shared<RedactingSink>(std::move(inner));
}

}  // namespace kirari
