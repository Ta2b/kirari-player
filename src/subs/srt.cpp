// Lecture des fichiers SRT et en-tête ASS des pistes texte (srt.h). Le découpage suit le démultiplexeur
// SRT de FFmpeg (libavformat/srtdec.c), celui de mpv : les horodatages délimitent les cues.
#include "subs/srt.h"

#include <format>
#include <optional>
#include <span>

#include "core/text.h"

namespace kirari::subs {
namespace {

// --- Lignes ---

std::unexpected<Refusal> refuse_line(std::size_t line, std::string_view what, std::string_view text) {
  // La ligne fautive peut faire des mégaoctets (fichier piégé) : 80 octets suffisent à la reconnaître, coupés
  // sur un début de caractère UTF-8.
  constexpr std::size_t kQuoted = 80;
  if (text.size() > kQuoted) {
    std::size_t cut = kQuoted;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0U) == 0x80U) --cut;
    text = text.substr(0, cut);
  }
  return std::unexpected(
      Refusal{RefusalCode::SubtitleFormat, std::format("SRT, ligne {} : {} « {} »", line, what, text)});
}

bool is_space(char c) {
  return c == ' ' || c == '\t';
}
bool is_digit(char c) {
  return c >= '0' && c <= '9';
}

bool is_blank(std::string_view line) {
  return core::trim(line).empty();
}

bool is_index(std::string_view line) {
  line = core::trim(line);
  if (line.empty()) return false;
  for (const char c : line) {
    if (!is_digit(c)) return false;
  }
  return true;
}

// Lignes sans leur fin : '\n', "\r\n" ou '\r' seul (vieux Mac, certains éditeurs ; C17-03).
std::vector<std::string_view> split_lines(std::string_view text) {
  std::vector<std::string_view> lines;
  while (!text.empty()) {
    const std::size_t end = text.find_first_of("\r\n");
    lines.push_back(text.substr(0, end));
    if (end == std::string_view::npos) break;
    const bool crlf = text[end] == '\r' && end + 1 < text.size() && text[end + 1] == '\n';
    text.remove_prefix(end + (crlf ? 2 : 1));
  }
  return lines;
}

// --- Horodatages ---

// Entre min_digits et max_digits chiffres décimaux, consommés en tête de s.
std::optional<int> take_number(std::string_view& s, std::size_t min_digits, std::size_t max_digits) {
  std::size_t count = 0;
  int value = 0;
  while (count < s.size() && count < max_digits && is_digit(s[count])) {
    value = value * 10 + (s[count] - '0');
    ++count;
  }
  if (count < min_digits) return std::nullopt;
  s.remove_prefix(count);
  return value;
}

bool take(std::string_view& s, std::string_view token) {
  if (!s.starts_with(token)) return false;
  s.remove_prefix(token.size());
  return true;
}

// « 01:02:03,456 » (ou « .456 ») en microsecondes.
std::optional<std::int64_t> take_timestamp(std::string_view& s) {
  const auto hours = take_number(s, 1, 2);
  if (!hours || !take(s, ":")) return std::nullopt;
  const auto minutes = take_number(s, 2, 2);
  if (!minutes || !take(s, ":")) return std::nullopt;
  const auto seconds = take_number(s, 2, 2);
  if (!seconds || !(take(s, ",") || take(s, "."))) return std::nullopt;
  const auto millis = take_number(s, 1, 3);  // un entier de millisecondes, comme sscanf dans FFmpeg
  if (!millis || *hours > kSrtMaxHours || *minutes > 59 || *seconds > 59) return std::nullopt;
  const std::int64_t total_seconds = (std::int64_t{*hours} * 60 + *minutes) * 60 + *seconds;
  return total_seconds * 1'000'000 + std::int64_t{*millis} * 1000;
}

struct Timing {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
};

// « début --> fin », suivi éventuellement de coordonnées, ignorées.
std::optional<Timing> parse_timing(std::string_view line) {
  line = core::trim(line);
  const auto start = take_timestamp(line);
  if (!start) return std::nullopt;
  line = core::trim(line);
  if (!take(line, "-->")) return std::nullopt;
  line = core::trim(line);
  const auto end = take_timestamp(line);
  if (!end || !(line.empty() || is_space(line.front()))) return std::nullopt;
  return Timing{*start, *end};
}

// --- Début d'une cue ---

// Une ligne qui se donne pour un horodatage : un chiffre en tête et une flèche.
// Bien ou mal formée, elle ouvre une cue ; mal formée, elle est refusée.
bool looks_like_timing(std::string_view line) {
  line = core::trim(line);
  return !line.empty() && is_digit(line.front()) && line.find("-->") != std::string_view::npos;
}

// Une cue commence en i : son horodatage, ou son numéro juste avant.
bool starts_cue(std::span<const std::string_view> lines, std::size_t i) {
  return looks_like_timing(lines[i]) ||
         (is_index(lines[i]) && i + 1 < lines.size() && looks_like_timing(lines[i + 1]));
}

}  // namespace

// --- En-tête des pistes texte ---

namespace {

constexpr std::string_view kHeaderTop =
    "[Script Info]\n"
    "ScriptType: v4.00+\n"
    "PlayResX: 640\n"
    "PlayResY: 360\n"
    "ScaledBorderAndShadow: yes\n"
    "YCbCr Matrix: None\n"
    "\n"
    "[V4+ Styles]\n"
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
    "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n";
constexpr std::string_view kEvents =
    "\n"
    "[Events]\n"
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";

// Le style des sous-titres français de Crunchyroll (script cr_fr : Trebuchet MS 22 sur 360 lignes, gras,
// contour et ombre noirs de 1, marge basse de 25), avec Gandhi Sans élargie de 5 % à la place de Trebuchet
// MS, propriétaire. Le lecteur joint la police (app/play/session/subtitle_fonts.h) ; sans elle, libass prend
// sa police par défaut.
constexpr std::string_view kOutline =
    "Style: Default,Gandhi Sans,22,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
    "-1,0,0,0,105,100,0,0,1,1,1,2,2,2,25,1\n";
// Le bandeau : BorderStyle 3, une boîte de la couleur du contour (noir à 38 % de transparence), sa marge
// donnée par Outline, sans ombre.
constexpr std::string_view kBox =
    "Style: Default,Gandhi Sans,22,&H00FFFFFF,&H000000FF,&H60000000,&H00000000,"
    "-1,0,0,0,105,100,0,0,3,3,0,2,2,2,25,1\n";

}  // namespace

std::string_view text_track_header(TextLook look) {
  static const std::string outline = std::format("{}{}{}", kHeaderTop, kOutline, kEvents);
  static const std::string box = std::format("{}{}{}", kHeaderTop, kBox, kEvents);
  return look == TextLook::Box ? box : outline;
}

// --- Découpage du fichier ---

std::expected<std::vector<SrtCue>, Refusal> parse_srt(std::string_view file,
                                                      std::vector<std::string>* skipped) {
  if (file.starts_with("\xEF\xBB\xBF")) file.remove_prefix(3);
  const std::vector<std::string_view> lines = split_lines(file);

  // Le texte d'une cue court jusqu'à la cue suivante, même sans ligne vide avant son numéro ; ses
  // lignes vides sont écartées.
  std::vector<SrtCue> cues;
  std::vector<std::string> skipped_lines;
  std::size_t i = 0;
  while (i < lines.size()) {
    if (is_blank(lines[i])) {
      ++i;
      continue;
    }
    if (is_index(lines[i]) && starts_cue(lines, i)) ++i;  // numéro de cue, facultatif
    const auto timing = parse_timing(lines[i]);
    const char* fault = !timing                             ? "horodatage attendu"
                        : timing->end_us < timing->start_us ? "fin avant début"
                                                            : nullptr;
    if (fault != nullptr || !timing) {
      // Une ligne qui se donne pour un horodatage et n'en est pas un perd sa cue, pas le fichier.
      // Un texte sans horodatage avant la première cue : ce n'est pas du SRT.
      if (!looks_like_timing(lines[i])) return refuse_line(i + 1, fault, lines[i]);
      skipped_lines.push_back(refuse_line(i + 1, fault, lines[i]).error().detail);
      for (++i; i < lines.size() && !starts_cue(lines, i); ++i) {
      }
      continue;
    }
    ++i;

    std::string text;
    for (; i < lines.size() && !starts_cue(lines, i); ++i) {
      if (is_blank(lines[i])) continue;
      if (!text.empty()) text += '\n';
      text += lines[i];
    }
    cues.push_back({.start_us = timing->start_us, .end_us = timing->end_us, .text = std::move(text)});
  }
  // Rien de lisible et des cues fautives : le fichier est refusé, à la première.
  if (cues.empty() && !skipped_lines.empty())
    return std::unexpected(Refusal{RefusalCode::SubtitleFormat, skipped_lines.front()});
  if (skipped != nullptr) *skipped = std::move(skipped_lines);
  return cues;
}

}  // namespace kirari::subs
