#include "app/play/i18n/i18n.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/visible_error.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/precision.h"
#include "chain/plan/temporal_fix.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<std::filesystem::path> interface_sources() {
  std::vector<std::filesystem::path> files;
  // The chain (src/chain) also displays texts: its literals count like the player's.
  for (const char* root : {KIRARI_APP_SOURCE_DIR, KIRARI_CHAIN_SOURCE_DIR}) {
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
      const auto extension = entry.path().extension();
      if (entry.is_regular_file() && (extension == ".cpp" || extension == ".h"))
        files.push_back(entry.path());
    }
  }
  std::ranges::sort(files);
  return files;
}

// A C++ literal's text as it is displayed (simple escapes: \" \\ \n).
std::string unescape(std::string_view text) {
  std::string out;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '\\' && i + 1 < text.size()) {
      ++i;
      out += text[i] == 'n' ? '\n' : text[i];
    } else {
      out += text[i];
    }
  }
  return out;
}

// The code without its comments (// and /* */), string and character literals kept whole, a "//" inside a
// literal ("https://") included. A text that only a comment quotes does not count as used.
std::string without_comments(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
      while (i < text.size() && text[i] != '\n') ++i;
      if (i < text.size()) out += '\n';
    } else if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
      const std::size_t end = text.find("*/", i + 2);
      if (end == std::string_view::npos) break;
      out.append(static_cast<std::size_t>(std::ranges::count(text.substr(i, end - i), '\n')), '\n');
      i = end + 1;
    } else if (c == 'R' && i + 1 < text.size() && text[i + 1] == '"' &&
               (i == 0 || std::isalnum(static_cast<unsigned char>(text[i - 1])) == 0 || text[i - 1] == '8')) {
      // A raw literal R"delimiter( … )delimiter" holds no escape and may hold quotes.
      const std::size_t open = text.find('(', i + 2);
      if (open == std::string_view::npos) break;
      const std::string close = ")" + std::string(text.substr(i + 2, open - i - 2)) + "\"";
      const std::size_t end = text.find(close, open);
      if (end == std::string_view::npos) break;
      out.append(text.substr(i, end + close.size() - i));
      i = end + close.size() - 1;
    } else if (c == '"' ||
               (c == '\'' && (i == 0 || std::isalnum(static_cast<unsigned char>(text[i - 1])) == 0))) {
      // A quote after a digit or a letter is a digit separator (250'000), not a character literal.
      out += c;
      for (++i; i < text.size() && text[i] != c; ++i) {
        out += text[i];
        if (text[i] == '\\' && i + 1 < text.size()) out += text[++i];
      }
      if (i < text.size()) out += c;
    } else {
      out += c;
    }
  }
  return out;
}

int placeholders(std::string_view text) {
  return static_cast<int>(std::ranges::count(text, '{') - 2 * (text.find("{{") != std::string_view::npos));
}

// A format's placeholders with their specification, in order: "{:.0f}" against "{}" makes std::vformat throw
// at run time.
std::vector<std::string> format_specs(std::string_view text) {
  std::vector<std::string> specs;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '{' && i + 1 < text.size() && text[i + 1] == '{') {
      ++i;
    } else if (text[i] == '{') {
      const std::size_t close = text.find('}', i);
      if (close == std::string_view::npos) break;
      specs.emplace_back(text.substr(i, close - i + 1));
      i = close;
    }
  }
  return specs;
}

// The first character after the string or character literal that starts at `at`; `at` itself elsewhere.
std::size_t after_literal(std::string_view code, std::size_t at) {
  const char quote = code[at];
  const bool digits = quote == '\'' && at > 0 && std::isalnum(static_cast<unsigned char>(code[at - 1])) != 0;
  if ((quote != '"' && quote != '\'') || digits) return at;
  for (++at; at < code.size() && code[at] != quote; ++at)
    if (code[at] == '\\') ++at;
  return std::min(at + 1, code.size());
}

// The text up to the bracket that closes the one before `at`, cut at its own commas: a call's arguments.
std::vector<std::string> arguments_at(std::string_view code, std::size_t at) {
  std::vector<std::string> out(1);
  int depth = 0;
  while (at < code.size()) {
    if (const std::size_t end = after_literal(code, at); end != at) {
      out.back() += code.substr(at, end - at);
      at = end;
      continue;
    }
    const char c = code[at++];
    if (c == '(' || c == '[' || c == '{') ++depth;
    if ((c == ')' || c == ']' || c == '}') && depth-- == 0) break;
    if (c == ',' && depth == 0)
      out.emplace_back();
    else
      out.back() += c;
  }
  return out;
}

// The strings of a piece of code as they are displayed, adjacent literals joined.
std::vector<std::string> strings_in(const std::string& code) {
  static const std::regex run(R"re(((?:"(?:\\.|[^"\\])*"\s*)+))re");
  static const std::regex piece(R"re("((?:\\.|[^"\\])*)")re");
  std::vector<std::string> out;
  for (std::sregex_iterator it(code.begin(), code.end(), run), end; it != end; ++it) {
    const std::string joined = (*it)[1].str();
    std::string text;
    for (std::sregex_iterator part(joined.begin(), joined.end(), piece), last; part != last; ++part)
      text += unescape((*part)[1].str());
    out.push_back(std::move(text));
  }
  return out;
}

struct Call {
  std::vector<std::string> keys;  // the literals of the first argument
  std::size_t values = 0;         // the number of arguments after it
};

// The calls whose name and opening parenthesis match, in a code without its comments.
std::vector<Call> calls_in(const std::string& code, const std::regex& name) {
  std::vector<Call> out;
  for (std::sregex_iterator it(code.begin(), code.end(), name), end; it != end; ++it) {
    const std::vector<std::string> arguments =
        arguments_at(code, static_cast<std::size_t>(it->position() + it->length()));
    out.push_back({.keys = strings_in(arguments.front()), .values = arguments.size() - 1});
  }
  return out;
}

}  // namespace

TEST_CASE("i18n: the French table has neither duplicate keys nor empty texts", "[i18n]") {
  std::set<std::string_view> seen;
  for (const i18n::Entry& entry : i18n::french_entries()) {
    CHECK_FALSE(entry.english.empty());
    CHECK_FALSE(entry.french.empty());
    CHECK(seen.insert(entry.english).second);
    CHECK(placeholders(entry.english) == placeholders(entry.french));
    CHECK(format_specs(entry.english) == format_specs(entry.french));
  }
}

TEST_CASE("i18n: English is the default language and French comes from the table", "[i18n]") {
  CHECK(i18n::language() == i18n::Language::English);
  CHECK(std::string_view(i18n::tr("Subtitles (j)")) == "Subtitles (j)");
  i18n::set_language(i18n::Language::French);
  CHECK(std::string_view(i18n::tr("Subtitles (j)")) == "Sous-titres (j)");
  CHECK(i18n::tr_format("Chapter {}/{}", 2, 5) == "Chapitre 2/5");
  CHECK(std::string_view(i18n::tr("not in the table")) == "not in the table");
  i18n::set_language(i18n::Language::English);
  CHECK(i18n::tr_format("Chapter {}/{}", 2, 5) == "Chapter 2/5");
  CHECK(i18n::language_from_code("fr") == i18n::Language::French);
  CHECK(i18n::language_from_code("xx") == i18n::Language::English);
}

TEST_CASE("i18n: every text passed to tr() or tr_format() has its French", "[i18n]") {
  std::set<std::string_view> known;
  for (const i18n::Entry& entry : i18n::french_entries()) known.insert(entry.english);
  // The forms ui_tr(("…")) (double parenthesis) and tr_view("…") count too.
  const std::regex call(R"re((?:tr(?:_format)?|tr_view)\(\s*\(?\s*((?:"(?:\\.|[^"\\])*"\s*)+))re");
  const std::regex piece(R"re("((?:\\.|[^"\\])*)")re");
  std::set<std::string> missing;
  for (const auto& file : interface_sources()) {
    const std::string text = read_file(file);
    for (std::sregex_iterator it(text.begin(), text.end(), call), end; it != end; ++it) {
      const std::string joined = (*it)[1].str();
      std::string key;
      for (std::sregex_iterator part(joined.begin(), joined.end(), piece), last; part != last; ++part)
        key += unescape((*part)[1].str());
      if (!known.contains(key)) missing.insert(file.filename().string() + " : " + key);
    }
  }
  for (const std::string& line : missing) UNSCOPED_INFO(line);
  CHECK(missing.empty());
}

// The reverse: each table entry has its English text somewhere in the interface code, outside the tables
// themselves. A dead entry keeps a text nobody sees, and that a return of the code would bring back wrong.
TEST_CASE("i18n: every entry of the table is still used", "[i18n]") {
  const std::regex run(R"re(((?:"(?:\\.|[^"\\])*"\s*)+))re");
  const std::regex piece(R"re("((?:\\.|[^"\\])*)")re");
  std::set<std::string> literals;
  for (const auto& file : interface_sources()) {
    if (file.filename().string().starts_with("i18n_fr")) continue;
    const std::string text = without_comments(read_file(file));
    for (std::sregex_iterator it(text.begin(), text.end(), run), end; it != end; ++it) {
      const std::string joined = (*it)[1].str();
      std::string key;
      for (std::sregex_iterator part(joined.begin(), joined.end(), piece), last; part != last; ++part) {
        literals.insert(unescape((*part)[1].str()));
        key += unescape((*part)[1].str());
      }
      literals.insert(key);
    }
  }
  std::vector<std::string_view> unused;
  for (const i18n::Entry& entry : i18n::french_entries()) {
    if (!literals.contains(std::string(entry.english))) unused.push_back(entry.english);
  }
  for (const std::string_view key : unused) UNSCOPED_INFO(key);
  CHECK(unused.empty());
}

// tr_format composes at run time: a value missing after the key makes std::vformat throw, often in the
// message of a failure that nobody sees while testing.
TEST_CASE("i18n: a text with holes receives as many values as it has holes", "[i18n]") {
  CHECK(calls_in(R"(tr_format("a, {}" " {}", f(x, y), n[1, 2]))", std::regex(R"(tr_format\()"))
            .front()
            .values == 2);
  const std::regex format(R"(\btr_format\(|\bui_tr_format\()");
  int checked = 0;
  for (const auto& file : interface_sources()) {
    for (const Call& call : calls_in(without_comments(read_file(file)), format)) {
      for (const std::string& key : call.keys) {
        ++checked;
        INFO(file.filename().string() << " : " << key);
        CHECK(format_specs(key).size() == call.values);
      }
    }
  }
  CHECK(checked > 0);
}

// A name kept in a table reaches tr() through a variable, where the scan of the calls does not see it.
TEST_CASE("i18n: every name kept in a table of the interface has its French", "[i18n]") {
  std::set<std::string_view> known;
  for (const i18n::Entry& entry : i18n::french_entries()) known.insert(entry.english);
  // The products keep their name; tr() does not receive them.
  const std::set<std::string_view> products{"Anime4K", "ArtCNN", "AnimeJaNai"};
  std::set<std::string_view> tables{"kPages", "kLanguages", "kHeights", "kModes", "kFrequencies", "kEngines"};
  for (const auto& file : interface_sources()) {
    const std::string code = without_comments(read_file(file));
    const std::string path = file.generic_string();
    if (!path.contains("/ui/menu/") && !path.ends_with("/session/tracks.cpp")) continue;
    for (auto table = tables.begin(); table != tables.end();) {
      const std::string start = std::string(*table) + "{{";
      const std::size_t at = code.find(start);
      if (at == std::string::npos) {
        ++table;
        continue;
      }
      std::string lines;
      for (const std::string& line : arguments_at(code, at + start.size() - 1)) lines += line + ",";
      for (const std::string& text : strings_in(lines)) {
        // What starts in lower case or with a digit is a code or a value: "jpn", "1080p".
        if (text.empty() || text.front() < 'A' || text.front() > 'Z' || products.contains(text)) continue;
        INFO(file.filename().string() << " : " << *table << " : " << text);
        CHECK(known.contains(text));
      }
      table = tables.erase(table);
    }
  }
  for (const std::string_view table : tables) UNSCOPED_INFO(table << " not found");
  CHECK(tables.empty());
  for (const TemporalFixLevel& level : kTemporalFixLevels) CHECK(known.contains(level.label));
  for (const PrecisionTier tier : {PrecisionTier::Balanced, PrecisionTier::Quality})
    CHECK(known.contains(label(tier)));
  for (int preset = 0; preset < kPresetCount; ++preset)
    CHECK(known.contains(label_key(static_cast<Preset>(preset))));
}

// "Recommended: At every launch.": the reader looks for this choice in the list, under the name it has there.
TEST_CASE("i18n: a recommended choice has in French the name its list gives it", "[i18n]") {
  const FrenchUi french;
  const std::regex recommended(R"re(Recommended: ([A-Z][^.;,(]*[^.;,( ]))re");
  int checked = 0;
  for (const i18n::Entry& entry : i18n::french_entries()) {
    const std::string english(entry.english);
    std::smatch found;
    if (!std::regex_search(english, found, recommended)) continue;
    const std::string choice = found[1].str();
    const std::string_view shown = i18n::tr_view(choice);
    if (shown == choice) continue;  // a value, or a name that stays the same
    ++checked;
    INFO(english);
    CHECK(entry.french.contains(shown));
  }
  CHECK(checked > 0);
}

// "Interpolation : Désactivée": the settings whose French name is feminine have their own key.
TEST_CASE("i18n: in French, a choice agrees with the setting it belongs to", "[i18n]") {
  const FrenchUi french;
  CHECK(i18n::tr_view("Off") == "Désactivé");
  for (const std::string_view setting : {"interpolation", "sharpness", "stabilization"}) {
    INFO(setting);
    CHECK(i18n::tr_view("Off##" + std::string(setting)) == "Désactivée##" + std::string(setting));
  }
}

TEST_CASE("i18n: comments are left out of the scan, literals are kept whole", "[i18n]") {
  CHECK(without_comments("a(\"x\"); // \"y\"\nb") == "a(\"x\"); \nb");
  CHECK(without_comments("u(\"https://e.org\"); /* \"z\"\n */ v") == "u(\"https://e.org\"); \n v");
  CHECK(without_comments("c('\"'); s(\"a\\\"// b\")") == "c('\"'); s(\"a\\\"// b\")");
  CHECK(without_comments("r(R\"x(a \"// b)x\") // c") == "r(R\"x(a \"// b)x\") ");
  CHECK(without_comments("n = 250'000; // it's\nt(\"k\")") == "n = 250'000; \nt(\"k\")");
}

// The files whose visible texts all go through tr(): no hard-coded French sentence slips in (a literal with
// an accented letter or "«", outside logs, comments and "i18n-ok" lines).
TEST_CASE("i18n: no hard-coded French string in the translated files", "[i18n]") {
  // The files that draw the interface (ui.cpp, home_screen.cpp, placebo_imgui.cpp) are not excluded: their
  // logs and internal refusals are recognised by the call that carries them (see `diagnostic` below). The
  // files whose French literals stay: developer texts (command-line options, internal loading errors,
  // .desktop file, logs), never displayed as is in the interface (see visible_error.h).
  const std::set<std::string> developer{"settings_toml.cpp",
                                        "settings_schema.cpp",
                                        "settings.cpp",
                                        "auto_bench.cpp",
                                        "backend_library.cpp",
                                        "chain.cpp",
                                        "chain_hdr.cpp",
                                        "chain_shots.cpp",
                                        "chain_setup.cpp",
                                        "chain_facts.cpp",
                                        "build_history.cpp",
                                        "chain_temporal.cpp",
                                        "chain_upscaler.cpp",
                                        "chapters.cpp",
                                        "fused_choice.cpp",
                                        "engine_tools.cpp",
                                        "engine_build.h",
                                        "export_run.cpp",
                                        "export_sink.cpp",
                                        "gpu_tier.cpp",
                                        "latest_writer.cpp",
                                        "main.cpp",
                                        "problem_report.cpp",
                                        "model_choice.cpp",
                                        "motion_model.cpp",
                                        "placebo_export.cpp",
                                        "placebo_export_vulkan.cpp",
                                        "placebo_feedback.cpp",
                                        "placebo_wayland.cpp",
                                        "ring_watcher.cpp",
                                        "display_contract.cpp",
                                        "display_follow.cpp",
                                        "stage_fallback.cpp",
                                        "sleep_notice.cpp",
                                        "after_gap.cpp",
                                        "player_machine.cpp",
                                        "gpu_profile_out.cpp",
                                        "placebo_open.cpp",
                                        "placebo_cache.cpp",
                                        "placebo_ring.cpp",
                                        "placebo_grade.cpp",
                                        "placebo_screen.cpp",
                                        "placebo_snapshot.cpp",
                                        "pair_marks.cpp",
                                        "player_engines.cpp",
                                        "player_run.cpp",
                                        "ring_stage.cpp",
                                        "scripted_input.cpp",
                                        "session.cpp",
                                        "upscale_temporal.cpp",
                                        "upscale_shot.cpp",
                                        "shot_plan.cpp",
                                        "chain_shot_plan.cpp",
                                        "upscale_drba.cpp",
                                        "upscale_gmfss.cpp",
                                        "user_keys.cpp",
                                        "upscale_stage.cpp",
                                        "upscale_start.cpp",
                                        "upscale_reuse.cpp",
                                        "upscale_tiles.cpp",
                                        "vulkan_share.cpp",
                                        "default_player.cpp",
                                        "player.cpp",
                                        "player_probe.cpp",
                                        "launch_data.cpp",
                                        "pumped_task.cpp",
                                        "relaunch_target.cpp",
                                        "sleep_watch.cpp",
                                        "system_peak.cpp",
                                        "display_gpu.cpp",
                                        "present_watch.cpp",
                                        "window_vrr.cpp",
                                        "cadence_watch.cpp",
                                        "theme_cache.cpp",
                                        "theme_finder.cpp",
                                        "theme_search.cpp",
                                        "series_folders.cpp",
                                        "audio_read.cpp",
                                        "discord_ipc.cpp",
                                        "list_accounts.cpp",
                                        "list_client.cpp",
                                        "loopback_http.cpp",
                                        "private_file.cpp",
                                        "subtitle_sync.cpp",
                                        "web_query.cpp",
                                        "aniskip.cpp",
                                        "anilist.cpp",
                                        "animethemes.cpp"};
  // A log, an internal refusal or a debug label: developer text, even in a file that draws the interface.
  const std::regex diagnostic(
      R"re(i18n-ok|log->|log_channel\(|channel->|->(?:warn|info|error|debug)\(|Refusal\{|render_failed\(|debug_tag)re");
  const std::string accents = "(?:à|â|ç|é|è|ê|ë|î|ï|ô|û|ù|ü|œ|À|É|È|Ê|«|»)";
  const std::string body = "(?:\\\\.|[^\"\\\\])*";
  const std::regex literal("\"" + body + accents + body + "\"");
  std::vector<std::string> found;
  for (const auto& file : interface_sources()) {
    const std::string name = file.filename().string();
    if (developer.contains(name) || name.starts_with("i18n_fr"))
      continue;  // the French tables are the French
    std::istringstream lines(read_file(file));
    std::string line;
    std::string before;  // the previous line: the call one of whose literals fills the next line
    int number = 0;
    while (std::getline(lines, line)) {
      ++number;
      const std::string window = before + "\n" + line;
      before = line;
      if (std::regex_search(window, diagnostic)) continue;
      const auto comment = line.find("//");
      const std::string code = comment == std::string::npos ? line : line.substr(0, comment);
      if (!std::regex_search(code, literal)) continue;
      found.push_back(file.filename().string() + ":" + std::to_string(number));
    }
  }
  for (const std::string& where : found) UNSCOPED_INFO(where);
  CHECK(found.empty());
}

// A translated text is never the format of a printf-style ImGui call (gcc -Wformat-security: "format not a
// string literal"): "ImGui::TextWrapped("%s", i18n::tr(...))", never "ImGui::TextWrapped(i18n::tr(...))".
TEST_CASE("i18n: no printf-style ImGui text receives a non-literal string", "[i18n]") {
  const std::regex call(
      R"re(ImGui::(?:TextWrapped|Text|TextDisabled|BulletText|SetTooltip|SetItemTooltip)\(\s*([^"\s]))re");
  std::vector<std::string> found;
  for (const auto& file : interface_sources()) {
    const std::string text = read_file(file);
    for (std::sregex_iterator it(text.begin(), text.end(), call), end; it != end; ++it) {
      const auto line = std::count(text.begin(), text.begin() + it->position(), '\n') + 1;
      found.push_back(file.filename().string() + ":" + std::to_string(line));
    }
  }
  for (const std::string& where : found) UNSCOPED_INFO(where);
  CHECK(found.empty());
}

}  // namespace kirari::app::play

TEST_CASE("Dolby Vision 5, audio only and an unopened codec: stated plainly at open (P3.26, P3.28)",
          "[i18n]") {
  const kirari::app::play::FrenchUi french;
  kirari::Refusal dolby{kirari::RefusalCode::FormatUnsupported, "x"};
  dolby.key = std::string(kirari::app::play::kDolbyVision5Key);
  CHECK(kirari::app::play::visible_error(dolby).contains("Dolby Vision profil 5"));
  kirari::Refusal audio{kirari::RefusalCode::TrackUnavailable, "x"};
  audio.key = std::string(kirari::app::play::kAudioOnlyKey);
  CHECK(kirari::app::play::visible_error(audio).contains("que du son"));
  kirari::Refusal codec{kirari::RefusalCode::DecoderUnavailable, "x"};
  codec.key = std::string(kirari::app::play::kVideoCodecKey);
  CHECK(kirari::app::play::visible_error(codec).contains("format vidéo"));
  // Without xdg-utils, reinstalling the player would not help: what does is said.
  kirari::Refusal tool{kirari::RefusalCode::LibraryUnavailable, "x"};
  tool.key = std::string(kirari::app::play::kNoXdgMimeKey);
  CHECK(kirari::app::play::visible_error(tool).contains("Ouvrir avec"));
}

TEST_CASE("The refusal families each have a translated sentence (A20-09, A24-09)", "[i18n]") {
  const kirari::app::play::FrenchUi french;
  using kirari::RefusalCode;
  for (const RefusalCode code :
       {RefusalCode::HashMismatch, RefusalCode::ModelMismatch, RefusalCode::SeekFailed,
        RefusalCode::LibassFailed, RefusalCode::CacheBusy, RefusalCode::BuilderTimeout,
        RefusalCode::LibraryUnavailable, RefusalCode::VendorCallFailed, RefusalCode::FieldOutOfRange,
        RefusalCode::EncodeFailed}) {
    const std::string text = kirari::app::play::visible_error(kirari::Refusal{code, "x"});
    INFO(text);
    CHECK_FALSE(text.contains("error "));
    CHECK_FALSE(text.contains("erreur "));
  }
  CHECK(kirari::app::play::visible_error(kirari::Refusal{RefusalCode::HdrUnavailable, "x"}).contains("HDR"));
}

TEST_CASE("GPU engine refused: the too-old driver and the exceeded timeout have their advice (B24-13)",
          "[i18n]") {
  const kirari::app::play::FrenchUi french;
  using kirari::RefusalCode;
  CHECK(kirari::app::play::visible_error(kirari::Refusal{RefusalCode::SdkRejected, "x"}).contains("pilote"));
  CHECK(kirari::app::play::visible_error(kirari::Refusal{RefusalCode::BuilderTimeout, "x"})
            .contains("réessayez"));
  CHECK_FALSE(
      kirari::app::play::visible_error(kirari::Refusal{RefusalCode::BuilderFailed, "x"}).contains("pilote"));
}

TEST_CASE("Visible errors: each refusal code has a sentence, not only its English name (A24-09)", "[i18n]") {
  // Before: 56 codes out of 71 gave "erreur NomDuCode (détails au journal)"; the family table still left six
  // (SourceResized, SourceUnknown, LookaheadMissing, SequenceOrder, InputMismatch, PacketBacklog).
  int by_name = 0;
  for (int value = 0; value <= static_cast<int>(kirari::RefusalCode::EncodeFailed); ++value) {
    const auto code = static_cast<kirari::RefusalCode>(value);
    for (const bool french : {false, true}) {
      std::optional<kirari::app::play::FrenchUi> ui;  // built in place: FrenchUi does not copy
      if (french) ui.emplace();
      const std::string shown = kirari::app::play::visible_error(kirari::Refusal{code, "texte-brut"});
      INFO(name(code) << ": " << shown);
      if (shown.starts_with("error ") || shown.starts_with("erreur ")) ++by_name;
      CHECK_FALSE(shown.contains("texte-brut"));  // the technical detail stays in the log
    }
  }
  CHECK(by_name == 0);
}

// AnimeThemes only receives the MyAnimeList number (animethemes.cpp); the episode number and the video length
// go to AniSkip alone (aniskip.cpp). A clause that names AnimeThemes never names them (E40-01: the assistant
// said both went to AnimeThemes).
TEST_CASE("i18n: no text says the episode or the video length goes to AnimeThemes (E40-01)", "[i18n]") {
  const auto clauses = [](std::string_view text) {
    std::vector<std::string_view> out;
    while (!text.empty()) {
      const std::size_t end = text.find_first_of(".;");
      out.push_back(text.substr(0, end));
      if (end == std::string_view::npos) break;
      text.remove_prefix(end + 1);
    }
    return out;
  };
  int checked = 0;
  for (const kirari::app::play::i18n::Entry& entry : kirari::app::play::i18n::french_entries()) {
    for (const auto& [text, length, episode] : {std::tuple{entry.english, "length", "episode number"},
                                                std::tuple{entry.french, "durée", "numéro de l'épisode"}}) {
      for (const std::string_view clause : clauses(text)) {
        if (!clause.contains("AnimeThemes")) continue;
        ++checked;
        INFO(clause);
        CHECK_FALSE(clause.contains(length));
        CHECK_FALSE(clause.contains(episode));
      }
    }
  }
  CHECK(checked > 0);
}
