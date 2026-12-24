// A small question to a web service (web_query.h).
#include "app/play/system/web_query.h"

#include <chrono>
#include <format>
#include <utility>
#include <vector>

#include "app/play/engines/engine_tools.h"
#include "app/play/system/private_file.h"
#include "app/play/system/updater.h"
#include "core/process.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

// The longest line run_process passes on in one block (LineSplitter, core/process.h).
constexpr std::size_t kProcessLineBytes = std::size_t{64} * 1024;

struct CurlRun {
  int exit_code = 0;
  int status = 0;
  bool too_long = false;
  std::string body;
};

// --- Running curl ---

std::expected<CurlRun, Refusal> run_curl(const fs::path& curl, std::vector<std::string> args, int max_seconds,
                                         const std::stop_token& stop, std::size_t max_bytes,
                                         const fs::path& working_dir = {}) {
  const core::ProcessSpec spec{.program = curl,
                               .args = std::move(args),
                               .timeout = std::chrono::seconds(max_seconds + 5),
                               .working_dir = working_dir};
  CurlRun run;
  bool cut = false;
  auto exit = core::run_process(
      spec,
      [&](std::string_view line) {
        if (const auto read = curl_status_line(line)) {
          run.status = *read;
          return;
        }
        run.too_long = run.too_long || run.body.size() + line.size() > max_bytes;
        if (run.too_long) return;
        // run_process cuts a long line into pieces (LineSplitter): they are glued back as they are.
        if (!run.body.empty() && !cut) run.body.push_back('\n');
        run.body.append(line);
        cut = line.size() >= kProcessLineBytes;
      },
      stop);
  if (!exit) return std::unexpected(exit.error());
  if (exit->kind == core::ExitKind::Cancelled) return refuse(RefusalCode::Cancelled, "request cancelled");
  if (exit->kind != core::ExitKind::Exited)
    return refuse(RefusalCode::DecodeFailed, std::format("request: {}", core::describe(*exit)));
  run.exit_code = static_cast<int>(exit->code);
  return run;
}

// The status on its own line: the body does not always end with a line break.
void end_with_status(std::vector<std::string>& args, std::string_view url) {
  for (std::string arg :
       {std::string("--write-out"), std::format("\n{}", kCurlStatusFormat), std::string(url)})
    args.push_back(std::move(arg));
}

// --- The configuration file of a private question ---

// A quoted value of curl's configuration: "\" and """ escaped; a line break is refused further up.
std::string curl_quoted(std::string_view value) {
  std::string out = "\"";
  for (char c : value) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

constexpr std::string_view kCurlConfigPrefix = ".curl-";
constexpr std::string_view kCurlConfigSuffix = ".conf";
// Far beyond the longest question: a configuration this old was left by a player killed during curl.
constexpr std::chrono::minutes kStaleConfig{10};

bool one_line(std::string_view value) {
  return value.find_first_of(std::string_view("\r\n\0", 3)) == std::string_view::npos;
}

}  // namespace

// --- Questions ---

std::expected<std::vector<std::string>, Refusal> query_https_args(std::string_view url,
                                                                  std::optional<std::string_view> json_body,
                                                                  int max_seconds, std::size_t max_bytes) {
  if (!curl_command_url(url) || (json_body && !curl_command_text(*json_body)))
    return refuse(RefusalCode::FieldOutOfRange, "request: only printable ASCII goes on curl's command line");
  std::vector<std::string> args = curl_https_args(url, static_cast<std::int64_t>(max_bytes), max_seconds);
  if (json_body) {
    // --data-raw: a leading "@" does not make it read a file from the machine.
    for (std::string arg : {std::string("-H"), std::string("Content-Type: application/json"),
                            std::string("--data-raw"), std::string(*json_body)})
      args.push_back(std::move(arg));
  }
  end_with_status(args, url);
  return args;
}

std::expected<std::string, Refusal> query_https(std::string_view url,
                                                std::optional<std::string_view> json_body, int max_seconds,
                                                const std::stop_token& stop, std::size_t max_bytes) {
  auto args = query_https_args(url, json_body, max_seconds, max_bytes);
  if (!args) return std::unexpected(args.error());
  const auto curl = system_tool("curl");
  if (!curl) return refuse(RefusalCode::LibraryUnavailable, "curl not found");
  auto run = run_curl(*curl, std::move(*args), max_seconds, stop, max_bytes);
  if (!run) return std::unexpected(run.error());
  if (run->exit_code != 0) return std::unexpected(curl_failure(run->exit_code, run->status));
  if (run->too_long) return refuse(RefusalCode::DecodeFailed, "reply longer than expected");
  return std::move(run->body);
}

std::expected<std::string, Refusal> curl_private_config(const PrivateQuery& query) {
  if (!one_line(query.bearer) || !one_line(query.body) || !one_line(query.content_type) ||
      !one_line(query.method))
    return refuse(RefusalCode::FieldOutOfRange, "private question: line break refused");
  std::string text;
  if (!query.bearer.empty())
    text += std::format("header = {}\n", curl_quoted(std::format("Authorization: Bearer {}", query.bearer)));
  if (!query.body.empty()) {
    if (!query.content_type.empty())
      text += std::format("header = {}\n", curl_quoted(std::format("Content-Type: {}", query.content_type)));
    text += std::format("data-raw = {}\n", curl_quoted(query.body));
  }
  if (!query.method.empty()) text += std::format("request = {}\n", curl_quoted(query.method));
  return text;
}

std::vector<std::string> private_query_args(std::string_view url, std::string_view config_file,
                                            int max_seconds) {
  std::vector<std::string> args =
      curl_https_args(url, static_cast<std::int64_t>(kMaxAnswerBytes), max_seconds);
  // Without -f: a refusal from the server (expired token, 401) returns its status and its body instead of a
  // silent failure. Without -L: these endpoints never redirect, and the token has no reason to follow one.
  std::erase(args, std::string("-fsSL"));
  for (std::string arg : {std::string("-sS"), std::string("-K"), std::string(config_file)})
    args.push_back(std::move(arg));
  end_with_status(args, url);
  return args;
}

std::expected<PrivateAnswer, Refusal> query_https_private(const PrivateQuery& query,
                                                          const std::filesystem::path& private_dir,
                                                          int max_seconds, const std::stop_token& stop) {
  if (!curl_command_url(query.url))
    return refuse(RefusalCode::FieldOutOfRange, "request: only printable ASCII goes on curl's command line");
  const auto curl = system_tool("curl");
  if (!curl) return refuse(RefusalCode::LibraryUnavailable, "curl not found");
  auto config = curl_private_config(query);
  if (!config) return std::unexpected(config.error());
  forget_stale_scratch(private_dir, kCurlConfigPrefix, kCurlConfigSuffix, kStaleConfig);
  const fs::path file = private_scratch_name(private_dir, kCurlConfigPrefix, kCurlConfigSuffix);
  // The token does not stay on the disk, whatever the exit.
  const struct Erase {
    const fs::path& file;
    ~Erase() {
      std::error_code ignored;
      fs::remove(file, ignored);
    }
  } erase{file};
  if (auto written = write_private_scratch(file, *config); !written) return std::unexpected(written.error());
  // By its name alone, an ASCII one, from its folder: under Windows, curl does not read back a user folder
  // outside the ANSI code page (fetch, updater.cpp, writes the same way).
  auto run = run_curl(*curl, private_query_args(query.url, core::to_utf8(file.filename()), max_seconds),
                      max_seconds, stop, kMaxAnswerBytes, file.parent_path());
  if (!run) return std::unexpected(run.error());
  if (run->exit_code != 0) return std::unexpected(curl_failure(run->exit_code, run->status));
  if (run->too_long) return refuse(RefusalCode::DecodeFailed, "reply longer than expected");
  return PrivateAnswer{.status = run->status, .body = std::move(run->body)};
}

WebQueries system_queries() {
  return {.open = [](std::string_view url, std::optional<std::string_view> json_body, int max_seconds,
                     const std::stop_token& stop) { return query_https(url, json_body, max_seconds, stop); },
          .with_token = query_https_private};
}

}  // namespace kirari::app::play
