// Une petite question à un service web (web_query.h).
#include "app/play/system/web_query.h"

#include <chrono>
#include <format>
#include <utility>
#include <vector>

#include "app/play/engines/engine_tools.h"
#include "app/play/system/private_file.h"
#include "app/play/system/updater.h"
#include "onnx/process.h"
#include "onnx/utf8.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

// La ligne la plus longue que run_process transmet d'un bloc (LineSplitter, onnx/process.h).
constexpr std::size_t kProcessLineBytes = std::size_t{64} * 1024;

struct CurlRun {
  int exit_code = 0;
  int status = 0;
  bool too_long = false;
  std::string body;
};

// --- Lancer curl ---

std::expected<CurlRun, Refusal> run_curl(const fs::path& curl, std::vector<std::string> args, int max_seconds,
                                         const std::stop_token& stop, std::size_t max_bytes) {
  const onnx::ProcessSpec spec{
      .program = curl, .args = std::move(args), .timeout = std::chrono::seconds(max_seconds + 5)};
  CurlRun run;
  bool cut = false;
  auto exit = onnx::run_process(
      spec,
      [&](std::string_view line) {
        if (const auto read = curl_status_line(line)) {
          run.status = *read;
          return;
        }
        run.too_long = run.too_long || run.body.size() + line.size() > max_bytes;
        if (run.too_long) return;
        // run_process coupe une longue ligne en morceaux (LineSplitter) : ils se recollent tels quels.
        if (!run.body.empty() && !cut) run.body.push_back('\n');
        run.body.append(line);
        cut = line.size() >= kProcessLineBytes;
      },
      stop);
  if (!exit) return std::unexpected(exit.error());
  if (exit->kind == onnx::ExitKind::Cancelled) return refuse(RefusalCode::Cancelled, "requête annulée");
  if (exit->kind != onnx::ExitKind::Exited)
    return refuse(RefusalCode::DecodeFailed, std::format("requête : {}", onnx::describe(*exit)));
  run.exit_code = static_cast<int>(exit->code);
  return run;
}

// Le statut sur sa propre ligne : le corps ne finit pas toujours par un saut de ligne.
void end_with_status(std::vector<std::string>& args, std::string_view url) {
  for (std::string arg :
       {std::string("--write-out"), std::format("\n{}", kCurlStatusFormat), std::string(url)})
    args.push_back(std::move(arg));
}

// --- Le fichier de configuration d'une question privée ---

// Une valeur entre guillemets de la configuration de curl : « \ » et « " » échappés ; un retour à la ligne
// est refusé plus haut.
std::string curl_quoted(std::string_view value) {
  std::string out = "\"";
  for (char c : value) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

bool one_line(std::string_view value) {
  return value.find_first_of(std::string_view("\r\n\0", 3)) == std::string_view::npos;
}

}  // namespace

// --- Questions ---

std::expected<std::string, Refusal> query_https(std::string_view url,
                                                std::optional<std::string_view> json_body, int max_seconds,
                                                const std::stop_token& stop, std::size_t max_bytes) {
  const auto curl = system_tool("curl");
  if (!curl) return refuse(RefusalCode::LibraryUnavailable, "curl introuvable");
  std::vector<std::string> args = curl_https_args(url, static_cast<std::int64_t>(max_bytes), max_seconds);
  if (json_body) {
    // --data-raw : un « @ » en tête ne fait pas lire un fichier de la machine.
    for (std::string arg : {std::string("-H"), std::string("Content-Type: application/json"),
                            std::string("--data-raw"), std::string(*json_body)})
      args.push_back(std::move(arg));
  }
  end_with_status(args, url);
  auto run = run_curl(*curl, std::move(args), max_seconds, stop, max_bytes);
  if (!run) return std::unexpected(run.error());
  if (run->exit_code != 0) return std::unexpected(curl_failure(run->exit_code, run->status));
  if (run->too_long) return refuse(RefusalCode::DecodeFailed, "réponse plus longue que prévu");
  return std::move(run->body);
}

std::expected<std::string, Refusal> curl_private_config(const PrivateQuery& query) {
  if (!one_line(query.bearer) || !one_line(query.body) || !one_line(query.content_type) ||
      !one_line(query.method))
    return refuse(RefusalCode::FieldOutOfRange, "question privée : retour à la ligne refusé");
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

std::expected<PrivateAnswer, Refusal> query_https_private(const PrivateQuery& query,
                                                          const std::filesystem::path& private_dir,
                                                          int max_seconds, const std::stop_token& stop) {
  const auto curl = system_tool("curl");
  if (!curl) return refuse(RefusalCode::LibraryUnavailable, "curl introuvable");
  auto config = curl_private_config(query);
  if (!config) return std::unexpected(config.error());
  const fs::path file = private_scratch_name(private_dir, ".curl-", ".conf");
  // Le jeton ne reste pas sur le disque, quelle que soit la sortie.
  const struct Erase {
    const fs::path& file;
    ~Erase() {
      std::error_code ignored;
      fs::remove(file, ignored);
    }
  } erase{file};
  if (auto written = write_private_file(file, *config); !written) return std::unexpected(written.error());
  std::vector<std::string> args =
      curl_https_args(query.url, static_cast<std::int64_t>(kMaxAnswerBytes), max_seconds);
  // Sans -f : un refus du serveur (jeton expiré, 401) rend son statut et son corps au lieu d'un échec muet.
  std::erase(args, std::string("-fsSL"));
  for (std::string arg : {std::string("-sSL"), std::string("-K"), onnx::ansi_safe_path(file)})
    args.push_back(std::move(arg));
  end_with_status(args, query.url);
  auto run = run_curl(*curl, std::move(args), max_seconds, stop, kMaxAnswerBytes);
  if (!run) return std::unexpected(run.error());
  if (run->exit_code != 0) return std::unexpected(curl_failure(run->exit_code, run->status));
  if (run->too_long) return refuse(RefusalCode::DecodeFailed, "réponse plus longue que prévu");
  return PrivateAnswer{.status = run->status, .body = std::move(run->body)};
}

}  // namespace kirari::app::play
