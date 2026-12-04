// Une petite question à un service web (web_query.h).
#include "app/play/system/web_query.h"

#include <chrono>
#include <format>
#include <utility>
#include <vector>

#include "app/play/engines/engine_tools.h"
#include "app/play/system/updater.h"
#include "prepare/process.h"

namespace kirari::app::play {
namespace {

// La ligne la plus longue que run_process transmet d'un bloc (LineSplitter, prepare/process.h).
constexpr std::size_t kProcessLineBytes = std::size_t{64} * 1024;

}  // namespace

std::expected<std::string, Refusal> query_https(std::string_view url,
                                                std::optional<std::string_view> json_body, int max_seconds,
                                                const std::stop_token& stop, std::size_t max_bytes) {
  const auto curl = system_tool("curl");
  if (!curl) return refuse(RefusalCode::LibraryUnavailable, "curl introuvable");
  // Comme fetch_https : -q d'abord (aucun .curlrc), https seulement, redirections comprises, taille bornée.
  std::vector<std::string> args{"-q",
                                "-fsS",
                                "--proto",
                                "=https",
                                "--proto-redir",
                                "=https",
                                "--max-filesize",
                                std::to_string(max_bytes),
                                "--max-time",
                                std::to_string(max_seconds)};
  for (std::string& arg : curl_system_args(url)) args.push_back(std::move(arg));
  if (json_body) {
    // --data-raw : un « @ » en tête ne fait pas lire un fichier de la machine.
    for (std::string arg : {std::string("-H"), std::string("Content-Type: application/json"),
                            std::string("--data-raw"), std::string(*json_body)})
      args.push_back(std::move(arg));
  }
  // Le statut sur sa propre ligne : le corps ne finit pas toujours par un saut de ligne.
  for (std::string arg :
       {std::string("--write-out"), std::format("\n{}", kCurlStatusFormat), std::string(url)})
    args.push_back(std::move(arg));
  const prepare::ProcessSpec spec{
      .program = *curl, .args = std::move(args), .timeout = std::chrono::seconds(max_seconds + 5)};
  std::string body;
  int status = 0;
  bool too_long = false;
  bool cut = false;
  auto exit = prepare::run_process(
      spec,
      [&](std::string_view line) {
        if (const auto read = curl_status_line(line)) {
          status = *read;
          return;
        }
        too_long = too_long || body.size() + line.size() > max_bytes;
        if (too_long) return;
        // run_process coupe une longue ligne en morceaux (LineSplitter) : ils se recollent tels quels.
        if (!body.empty() && !cut) body.push_back('\n');
        body.append(line);
        cut = line.size() >= kProcessLineBytes;
      },
      stop);
  if (!exit) return std::unexpected(exit.error());
  if (exit->kind == prepare::ExitKind::Cancelled) return refuse(RefusalCode::Cancelled, "requête annulée");
  if (exit->kind != prepare::ExitKind::Exited)
    return refuse(RefusalCode::DecodeFailed, std::format("requête : {}", prepare::describe(*exit)));
  if (exit->code != 0) return std::unexpected(curl_failure(static_cast<int>(exit->code), status));
  if (too_long) return refuse(RefusalCode::DecodeFailed, "réponse plus longue que prévu");
  return body;
}

}  // namespace kirari::app::play
