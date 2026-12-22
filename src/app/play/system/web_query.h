// A small question to a web service (AniList, AniSkip, MyAnimeList): the system's curl, https only, answer
// read from its output and bounded to kMaxAnswerBytes. For a file to keep, it is fetch_https (updater.h). A
// question that carries a secret (token, connection code) passes it to curl through a configuration file (-K)
// readable by the user alone and removed at once: the command line, which `ps` shows to everyone, has nothing
// of it.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

// An API answer fits in a few KB; beyond that, it is not what was expected.
inline constexpr std::size_t kMaxAnswerBytes = std::size_t{64} * 1024;

// GET url, or POST of json_body (Content-Type: application/json) when it is given. The answer's body, or
// curl's readable refusal (no connection, HTTP 404…).
std::expected<std::string, Refusal> query_https(std::string_view url,
                                                std::optional<std::string_view> json_body, int max_seconds,
                                                const std::stop_token& stop,
                                                std::size_t max_bytes = kMaxAnswerBytes);

// The arguments query_https gives curl (exposed for the tests): refused unless the url and the body are
// printable ASCII (curl_command_text, updater.h), which the system's curl.exe reads back unchanged whatever
// the ANSI code page; json_quoted escapes a title into it.
std::expected<std::vector<std::string>, Refusal> query_https_args(std::string_view url,
                                                                  std::optional<std::string_view> json_body,
                                                                  int max_seconds,
                                                                  std::size_t max_bytes = kMaxAnswerBytes);

struct PrivateQuery {
  std::string_view url;
  std::string_view method;        // empty: GET, or POST if there is a body; otherwise "PATCH"…
  std::string bearer;             // the "Authorization: Bearer" token; empty: without
  std::string body;               // sent as it is; empty: without
  std::string_view content_type;  // the body's
};

// The answer, even refused by the server: an expired token (401) is read from its status.
struct PrivateAnswer {
  int status = 0;
  std::string body;
};

// The configuration file is written in private_dir (the settings folder). Refused without even running curl
// if a secret contains a line break: it must add nothing to the configuration.
std::expected<PrivateAnswer, Refusal> query_https_private(const PrivateQuery& query,
                                                          const std::filesystem::path& private_dir,
                                                          int max_seconds, const std::stop_token& stop);

// The two questions as the list tracking asks them (list_tracker.h): query_https and query_https_private in
// the player, answers of their own in the tests.
struct WebQueries {
  std::function<std::expected<std::string, Refusal>(std::string_view url,
                                                    std::optional<std::string_view> json_body,
                                                    int max_seconds, const std::stop_token& stop)>
      open;
  std::function<std::expected<PrivateAnswer, Refusal>(const PrivateQuery& query,
                                                      const std::filesystem::path& private_dir,
                                                      int max_seconds, const std::stop_token& stop)>
      with_token;
};
WebQueries system_queries();

// The arguments of a private question whose configuration is config_file (exposed for the tests).
std::vector<std::string> private_query_args(std::string_view url, std::string_view config_file,
                                            int max_seconds);

// The lines of curl's configuration file for query (exposed for the tests).
std::expected<std::string, Refusal> curl_private_config(const PrivateQuery& query);

}  // namespace kirari::app::play
