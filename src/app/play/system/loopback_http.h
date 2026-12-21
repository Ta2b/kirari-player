// The return from an OAuth authorization page in the browser (list_login.h, MyAnimeList): Kirari listens on a
// 127.0.0.1 port for the duration of the connection, reads the first GET request on its path, answers a short
// page ("Kirari is connected") and returns the query ("code=…&state=…"). Nothing else goes through this port:
// a request for another path gets a 404, and the listener closes as soon as the return is read. RFC 8252, §
// 7.3.
#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <functional>
#include <stop_token>
#include <string>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::chrono::minutes kLoopbackPatience{10};

// Whether a query on the path is the awaited return; another one (a page of the browser, a local program)
// gets a 400 and the wait goes on.
using LoopbackAccept = std::function<bool(std::string_view query)>;

// The return's query, or a refusal: port already taken (loopback_port_taken: the user then pastes the
// address), delay elapsed (loopback_timed_out), stop requested (Cancelled). Without accept, the first query
// on the path is the return.
std::expected<std::string, Refusal> await_loopback_return(
    std::uint16_t port, std::string_view path, std::string_view page_html, const std::stop_token& stop,
    std::chrono::milliseconds patience = kLoopbackPatience, const LoopbackAccept& accept = {});

bool loopback_port_taken(const Refusal& refusal);
bool loopback_timed_out(const Refusal& refusal);

// The query of the line "GET /kirari?code=… HTTP/1.1" if its path is path; nothing otherwise (exposed for the
// tests).
std::optional<std::string> loopback_query(std::string_view request_line, std::string_view path);

}  // namespace kirari::app::play
