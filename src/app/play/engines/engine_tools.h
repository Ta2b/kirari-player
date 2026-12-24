// System tools: curl at known locations (the launcher does not search the PATH), and the system proxy curl
// must take.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

std::optional<std::filesystem::path> system_tool(std::string_view name);

// What curl needs to pass like the system under Windows: the manual proxy or that of a PAC script (automatic
// detection included), and certificate revocation checked on a best-effort basis (--ssl-revoke-best-effort):
// Schannel otherwise refuses any connection whose revocation cannot be checked (an antivirus that inspects
// HTTPS, blocked OCSP). Under Linux, KDE's manual proxy (kde_proxy).
std::vector<std::string> curl_system_args(std::string_view url = {});
// A URL's host ("github.com" for "https://github.com/x"), empty without "://": the proxy is asked for it.
std::string url_host(std::string_view url);
// Windows' manual proxy ("host:port", or the https= value of a per-protocol list, otherwise its socks= value
// as "socks5h://host:port"); nothing without a manual proxy or outside Windows. Exposed for the tests.
std::optional<std::string> proxy_from_setting(std::string_view setting);
// The manual proxy set in KDE, read from the text of ~/.config/kioslaverc: group [Proxy Settings],
// ProxyType=1, httpsProxy (otherwise httpProxy, otherwise socksProxy), which KDE writes "http://host 3128".
// Nothing for another type (none, PAC script, detection, environment variables, which curl already reads). A
// KDE session does not export this setting to applications launched from the menu: without it, downloads
// would fail behind a corporate proxy under KDE, where they pass under Windows. Pure.
std::optional<std::string> kde_proxy(std::string_view kioslaverc);

}  // namespace kirari::app::play
