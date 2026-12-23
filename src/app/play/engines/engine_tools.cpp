// The system's tools and its proxy; the contract is in engine_tools.h.
#include "app/play/engines/engine_tools.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#include "app/play/system/config_home.h"

#if defined(_WIN32)
#include <windows.h>
#include <winhttp.h>
#endif

namespace kirari::app::play {

// --- System tools ---

std::optional<std::filesystem::path> system_tool(std::string_view name) {
#if defined(_WIN32)
  // The real system folder (Windows elsewhere than on C:, or in another folder), never a hard-coded path.
  std::array<wchar_t, MAX_PATH> system{};
  const UINT length = GetSystemDirectoryW(system.data(), static_cast<UINT>(system.size()));
  if (length == 0 || length >= system.size()) return std::nullopt;
  const std::array<std::filesystem::path, 1> dirs{std::filesystem::path(std::wstring(system.data(), length))};
  const std::string file = std::string(name) + ".exe";
#else
  const std::array<std::filesystem::path, 4> dirs{"/usr/bin", "/bin", "/usr/local/bin", "/opt/homebrew/bin"};
  const std::string file(name);
#endif
  for (const std::filesystem::path& dir : dirs) {
    std::error_code error;
    if (std::filesystem::is_regular_file(dir / file, error)) return dir / file;
  }
  return std::nullopt;
}

// --- System proxy ---

std::string url_host(std::string_view url) {
  const std::size_t scheme = url.find("://");
  if (scheme == std::string_view::npos) return {};
  std::string_view rest = url.substr(scheme + 3);
  rest = rest.substr(0, rest.find_first_of("/?#"));
  if (const std::size_t at = rest.rfind('@'); at != std::string_view::npos) rest = rest.substr(at + 1);
  if (const std::size_t colon = rest.find(':'); colon != std::string_view::npos) rest = rest.substr(0, colon);
  return std::string(rest);
}

namespace {

// A SOCKS proxy as curl takes it: version 5, the names resolved by the proxy. The system's "socks://" would
// be version 4 for curl.
std::string socks_proxy(std::string_view host) {
  if (const std::size_t scheme = host.find("://"); scheme != std::string_view::npos)
    host.remove_prefix(scheme + 3);
  return "socks5h://" + std::string(host);
}

}  // namespace

std::optional<std::string> proxy_from_setting(std::string_view setting) {
  // "host:port" for all, or "http=h1:p;https=h2:p" per protocol.
  if (setting.empty()) return std::nullopt;
  if (setting.find('=') == std::string_view::npos) {
    const std::size_t end = setting.find_first_of("; ");
    return std::string(setting.substr(0, end));
  }
  std::optional<std::string> socks;
  for (std::string_view rest = setting; !rest.empty();) {
    const std::size_t end = rest.find_first_of("; ");
    const std::string_view item = rest.substr(0, end);
    if (item.starts_with("https=")) return std::string(item.substr(6));
    if (item.starts_with("socks=")) socks = socks_proxy(item.substr(6));
    rest = end == std::string_view::npos ? std::string_view() : rest.substr(end + 1);
  }
  return socks;
}

std::optional<std::string> kde_proxy(std::string_view kioslaverc) {
  bool in_group = false;
  bool manual = false;
  std::string https;
  std::string http;
  std::string socks;
  while (!kioslaverc.empty()) {
    const std::size_t end = kioslaverc.find('\n');
    std::string_view line = kioslaverc.substr(0, end);
    kioslaverc = end == std::string_view::npos ? std::string_view() : kioslaverc.substr(end + 1);
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.remove_suffix(1);
    if (line.starts_with('[')) {
      in_group = line == "[Proxy Settings]";
      continue;
    }
    const std::size_t equal = line.find('=');
    if (!in_group || equal == std::string_view::npos) continue;
    const std::string_view key = line.substr(0, equal);
    const std::string_view value = line.substr(equal + 1);
    if (key == "ProxyType") manual = value == "1";
    if (key == "httpsProxy") https = value;
    if (key == "httpProxy") http = value;
    if (key == "socksProxy") socks = value;
  }
  std::string proxy = https.empty() ? http : https;
  if (proxy.empty() && !socks.empty()) proxy = socks_proxy(socks);
  if (!manual || proxy.empty()) return std::nullopt;
  // "http://host 3128": the port after a space, as KDE writes it; "host:port" stays as is.
  if (const std::size_t space = proxy.rfind(' '); space != std::string::npos) proxy[space] = ':';
  return proxy;
}

namespace {

#if defined(__linux__)
// KDE's manual proxy, read from kioslaverc in the configuration folder.
std::optional<std::string> linux_proxy() {
  const auto config = config_home();
  if (!config) return std::nullopt;
  std::ifstream in(*config / "kioslaverc", std::ios::binary);
  if (!in) return std::nullopt;
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  return kde_proxy(text);
}
#endif

#if defined(_WIN32)
std::string utf8_of(const wchar_t* wide) {
  std::string text;
  if (wide == nullptr) return text;
  const int bytes = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
  if (bytes > 1) {
    text.resize(static_cast<std::size_t>(bytes - 1));
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, text.data(), bytes, nullptr, nullptr);
  }
  return text;
}

// The proxy that a PAC script or automatic detection gives for the releases host: Windows' "Automatically
// detect settings" or "Use setup script" setting, which the manual proxy alone does not cover. Without it,
// any corporate proxy on PAC would make the download fail without a word.
std::optional<std::string> auto_proxy(const WINHTTP_CURRENT_USER_IE_PROXY_CONFIG& config,
                                      const std::wstring& target) {
  if (config.fAutoDetect == FALSE && config.lpszAutoConfigUrl == nullptr) return std::nullopt;
  HINTERNET session =
      WinHttpOpen(L"kirari", WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
  if (session == nullptr) return std::nullopt;
  WINHTTP_AUTOPROXY_OPTIONS options{};
  if (config.lpszAutoConfigUrl != nullptr) {
    options.dwFlags = WINHTTP_AUTOPROXY_CONFIG_URL;
    options.lpszAutoConfigUrl = config.lpszAutoConfigUrl;
  } else {
    options.dwFlags = WINHTTP_AUTOPROXY_AUTO_DETECT;
    options.dwAutoDetectFlags = WINHTTP_AUTO_DETECT_TYPE_DHCP | WINHTTP_AUTO_DETECT_TYPE_DNS_A;
  }
  options.fAutoLogonIfChallenged = TRUE;
  WINHTTP_PROXY_INFO info{};
  std::optional<std::string> found;
  if (WinHttpGetProxyForUrl(session, target.c_str(), &options, &info) != FALSE) {
    if (info.dwAccessType == WINHTTP_ACCESS_TYPE_NAMED_PROXY)
      found = proxy_from_setting(utf8_of(info.lpszProxy));
    for (LPWSTR owned : {info.lpszProxy, info.lpszProxyBypass}) {
      if (owned != nullptr) GlobalFree(owned);
    }
  }
  WinHttpCloseHandle(session);
  return found;
}
#endif

// The proxy for this URL's host. With "Automatically detect settings" (Windows' default), each question
// restarts a WPAD/DHCP/DNS detection: the answer is remembered for a few minutes per host, instead of at each
// attempt of a range (up to 4 per third-party file, 10 files). It is asked for the host actually fetched from
// (GitHub, its CDN, pypi.nvidia.com), which a PAC script may route to different proxies.
std::optional<std::string> windows_proxy(std::string_view url) {
#if defined(_WIN32)
  using Clock = std::chrono::steady_clock;
  constexpr auto kKnownFor = std::chrono::minutes(5);
  static std::mutex mutex;
  static std::map<std::string, std::pair<Clock::time_point, std::optional<std::string>>> known;
  std::string host = url_host(url);
  if (host.empty()) host = "github.com";
  {
    const std::scoped_lock lock(mutex);
    const auto found = known.find(host);
    if (found != known.end() && Clock::now() - found->second.first < kKnownFor) return found->second.second;
  }
  WINHTTP_CURRENT_USER_IE_PROXY_CONFIG config{};
  if (WinHttpGetIEProxyConfigForCurrentUser(&config) == FALSE) return std::nullopt;
  std::optional<std::string> proxy = proxy_from_setting(utf8_of(config.lpszProxy));
  if (!proxy) proxy = auto_proxy(config, L"https://" + std::wstring(host.begin(), host.end()) + L"/");
  for (LPWSTR owned : {config.lpszProxy, config.lpszProxyBypass, config.lpszAutoConfigUrl}) {
    if (owned != nullptr) GlobalFree(owned);
  }
  const std::scoped_lock lock(mutex);
  known.insert_or_assign(host, std::pair{Clock::now(), proxy});
  return proxy;
#else
  static_cast<void>(url);
  return std::nullopt;
#endif
}

}  // namespace

std::vector<std::string> curl_system_args(std::string_view url) {
  std::vector<std::string> args;
#ifdef _WIN32
  args.emplace_back("--ssl-revoke-best-effort");
#endif
  std::optional<std::string> proxy = windows_proxy(url);
#if defined(__linux__)
  if (!proxy) proxy = linux_proxy();
#endif
  if (proxy) {
    args.emplace_back("--proxy");
    args.push_back(*proxy);
  }
  return args;
}

}  // namespace kirari::app::play
