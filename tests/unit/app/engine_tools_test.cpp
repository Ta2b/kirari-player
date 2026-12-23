// The system tools the player calls (engine_tools.h): manual Windows and KDE proxies, a URL's host.
#include "app/play/engines/engine_tools.h"

#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

namespace {

TEST_CASE("Windows manual proxy: the https one, or the one for all (P3.7)", "[app][install]") {
  CHECK(kirari::app::play::proxy_from_setting("proxy.local:3128") == "proxy.local:3128");
  CHECK(kirari::app::play::proxy_from_setting("http=a:80;https=b:443") == "b:443");
  CHECK_FALSE(kirari::app::play::proxy_from_setting("http=a:80"));
  CHECK_FALSE(kirari::app::play::proxy_from_setting(""));
  // SOCKS only when nothing else fetches HTTPS.
  CHECK(kirari::app::play::proxy_from_setting("socks=127.0.0.1:1080") == "socks5h://127.0.0.1:1080");
  CHECK(kirari::app::play::proxy_from_setting("socks=s:1080;https=b:443") == "b:443");
}

TEST_CASE("KDE manual proxy: read from kioslaverc as under Windows (C34-12)", "[app][install]") {
  using kirari::app::play::kde_proxy;
  constexpr std::string_view kManual =
      "[General]\nhttpsProxy=autre\n\n[Proxy Settings]\nProxyType=1\nhttpProxy=http://a 80\n"
      "httpsProxy=http://proxy.corp 3128\r\nNoProxyFor=localhost\n";
  CHECK(kde_proxy(kManual) == "http://proxy.corp:3128");
  // The same proxy for all: only httpProxy is written.
  CHECK(kde_proxy("[Proxy Settings]\nProxyType=1\nhttpProxy=http://p.lan:8080\n") == "http://p.lan:8080");
  // None, PAC script, detection, environment: nothing.
  for (const char* type : {"0", "2", "3", "4"})
    CHECK_FALSE(kde_proxy(std::string("[Proxy Settings]\nProxyType=") + type + "\nhttpsProxy=http://p 1\n"));
  CHECK_FALSE(kde_proxy("[Proxy Settings]\nProxyType=1\n"));
  // SOCKS only when no other proxy is set.
  CHECK(kde_proxy("[Proxy Settings]\nProxyType=1\nsocksProxy=socks://localhost 1080\n") ==
        "socks5h://localhost:1080");
  CHECK(
      kde_proxy("[Proxy Settings]\nProxyType=1\nsocksProxy=socks://s 1080\nhttpProxy=http://p.lan:8080\n") ==
      "http://p.lan:8080");
  CHECK_FALSE(kde_proxy(""));
}

TEST_CASE("curl: the proxy is requested for the host actually fetched (C06-08)", "[app][install]") {
  CHECK(url_host("https://github.com/o/r/releases/download/v1/x.tar.gz") == "github.com");
  CHECK(url_host("https://user@objects.example.net:8443/a?b#c") == "objects.example.net");
  CHECK(url_host("file:///tmp/x").empty());
  CHECK(url_host("no-scheme").empty());
}

}  // namespace
