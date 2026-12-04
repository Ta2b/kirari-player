// Les outils du système que le lecteur appelle (engine_tools.h) : curl en https seulement, proxys manuels de
// Windows et de KDE.
#include "app/play/engines/engine_tools.h"

#include <algorithm>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

namespace {

TEST_CASE("Proxy manuel de Windows : celui de https, ou celui de tous (P3.7)", "[app][install]") {
  CHECK(kirari::app::play::proxy_from_setting("proxy.local:3128") == "proxy.local:3128");
  CHECK(kirari::app::play::proxy_from_setting("http=a:80;https=b:443") == "b:443");
  CHECK_FALSE(kirari::app::play::proxy_from_setting("http=a:80"));
  CHECK_FALSE(kirari::app::play::proxy_from_setting(""));
}

TEST_CASE("Proxy manuel de KDE : lu dans kioslaverc comme sous Windows (C34-12)", "[app][install]") {
  using kirari::app::play::kde_proxy;
  constexpr std::string_view kManual =
      "[General]\nhttpsProxy=autre\n\n[Proxy Settings]\nProxyType=1\nhttpProxy=http://a 80\n"
      "httpsProxy=http://proxy.corp 3128\r\nNoProxyFor=localhost\n";
  CHECK(kde_proxy(kManual) == "http://proxy.corp:3128");
  // Le même proxy pour tous : seul httpProxy est écrit.
  CHECK(kde_proxy("[Proxy Settings]\nProxyType=1\nhttpProxy=http://p.lan:8080\n") == "http://p.lan:8080");
  // Aucun, script PAC, détection, environnement : rien.
  for (const char* type : {"0", "2", "3", "4"})
    CHECK_FALSE(kde_proxy(std::string("[Proxy Settings]\nProxyType=") + type + "\nhttpsProxy=http://p 1\n"));
  CHECK_FALSE(kde_proxy("[Proxy Settings]\nProxyType=1\n"));
  CHECK_FALSE(kde_proxy(""));
}

TEST_CASE("curl du lecteur : https seulement, file:// réservé aux tests (B06-10)", "[app][install]") {
  const auto proto = [](const std::vector<std::string>& args) {
    const auto it = std::ranges::find(args, "--proto");
    return it == args.end() ? std::string() : *std::next(it);
  };
  CHECK(proto(curl_download_args()) == "=https");
  CHECK(proto(curl_download_args(true)) == "=https,file");
  const std::vector<std::string> args = curl_download_args();
  const auto redir = std::ranges::find(args, "--proto-redir");
  REQUIRE(redir != args.end());
  CHECK(*std::next(redir) == "=https");
}

TEST_CASE("curl : le proxy se demande pour l'hôte réellement tiré (C06-08)", "[app][install]") {
  CHECK(url_host("https://github.com/o/r/releases/download/v1/x.tar.gz") == "github.com");
  CHECK(url_host("https://pypi.nvidia.com/tensorrt/x.whl") == "pypi.nvidia.com");
  CHECK(url_host("https://user@objects.example.net:8443/a?b#c") == "objects.example.net");
  CHECK(url_host("file:///tmp/x").empty());
  CHECK(url_host("sans-schema").empty());
}

}  // namespace
