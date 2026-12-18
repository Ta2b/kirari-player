#include "app/play/system/config_home.h"

#include <cstdlib>
#include <string>

#include <catch2/catch_test_macros.hpp>

using kirari::app::play::config_home;

#ifndef _WIN32
TEST_CASE("Configuration folder: absolute XDG_CONFIG_HOME, otherwise ~/.config", "[app][config_home]") {
  const char* before = std::getenv("XDG_CONFIG_HOME");
  const std::string kept = before != nullptr ? before : "";
  ::setenv("XDG_CONFIG_HOME", "/tmp/kirari-config", 1);
  REQUIRE(config_home());
  CHECK(*config_home() == "/tmp/kirari-config");
  // A relative value is invalid according to the specification: the home folder takes over.
  ::setenv("XDG_CONFIG_HOME", "relative", 1);
  REQUIRE(config_home());
  CHECK(config_home()->filename() == ".config");
  ::unsetenv("XDG_CONFIG_HOME");
  REQUIRE(config_home());
  CHECK(config_home()->filename() == ".config");
  if (before != nullptr) ::setenv("XDG_CONFIG_HOME", kept.c_str(), 1);
}
#endif
