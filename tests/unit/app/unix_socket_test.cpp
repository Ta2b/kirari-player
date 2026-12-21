// The local sockets (unix_socket.h): a write to a peer that no longer reads is bounded in time.
#ifndef _WIN32

#include "app/play/system/unix_socket.h"

#include <chrono>
#include <string>
#include <sys/socket.h>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play::local_socket;

TEST_CASE("Local socket: a write to a mute peer gives up in time (D33-06)", "[app][socket]") {
  int pair[2] = {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
  const Fd writer(pair[0]);
  const Fd reader(pair[1]);  // never read
  const std::string big(std::size_t{16} << 20, 'x');
  const auto from = std::chrono::steady_clock::now();
  CHECK_FALSE(write_all(writer.get(), big));
  CHECK(std::chrono::steady_clock::now() - from < std::chrono::seconds(4));
  // A small message to a peer that reads goes through.
  int other[2] = {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, other) == 0);
  const Fd a(other[0]);
  const Fd b(other[1]);
  CHECK(write_all(a.get(), "hello"));
  std::string got(5, '\0');
  CHECK(read_exact(b.get(), got, std::chrono::milliseconds(500)));
  CHECK(got == "hello");
}

#endif
