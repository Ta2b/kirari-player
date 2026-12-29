// The local sockets (unix_socket.h): a connection to a listener that no longer accepts and a write to a peer
// that no longer reads are bounded in time.
#ifndef _WIN32

#include "app/play/system/unix_socket.h"

#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <filesystem>
#include <future>
#include <string>
#include <sys/socket.h>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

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

#ifdef __APPLE__
constexpr int kBacklog = 1;  // 0 stands for the system's own limit
constexpr int kFull = ECONNREFUSED;
#else
constexpr int kBacklog = 0;
constexpr int kFull = EAGAIN;
#endif

TEST_CASE("Local socket: a connection to a listener whose backlog is full gives up in time (E33-04)",
          "[app][socket]") {
  const kirari::test::ScratchDir dir("socket-backlog");
  const std::filesystem::path path = dir / "frozen.sock";
  const auto address = socket_address(path);
  REQUIRE(address);
  // A listener that never accepts (Discord stopped), its backlog filled by connections left pending.
  Fd listener = unix_socket();
  REQUIRE(listener);
  REQUIRE(::bind(listener.get(), as_sockaddr(*address), sizeof(sockaddr_un)) == 0);
  REQUIRE(::listen(listener.get(), kBacklog) == 0);
  std::vector<Fd> pending;
  for (int i = 0; i < 64; ++i) {
    Fd client = unix_socket();
    REQUIRE(client);
    ::fcntl(client.get(), F_SETFL, ::fcntl(client.get(), F_GETFL) | O_NONBLOCK);
    if (::connect(client.get(), as_sockaddr(*address), sizeof(sockaddr_un)) != 0) break;
    pending.push_back(std::move(client));
  }
  REQUIRE(errno == kFull);
  auto connecting = std::async(std::launch::async, [&] { return connect_to(path); });
  const bool answered = connecting.wait_for(std::chrono::seconds(4)) == std::future_status::ready;
  if (!answered) listener = Fd();  // releases a connect that would block for good
  CHECK(answered);
  CHECK_FALSE(connecting.get());
}

#endif
