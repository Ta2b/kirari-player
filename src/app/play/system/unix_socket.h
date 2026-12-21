// Local Unix sockets (POSIX only): the player's single instance (single_instance.cpp) and the Discord
// application (discord_ipc.cpp). A descriptor that closes itself, a socket that does not pass to child
// processes nor kills the player with SIGPIPE, and connections, reads and writes bounded in time.
#pragma once

#ifndef _WIN32

#include <chrono>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <sys/socket.h>
#include <sys/un.h>
#include <utility>

namespace kirari::app::play::local_socket {

class Fd {
 public:
  explicit Fd(int fd = -1) : fd_(fd) {}
  Fd(Fd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  Fd& operator=(Fd&& other) noexcept {
    if (this != &other) {
      reset();
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  ~Fd() { reset(); }
  int get() const { return fd_; }
  explicit operator bool() const { return fd_ >= 0; }

 private:
  void reset();
  int fd_;
};

// A Unix stream socket, closed when a child executes; invalid if the system refuses it.
Fd unix_socket();
// The path's address; nothing if it exceeds sun_path (about a hundred bytes).
std::optional<sockaddr_un> socket_address(const std::filesystem::path& path);
const sockaddr* as_sockaddr(const sockaddr_un& address);
// A socket connected to the path; invalid if nobody listens there, or if the listener does not take the
// connection within 2 s (backlog full).
Fd connect_to(const std::filesystem::path& path);

bool wait_readable(int fd, std::chrono::milliseconds timeout);
bool write_all(int fd, std::string_view text);
// Exactly out.size() bytes, all of them within timeout; false if the peer is too slow, goes quiet or leaves.
bool read_exact(int fd, std::span<char> out, std::chrono::milliseconds timeout);

}  // namespace kirari::app::play::local_socket

#endif
