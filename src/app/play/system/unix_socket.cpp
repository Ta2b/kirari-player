// Local Unix sockets (unix_socket.h).
#include "app/play/system/unix_socket.h"

#ifndef _WIN32

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <thread>
#include <unistd.h>

#include "core/utf8_path.h"

namespace kirari::app::play::local_socket {
namespace {

#ifdef MSG_NOSIGNAL
constexpr int kNoSignal = MSG_NOSIGNAL;  // a peer that left does not kill the player with SIGPIPE
#else
constexpr int kNoSignal = 0;  // macOS: SO_NOSIGPIPE on the socket
#endif

// A write waits this long at most for a peer that no longer reads (Discord frozen, a player stuck).
constexpr std::chrono::milliseconds kWriteTimeout{2000};
// The same bound for a connection; a full backlog is tried again at this pace.
constexpr std::chrono::milliseconds kConnectTimeout{2000};
constexpr std::chrono::milliseconds kConnectRetry{20};

// The milliseconds left until deadline, at least 0.
int left_ms(std::chrono::steady_clock::time_point deadline) {
  const auto left =
      std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
  return static_cast<int>(std::max<std::int64_t>(left.count(), 0));
}

// poll for events until deadline; a signal (EINTR: a debugger, SIGCONT) is not a failure.
bool wait_for(int fd, short events, std::chrono::steady_clock::time_point deadline) {
  while (true) {
    pollfd watched{.fd = fd, .events = events, .revents = 0};
    const int ready = ::poll(&watched, 1, left_ms(deadline));
    if (ready > 0) return true;
    if (ready == 0 || errno != EINTR) return false;
  }
}

}  // namespace

void Fd::reset() {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

Fd unix_socket() {
#ifdef SOCK_CLOEXEC
  Fd fd(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0));  // children (bench, curl) do not inherit it
  if (!fd) return fd;
#else
  Fd fd(::socket(AF_UNIX, SOCK_STREAM, 0));
  if (!fd) return fd;
  ::fcntl(fd.get(), F_SETFD, FD_CLOEXEC);  // children (bench, curl) do not inherit it
#endif
#ifdef SO_NOSIGPIPE
  const int on = 1;
  ::setsockopt(fd.get(), SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
  return fd;
}

std::optional<sockaddr_un> socket_address(const std::filesystem::path& path) {
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  const std::string text = core::to_utf8(path);
  if (text.size() >= sizeof(address.sun_path)) return std::nullopt;
  std::memcpy(static_cast<char*>(address.sun_path), text.c_str(), text.size() + 1);
  return address;
}

const sockaddr* as_sockaddr(const sockaddr_un& address) {
  return reinterpret_cast<const sockaddr*>(&address);  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
}

bool wait_readable(int fd, std::chrono::milliseconds timeout) {
  return wait_for(fd, POLLIN, std::chrono::steady_clock::now() + timeout);
}

bool write_all(int fd, std::string_view text) {
  // Without blocking, each part awaited by poll: the whole write is bounded by kWriteTimeout.
  const auto deadline = std::chrono::steady_clock::now() + kWriteTimeout;
#ifdef __APPLE__
  // macOS ignores MSG_DONTWAIT when sending: a peer that no longer reads would hold the caller for good. The
  // socket stays non-blocking, every read of it waits in poll. One given by accept has no SO_NOSIGPIPE yet.
  const int on = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
  if (const int flags = ::fcntl(fd, F_GETFL); flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0)
    return false;
#endif
  while (!text.empty()) {
    const ssize_t sent = ::send(fd, text.data(), text.size(), kNoSignal | MSG_DONTWAIT);
    if (sent > 0) {
      text.remove_prefix(static_cast<std::size_t>(sent));
      continue;
    }
    if (sent < 0 && errno == EINTR) continue;
    if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && wait_for(fd, POLLOUT, deadline)) continue;
    return false;
  }
  return true;
}

Fd connect_to(const std::filesystem::path& path) {
  const auto address = socket_address(path);
  if (!address) return Fd();
  Fd fd = unix_socket();
  if (!fd) return fd;
  // Without blocking: a peer whose backlog is full (Discord stopped) held the caller in connect for good, and
  // the closing that joins its thread with it.
  const int flags = ::fcntl(fd.get(), F_GETFL);
  if (flags < 0 || ::fcntl(fd.get(), F_SETFL, flags | O_NONBLOCK) != 0) return Fd();
  const auto deadline = std::chrono::steady_clock::now() + kConnectTimeout;
  while (::connect(fd.get(), as_sockaddr(*address), sizeof(sockaddr_un)) != 0) {
    if (errno == EISCONN) break;  // a connection the interrupted call completed
    if (errno == EINTR) continue;
    // Linux: a full backlog answers EAGAIN, without a completion that poll could wait for: tried again.
    if (errno == EAGAIN && left_ms(deadline) > 0) {
      std::this_thread::sleep_for(kConnectRetry);
      continue;
    }
    if (errno != EINPROGRESS || !wait_for(fd.get(), POLLOUT, deadline)) return Fd();
    int error = 0;
    socklen_t size = sizeof(error);
    if (::getsockopt(fd.get(), SOL_SOCKET, SO_ERROR, &error, &size) != 0 || error != 0) return Fd();
    break;
  }
  if (::fcntl(fd.get(), F_SETFL, flags) != 0) return Fd();
  return fd;
}

bool read_exact(int fd, std::span<char> out, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!out.empty()) {
    const auto left =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0 || !wait_readable(fd, left)) return false;
    const ssize_t got = ::recv(fd, out.data(), out.size(), 0);
    if (got <= 0) return false;
    out = out.subspan(static_cast<std::size_t>(got));
  }
  return true;
}

}  // namespace kirari::app::play::local_socket

#endif
