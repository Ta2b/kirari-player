// Le retour d'une page d'autorisation OAuth (loopback_http.h).
#include "app/play/system/loopback_http.h"

#include <format>
#include <optional>
#include <utility>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace kirari::app::play {
namespace {

using Clock = std::chrono::steady_clock;
constexpr std::chrono::milliseconds kStopCheck{200};  // l'arrêt demandé se voit au plus tard après ce temps
constexpr std::chrono::seconds kRequestPatience{5};   // le navigateur envoie sa requête d'un coup
constexpr std::size_t kMaxRequestBytes = 8192;

// --- Le socket de la plateforme ---

#ifdef _WIN32
using Native = SOCKET;
constexpr Native kNoSocket = INVALID_SOCKET;
void close_native(Native s) {
  closesocket(s);
}
// WSAStartup compte ses appels : chaque écoute a le sien, rendu à sa fin.
struct NetworkUse {
  bool ready = false;
  NetworkUse() {
    WSADATA data{};
    ready = WSAStartup(MAKEWORD(2, 2), &data) == 0;
  }
  ~NetworkUse() {
    if (ready) WSACleanup();
  }
  NetworkUse(const NetworkUse&) = delete;
  NetworkUse& operator=(const NetworkUse&) = delete;
};
bool wait_readable(Native s, std::chrono::milliseconds timeout) {
  WSAPOLLFD entry{.fd = s, .events = POLLRDNORM, .revents = 0};
  return WSAPoll(&entry, 1, static_cast<INT>(timeout.count())) > 0;
}
#else
using Native = int;
constexpr Native kNoSocket = -1;
void close_native(Native s) {
  ::close(s);
}
struct NetworkUse {
  bool ready = true;
};
bool wait_readable(Native s, std::chrono::milliseconds timeout) {
  pollfd entry{.fd = s, .events = POLLIN, .revents = 0};
  return ::poll(&entry, 1, static_cast<int>(timeout.count())) > 0;
}
#endif

class Socket {
 public:
  explicit Socket(Native s = kNoSocket) : s_(s) {}
  Socket(Socket&& other) noexcept : s_(std::exchange(other.s_, kNoSocket)) {}
  Socket& operator=(Socket&&) = delete;
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;
  ~Socket() {
    if (s_ != kNoSocket) close_native(s_);
  }
  Native get() const { return s_; }
  explicit operator bool() const { return s_ != kNoSocket; }

 private:
  Native s_;
};

// 127.0.0.1 seulement : un autre ordinateur du réseau ne joint pas ce port.
Socket listen_loopback(std::uint16_t port) {
#ifdef SOCK_CLOEXEC
  // Fermée à la création pour les enfants (banc, curl) : pas de fenêtre entre socket et fcntl.
  Socket s(::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
#else
  Socket s(::socket(AF_INET, SOCK_STREAM, 0));
#endif
  if (!s) return s;
#ifdef _WIN32
  // Aucun autre programme ne peut se lier au même port pour lire le code d'autorisation.
  const BOOL exclusive = TRUE;
  ::setsockopt(s.get(), SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&exclusive),
               sizeof exclusive);
#else
#ifndef SOCK_CLOEXEC
  ::fcntl(s.get(), F_SETFD, FD_CLOEXEC);
#endif
  // Une connexion de la minute précédente, encore en TIME_WAIT, ne bloque pas une nouvelle écoute. Pas sous
  // Windows, où SO_REUSEADDR laisserait un autre programme prendre le port à côté.
  const int reuse = 1;
  ::setsockopt(s.get(), SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof reuse);
#endif
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(port);
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::bind(s.get(), reinterpret_cast<const sockaddr*>(&address), sizeof address) != 0 ||
      ::listen(s.get(), 4) != 0)
    return Socket();
  return s;
}

std::string read_request_line(Native client) {
  std::string request;
  const auto until = Clock::now() + kRequestPatience;
  char buffer[1024];
  while (request.find("\r\n") == std::string::npos && request.size() < kMaxRequestBytes) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - Clock::now());
    if (left.count() <= 0 || !wait_readable(client, left)) break;
#ifdef _WIN32
    const auto got = ::recv(client, buffer, static_cast<int>(sizeof buffer), 0);
#else
    const auto got = ::recv(client, buffer, sizeof buffer, 0);
#endif
    if (got <= 0) break;
    request.append(buffer, static_cast<std::size_t>(got));
  }
  return request.substr(0, request.find("\r\n"));
}

void answer(Native client, std::string_view status, std::string_view html) {
  const std::string text = std::format(
      "HTTP/1.1 {}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n"
      "Cache-Control: no-store\r\n\r\n{}",
      status, html.size(), html);
  std::string_view left = text;
  while (!left.empty()) {
#ifdef _WIN32
    const auto sent = ::send(client, left.data(), static_cast<int>(left.size()), 0);
#else
    const auto sent = ::send(client, left.data(), left.size(), MSG_NOSIGNAL);
#endif
    if (sent <= 0) return;
    left.remove_prefix(static_cast<std::size_t>(sent));
  }
}

}  // namespace

std::optional<std::string> loopback_query(std::string_view request_line, std::string_view path) {
  if (!request_line.starts_with("GET ")) return std::nullopt;
  std::string_view target = request_line.substr(4);
  target = target.substr(0, target.find(' '));
  const std::size_t mark = target.find('?');
  if (target.substr(0, mark) != path) return std::nullopt;
  return std::string(mark == std::string_view::npos ? std::string_view() : target.substr(mark + 1));
}

std::expected<std::string, Refusal> await_loopback_return(std::uint16_t port, std::string_view path,
                                                          std::string_view page_html,
                                                          const std::stop_token& stop,
                                                          std::chrono::milliseconds patience) {
  const NetworkUse network;
  if (!network.ready) return refuse(RefusalCode::LibraryUnavailable, "réseau local indisponible");
  const Socket server = listen_loopback(port);
  if (!server) return refuse(RefusalCode::FileUnwritable, std::format("port {} déjà pris", port));
  const auto until = Clock::now() + patience;
  while (!stop.stop_requested()) {
    if (Clock::now() >= until) return refuse(RefusalCode::Cancelled, "connexion abandonnée : délai écoulé");
    if (!wait_readable(server.get(), kStopCheck)) continue;
#ifdef SOCK_CLOEXEC
    const Socket client(::accept4(server.get(), nullptr, nullptr, SOCK_CLOEXEC));
#else
    const Socket client(::accept(server.get(), nullptr, nullptr));
#endif
    if (!client) continue;
    const auto query = loopback_query(read_request_line(client.get()), path);
    if (!query) {
      answer(client.get(), "404 Not Found", "");
      continue;
    }
    answer(client.get(), "200 OK", page_html);
    return *query;
  }
  return refuse(RefusalCode::Cancelled, "connexion annulée");
}

}  // namespace kirari::app::play
