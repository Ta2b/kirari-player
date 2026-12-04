// Les sockets Unix locaux (POSIX seulement) : l'instance unique du lecteur (single_instance.cpp) et
// l'application Discord (discord_ipc.cpp). Un descripteur qui se ferme seul, un socket qui ne passe pas aux
// processus enfants ni ne tue le lecteur par SIGPIPE, et des lectures et écritures bornées dans le temps.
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

// Un socket Unix de flux, fermé à l'exécution d'un enfant ; invalide si le système le refuse.
Fd unix_socket();
// L'adresse du chemin ; rien s'il dépasse sun_path (une centaine d'octets).
std::optional<sockaddr_un> socket_address(const std::filesystem::path& path);
const sockaddr* as_sockaddr(const sockaddr_un& address);
// Un socket connecté au chemin ; invalide si personne n'y écoute.
Fd connect_to(const std::filesystem::path& path);

bool wait_readable(int fd, std::chrono::milliseconds timeout);
bool write_all(int fd, std::string_view text);
// Exactement out.size() octets, chacun attendu au plus timeout ; faux si le pair se tait ou part.
bool read_exact(int fd, std::span<char> out, std::chrono::milliseconds timeout);

}  // namespace kirari::app::play::local_socket

#endif
