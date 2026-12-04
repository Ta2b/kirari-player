// Le canal local vers l'application Discord, celui de sa Rich Presence : un socket Unix « discord-ipc-N »
// (N de 0 à 9) dans XDG_RUNTIME_DIR, ou dans les dossiers de ses paquets Flatpak et Snap ; sous Windows, le
// canal nommé \\.\pipe\discord-ipc-N. Chaque message : son code et sa longueur sur 32 bits, petit-boutistes,
// puis du JSON (protocole de discord-rpc, repris par pypresence et filthy-rich). Rien ne passe par le réseau
// : c'est l'application Discord qui publie l'activité quand elle est en ligne.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

enum class DiscordOp : std::uint32_t { Handshake = 0, Frame = 1, Close = 2, Ping = 3, Pong = 4 };

// Un message tel qu'il passe sur le canal.
std::string discord_frame(DiscordOp op, std::string_view json);
// L'en-tête lu : le code et la longueur du JSON qui suit.
struct DiscordHeader {
  std::uint32_t op = 0;
  std::uint32_t length = 0;
};
DiscordHeader discord_header(std::string_view eight_bytes);

// Où chercher Discord, dans l'ordre. runtime_dir : XDG_RUNTIME_DIR (Linux), ignoré sous Windows.
std::vector<std::filesystem::path> discord_ipc_paths(const std::filesystem::path& runtime_dir);
// Les mêmes, depuis le XDG_RUNTIME_DIR de la session (/tmp sans lui).
std::vector<std::filesystem::path> discord_ipc_paths();

class DiscordIpc {
 public:
  DiscordIpc();
  ~DiscordIpc();
  DiscordIpc(const DiscordIpc&) = delete;
  DiscordIpc& operator=(const DiscordIpc&) = delete;

  // Rejoint Discord et se présente sous client_id (l'application déclarée chez Discord). Refus : Discord ne
  // tourne pas (TrackUnavailable), ou refuse la présentation.
  std::expected<void, Refusal> open(std::string_view client_id, std::span<const std::filesystem::path> paths);
  bool is_open() const;
  // Une commande et sa réponse. Refus : Discord parti ; le canal est alors fermé.
  std::expected<std::string, Refusal> command(std::string_view json);
  void close();

 private:
  struct Channel;  // le socket ou le canal nommé
  std::expected<std::pair<std::uint32_t, std::string>, Refusal> receive();
  std::unique_ptr<Channel> channel_;
};

}  // namespace kirari::app::play
