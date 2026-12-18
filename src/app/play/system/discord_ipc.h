// The local channel to the Discord application, the one for its Rich Presence: a Unix socket "discord-ipc-N"
// (N from 0 to 9) in XDG_RUNTIME_DIR, or in the folders of its Flatpak and Snap packages; under Windows, the
// named pipe \\.\pipe\discord-ipc-N. Each message: its opcode and its length on 32 bits, little-endian, then
// JSON (discord-rpc's protocol, taken up by pypresence and filthy-rich). Nothing goes over the network: it is
// the Discord application that publishes the activity when it is online.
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

// A message as it goes over the channel.
std::string discord_frame(DiscordOp op, std::string_view json);
// The header read: the opcode and the length of the JSON that follows.
struct DiscordHeader {
  std::uint32_t op = 0;
  std::uint32_t length = 0;
};
DiscordHeader discord_header(std::string_view eight_bytes);

// Where to look for Discord, in order. runtime_dir: XDG_RUNTIME_DIR (Linux), ignored under Windows.
std::vector<std::filesystem::path> discord_ipc_paths(const std::filesystem::path& runtime_dir);
// The same, from the session's XDG_RUNTIME_DIR (/tmp without it).
std::vector<std::filesystem::path> discord_ipc_paths();

class DiscordIpc {
 public:
  DiscordIpc();
  ~DiscordIpc();
  DiscordIpc(const DiscordIpc&) = delete;
  DiscordIpc& operator=(const DiscordIpc&) = delete;

  // Joins Discord and introduces itself as client_id (the application registered with Discord). Refusal:
  // Discord is not running (TrackUnavailable), or refuses the handshake.
  std::expected<void, Refusal> open(std::string_view client_id, std::span<const std::filesystem::path> paths);
  bool is_open() const;
  // A command and its answer. Refusal: Discord gone; the channel is then closed.
  std::expected<std::string, Refusal> command(std::string_view json);
  void close();

 private:
  struct Channel;  // the socket or the named pipe
  std::expected<std::pair<std::uint32_t, std::string>, Refusal> receive();
  std::unique_ptr<Channel> channel_;
};

}  // namespace kirari::app::play
