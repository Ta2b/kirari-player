// Le canal local vers l'application Discord (discord_ipc.h).
#include "app/play/system/discord_ipc.h"

#include <array>
#include <chrono>
#include <format>
#include <span>
#include <utility>

#ifdef _WIN32
#include <thread>
#include <windows.h>
#else
#include <cstdlib>

#include "app/play/system/unix_socket.h"
#endif

#include "app/play/system/json_scan.h"

namespace kirari::app::play {
namespace {

constexpr int kSlots = 10;                              // discord-ipc-0 à discord-ipc-9
constexpr std::chrono::milliseconds kAnswerWait{2000};  // une réponse de Discord, au plus
constexpr std::uint32_t kLongestAnswer = 1U << 20U;     // plus long : pas Discord, le canal se ferme

void put_u32(std::string& out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<char>((value >> shift) & 0xFFU));
}

std::uint32_t get_u32(std::string_view in) {
  std::uint32_t value = 0;
  for (int i = 3; i >= 0; --i)
    value = (value << 8U) | static_cast<unsigned char>(in[static_cast<std::size_t>(i)]);
  return value;
}

Refusal gone(std::string_view why) {
  return Refusal{RefusalCode::TrackUnavailable, std::format("Discord : {}", why)};
}

}  // namespace

std::string discord_frame(DiscordOp op, std::string_view json) {
  std::string out;
  out.reserve(8 + json.size());
  put_u32(out, static_cast<std::uint32_t>(op));
  put_u32(out, static_cast<std::uint32_t>(json.size()));
  out.append(json);
  return out;
}

DiscordHeader discord_header(std::string_view eight_bytes) {
  if (eight_bytes.size() < 8) return {};
  return {.op = get_u32(eight_bytes.substr(0, 4)), .length = get_u32(eight_bytes.substr(4, 4))};
}

std::vector<std::filesystem::path> discord_ipc_paths(
    [[maybe_unused]] const std::filesystem::path& runtime_dir) {
  std::vector<std::filesystem::path> out;
#ifdef _WIN32
  for (int n = 0; n < kSlots; ++n) out.emplace_back(std::format(L"\\\\.\\pipe\\discord-ipc-{}", n));
#else
  // Le paquet natif, puis Flatpak et Snap, qui posent leur socket dans un sous-dossier.
  const std::array<std::filesystem::path, 3> places{
      runtime_dir, runtime_dir / "app" / "com.discordapp.Discord", runtime_dir / "snap.discord"};
  for (const std::filesystem::path& place : places)
    for (int n = 0; n < kSlots; ++n) out.push_back(place / std::format("discord-ipc-{}", n));
#endif
  return out;
}

// --- Le canal, selon le système ---

#ifdef _WIN32

struct DiscordIpc::Channel {
  HANDLE pipe = INVALID_HANDLE_VALUE;
  Channel() = default;
  Channel(const Channel&) = delete;
  Channel& operator=(const Channel&) = delete;
  ~Channel() {
    if (pipe != INVALID_HANDLE_VALUE) CloseHandle(pipe);
  }
  static std::unique_ptr<Channel> join(const std::filesystem::path& path) {
    const HANDLE pipe =
        CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (pipe == INVALID_HANDLE_VALUE) return nullptr;
    auto channel = std::make_unique<Channel>();
    channel->pipe = pipe;
    return channel;
  }
  bool write(std::string_view bytes) const {
    while (!bytes.empty()) {
      DWORD sent = 0;
      if (WriteFile(pipe, bytes.data(), static_cast<DWORD>(bytes.size()), &sent, nullptr) == 0 || sent == 0)
        return false;
      bytes.remove_prefix(sent);
    }
    return true;
  }
  // ReadFile n'a pas de délai : on attend que des octets soient là (PeekNamedPipe), puis on les lit.
  bool read(std::span<char> out, std::chrono::milliseconds timeout) const {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!out.empty()) {
      DWORD ready = 0;
      if (PeekNamedPipe(pipe, nullptr, 0, nullptr, &ready, nullptr) == 0) return false;
      if (ready == 0) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }
      DWORD got = 0;
      const DWORD wanted = std::min<DWORD>(ready, static_cast<DWORD>(out.size()));
      if (ReadFile(pipe, out.data(), wanted, &got, nullptr) == 0 || got == 0) return false;
      out = out.subspan(got);
    }
    return true;
  }
};

#else

struct DiscordIpc::Channel {
  local_socket::Fd socket;
  static std::unique_ptr<Channel> join(const std::filesystem::path& path) {
    local_socket::Fd socket = local_socket::connect_to(path);
    if (!socket) return nullptr;
    auto channel = std::make_unique<Channel>();
    channel->socket = std::move(socket);
    return channel;
  }
  bool write(std::string_view bytes) const { return local_socket::write_all(socket.get(), bytes); }
  bool read(std::span<char> out, std::chrono::milliseconds timeout) const {
    return local_socket::read_exact(socket.get(), out, timeout);
  }
};

#endif

// --- Présentation et commandes ---

DiscordIpc::DiscordIpc() = default;
DiscordIpc::~DiscordIpc() = default;

bool DiscordIpc::is_open() const {
  return channel_ != nullptr;
}

void DiscordIpc::close() {
  if (channel_) channel_->write(discord_frame(DiscordOp::Close, "{}"));
  channel_.reset();
}

std::vector<std::filesystem::path> discord_ipc_paths() {
#ifdef _WIN32
  return discord_ipc_paths({});
#else
  const char* runtime = std::getenv("XDG_RUNTIME_DIR");  // env: système
  return discord_ipc_paths(runtime != nullptr && *runtime != '\0' ? std::filesystem::path(runtime) : "/tmp");
#endif
}

std::expected<void, Refusal> DiscordIpc::open(std::string_view client_id,
                                              std::span<const std::filesystem::path> paths) {
  close();
  for (const std::filesystem::path& path : paths) {
    channel_ = Channel::join(path);
    if (channel_) break;
  }
  if (!channel_) return std::unexpected(gone("l'application ne tourne pas"));
  const std::string hello = std::format(R"({{"v":1,"client_id":{}}})", json_quoted(client_id));
  if (!channel_->write(discord_frame(DiscordOp::Handshake, hello))) {
    channel_.reset();
    return std::unexpected(gone("présentation refusée"));
  }
  auto answer = receive();
  if (!answer) return std::unexpected(std::move(answer.error()));
  if (json_string(answer->second, "evt") != "READY") {
    channel_.reset();
    return std::unexpected(gone(std::format("présentation refusée : {}", answer->second)));
  }
  return {};
}

std::expected<std::string, Refusal> DiscordIpc::command(std::string_view json) {
  if (!channel_) return std::unexpected(gone("pas de canal"));
  if (!channel_->write(discord_frame(DiscordOp::Frame, json))) {
    channel_.reset();
    return std::unexpected(gone("canal fermé"));
  }
  auto answer = receive();
  if (!answer) return std::unexpected(std::move(answer.error()));
  return std::move(answer->second);
}

// La réponse suivante ; les PING de Discord reçoivent leur PONG en chemin.
std::expected<std::pair<std::uint32_t, std::string>, Refusal> DiscordIpc::receive() {
  while (channel_) {
    std::array<char, 8> head{};
    if (!channel_->read(head, kAnswerWait)) break;
    const DiscordHeader header = discord_header(std::string_view(head.data(), head.size()));
    if (header.length > kLongestAnswer) break;
    std::string body(header.length, '\0');
    if (!channel_->read(body, kAnswerWait)) break;
    if (header.op == static_cast<std::uint32_t>(DiscordOp::Ping)) {
      channel_->write(discord_frame(DiscordOp::Pong, body));
      continue;
    }
    if (header.op == static_cast<std::uint32_t>(DiscordOp::Close)) {
      channel_.reset();
      return std::unexpected(gone(std::format("canal fermé par Discord : {}", body)));
    }
    return std::pair{header.op, std::move(body)};
  }
  channel_.reset();
  return std::unexpected(gone("pas de réponse"));
}

}  // namespace kirari::app::play
