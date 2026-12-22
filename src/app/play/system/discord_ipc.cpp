// The local channel to the Discord application (discord_ipc.h).
#include "app/play/system/discord_ipc.h"

#include <algorithm>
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

constexpr int kSlots = 10;                              // discord-ipc-0 to discord-ipc-9
constexpr std::chrono::milliseconds kAnswerWait{2000};  // one answer from Discord, at most
constexpr std::uint32_t kLongestAnswer = 1U << 20U;     // longer: not Discord, the channel closes
constexpr int kMostPings = 8;                           // PINGs answered while one answer is awaited
constexpr std::size_t kLoggedBytes = 200;               // of a refusal's body, in the log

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
  return Refusal{RefusalCode::TrackUnavailable, std::format("Discord: {}", why)};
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
  // The native package, then Flatpak and Snap, which put their socket in a subfolder.
  const std::array<std::filesystem::path, 3> places{
      runtime_dir, runtime_dir / "app" / "com.discordapp.Discord", runtime_dir / "snap.discord"};
  for (const std::filesystem::path& place : places)
    for (int n = 0; n < kSlots; ++n) out.push_back(place / std::format("discord-ipc-{}", n));
#endif
  return out;
}

// --- The channel, by system ---

#ifdef _WIN32

namespace {
constexpr std::chrono::milliseconds kWriteWait{2000};  // one frame written, at most (as under Linux)
}  // namespace

struct DiscordIpc::Channel {
  HANDLE pipe = INVALID_HANDLE_VALUE;
  Channel() = default;
  Channel(const Channel&) = delete;
  Channel& operator=(const Channel&) = delete;
  ~Channel() {
    if (pipe != INVALID_HANDLE_VALUE) CloseHandle(pipe);
  }
  static std::unique_ptr<Channel> join(const std::filesystem::path& path) {
    // Overlapped: WriteFile and ReadFile get a timeout, as the socket has under Linux. A frozen Discord with
    // a full pipe does not hold the thread, nor the player's closing that joins it.
    const HANDLE pipe = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                    FILE_FLAG_OVERLAPPED, nullptr);
    if (pipe == INVALID_HANDLE_VALUE) return nullptr;
    auto channel = std::make_unique<Channel>();
    channel->pipe = pipe;
    return channel;
  }
  // One write (from) or read (into) within timeout; the bytes it moved, or 0 on failure (the operation is
  // then cancelled).
  DWORD transfer(const char* from, char* into, DWORD size, std::chrono::milliseconds timeout) const {
    OVERLAPPED io{};
    io.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (io.hEvent == nullptr) return 0;
    const BOOL started = from != nullptr ? WriteFile(pipe, from, size, nullptr, &io)
                                         : ReadFile(pipe, into, size, nullptr, &io);
    DWORD moved = 0;
    if (started != 0 || GetLastError() == ERROR_IO_PENDING) {
      if (WaitForSingleObject(io.hEvent, static_cast<DWORD>(timeout.count())) == WAIT_OBJECT_0) {
        if (GetOverlappedResult(pipe, &io, &moved, FALSE) == 0) moved = 0;
      } else {
        CancelIoEx(pipe, &io);
        GetOverlappedResult(pipe, &io, &moved, TRUE);  // the buffer stays ours until the cancel completes
        moved = 0;
      }
    }
    CloseHandle(io.hEvent);
    return moved;
  }
  bool write(std::string_view bytes) const {
    const auto deadline = std::chrono::steady_clock::now() + kWriteWait;
    while (!bytes.empty()) {
      const auto left =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
      if (left.count() <= 0) return false;
      const DWORD sent = transfer(bytes.data(), nullptr, static_cast<DWORD>(bytes.size()), left);
      if (sent == 0) return false;
      bytes.remove_prefix(sent);
    }
    return true;
  }
  // We wait for bytes to be there (PeekNamedPipe), then read them.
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
      const DWORD wanted = std::min<DWORD>(ready, static_cast<DWORD>(out.size()));
      const DWORD got = transfer(nullptr, out.data(), wanted, kWriteWait);
      if (got == 0) return false;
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

// --- Handshake and commands ---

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
  // Not /tmp without it: another account could create discord-ipc-0 there and read the episode watched.
  const char* runtime = std::getenv("XDG_RUNTIME_DIR");  // env: system
  if (runtime == nullptr || *runtime == '\0') return {};
  return discord_ipc_paths(std::filesystem::path(runtime));
#endif
}

std::expected<void, Refusal> DiscordIpc::open(std::string_view client_id,
                                              std::span<const std::filesystem::path> paths) {
  close();
  for (const std::filesystem::path& path : paths) {
    channel_ = Channel::join(path);
    if (channel_) break;
  }
  if (!channel_) return std::unexpected(gone("the application is not running"));
  const std::string hello = std::format(R"({{"v":1,"client_id":{}}})", json_quoted(client_id));
  if (!channel_->write(discord_frame(DiscordOp::Handshake, hello))) {
    channel_.reset();
    return std::unexpected(gone("presence refused"));
  }
  auto answer = receive();
  if (!answer) return std::unexpected(std::move(answer.error()));
  if (json_string(answer->second, "evt") != "READY") {
    channel_.reset();
    return std::unexpected(gone(std::format("presence refused: {}", answer->second.substr(0, kLoggedBytes))));
  }
  return {};
}

std::expected<std::string, Refusal> DiscordIpc::command(std::string_view json) {
  if (!channel_) return std::unexpected(gone("no channel"));
  if (!channel_->write(discord_frame(DiscordOp::Frame, json))) {
    channel_.reset();
    return std::unexpected(gone("channel closed"));
  }
  auto answer = receive();
  if (!answer) return std::unexpected(std::move(answer.error()));
  return std::move(answer->second);
}

// The next answer; Discord's PINGs get their PONG along the way. The whole answer, PINGs included, fits in
// kAnswerWait: a peer that trickles bytes or PINGs without end does not hold the thread, nor the player's
// closing that joins it.
std::expected<std::pair<std::uint32_t, std::string>, Refusal> DiscordIpc::receive() {
  const auto deadline = std::chrono::steady_clock::now() + kAnswerWait;
  const auto left = [&] {
    return std::max(std::chrono::milliseconds(0), std::chrono::duration_cast<std::chrono::milliseconds>(
                                                      deadline - std::chrono::steady_clock::now()));
  };
  for (int pings = 0; channel_ && pings <= kMostPings; ++pings) {
    std::array<char, 8> head{};
    if (!channel_->read(head, left())) break;
    const DiscordHeader header = discord_header(std::string_view(head.data(), head.size()));
    if (header.length > kLongestAnswer) break;
    std::string body(header.length, '\0');
    if (!channel_->read(body, left())) break;
    if (header.op == static_cast<std::uint32_t>(DiscordOp::Ping)) {
      channel_->write(discord_frame(DiscordOp::Pong, body));
      continue;
    }
    if (header.op == static_cast<std::uint32_t>(DiscordOp::Close)) {
      channel_.reset();
      return std::unexpected(
          gone(std::format("channel closed by Discord: {}", body.substr(0, kLoggedBytes))));
    }
    return std::pair{header.op, std::move(body)};
  }
  channel_.reset();
  return std::unexpected(gone("no answer"));
}

}  // namespace kirari::app::play
