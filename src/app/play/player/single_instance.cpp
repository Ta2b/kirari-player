// A single player per settings folder: the contract and the protocol are in single_instance.h; here, the
// message, its handover to SDL, then the named pipe (Windows) or the Unix socket (elsewhere).
#include "app/play/player/single_instance.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_timer.h>

#include "app/play/player/opened_together.h"
#include "app/play/player/options.h"
#include "app/play/system/unix_socket.h"
#include "app/play/ui/home_screen.h"
#include "core/fnv1a.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- Message and handover to SDL ---

namespace {

constexpr std::size_t kMaxMessage = std::size_t{64} * 1024;
constexpr std::string_view kAck = "ok\n";
// The answer of a player leaving its loop: the sender waits for the channel and takes it.
constexpr std::string_view kClosing = "closing\n";
constexpr auto kAckWait = std::chrono::seconds(3);
constexpr auto kSlice = std::chrono::milliseconds(100);
constexpr auto kClosingRetry = std::chrono::milliseconds(250);
// A client's whole message, Linux and Windows: a client that sends a byte now and then holds neither the
// thread nor the closing that joins it.
constexpr auto kReadLimit = std::chrono::seconds(2);

constexpr std::string_view kActivationPrefix = "activation=";

// The read stops there; message_ended tells a whole message from one cut by the size limit or a silent
// sender, which is not acknowledged: the sender then opens its own window instead of losing the files left
// out.
bool message_ended(std::string_view message) {
  return message == "\n" || message.ends_with("\n\n");
}
bool message_complete(std::string_view message) {
  return message_ended(message) || message.size() >= kMaxMessage;
}

// Cut: the connection ended without a byte of answer.
enum class Answer : std::uint8_t { Acked, Closing, Cut, Silent };

Answer answer_of(std::string_view reply) {
  if (reply == kAck) return Answer::Acked;
  if (reply == kClosing) return Answer::Closing;
  return Answer::Silent;
}

// What a launch does after an answer other than "ok".
struct ClaimWait {
  std::chrono::steady_clock::time_point until = std::chrono::steady_clock::now() + kTakeOverWait;
  bool leaving = false;  // the open player answered "closing", or cut the connection
};

// Waits, then says that this launch claims again; or the reason it starts alone (InstanceClaim::alone).
std::expected<void, std::string> wait_to_claim_again(ClaimWait& wait, Answer answer) {
  // Cut: the listener was being destroyed. The next holder may cut too, one that restarts at once on the
  // files an update has just put in place. A player that leaves may also stop answering: only silence from
  // the start is a frozen player.
  if (!wait.leaving && answer == Answer::Silent)
    return std::unexpected("the open player does not answer, this launch starts alone");
  if (std::chrono::steady_clock::now() >= wait.until)
    return std::unexpected("the open player is still closing, this launch starts alone");
  if (!wait.leaving)
    log_channel("app")->info("instance: the open player is closing, waiting for it to let the channel go");
  wait.leaving = true;
  std::this_thread::sleep_for(kClosingRetry);
  return {};
}

InstanceClaim starts_alone(std::string reason) {
  return {.forwarded = false, .listener = nullptr, .alone = std::move(reason)};
}

constexpr std::string_view kStillHeld = "channel still held after the restart, this launch starts alone";
constexpr std::string_view kNoThread = "no thread to listen, no single instance";

// Whether the listener still takes files. mark_instance_closing() sets it under the same lock as the
// handover: a file is either in SDL's queue before the player leaves its loop, or answered "closing".
struct ClosingState {
  std::mutex mutex;
  bool closing = false;      // under mutex
  bool relaunching = false;  // under mutex: the files go to g_kept
};

// The latest listener of the process (one in the player; the tests open several in turn).
std::mutex g_closing_mutex;             // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
std::weak_ptr<ClosingState> g_closing;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

struct KeptFile {
  std::string path;
  std::uint64_t at_ns = 0;  // its arrival, on SDL's clock
};

// The files kept for the relaunched player, taken once the listener has stopped (take_left_files).
std::mutex g_kept_mutex;       // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
std::vector<KeptFile> g_kept;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

std::shared_ptr<ClosingState> register_closing_state() {
  auto state = std::make_shared<ClosingState>();
  const std::scoped_lock lock(g_closing_mutex);
  g_closing = state;
  return state;
}

std::shared_ptr<ClosingState> closing_state() {
  const std::scoped_lock lock(g_closing_mutex);
  return g_closing.lock();
}

// By content: a SDL that copies the strings of a pushed event gives back another pointer.
bool comes_from(const SDL_Event& drop, std::string_view source) {
  return drop.drop.source != nullptr && std::string_view(drop.drop.source) == source;
}

// When the user closed the window, for a closing still in SDL's queue: a wait looks at it without taking it
// (window_close_requested, pumped_task.h). 0 without one.
std::uint64_t closed_at_ns() {
  std::uint64_t first = 0;
  SDL_Event event{};
  for (const SDL_EventType type : {SDL_EVENT_WINDOW_CLOSE_REQUESTED, SDL_EVENT_QUIT})
    if (SDL_PeepEvents(&event, 1, SDL_PEEKEVENT, type, type) == 1)
      first = first == 0 ? event.common.timestamp : std::min(first, event.common.timestamp);
  return first;
}

}  // namespace

void mark_instance_closing() {
  const std::shared_ptr<ClosingState> state = closing_state();
  if (state == nullptr) return;
  const std::scoped_lock lock(state->mutex);
  if (!state->closing)
    log_channel("app")->info("instance: closing, files from other launches are {}",
                             state->relaunching ? "kept for the restart" : "refused");
  state->closing = true;
}

void keep_files_for_relaunch() {
  // Before SDL_Init, its clock starts at the first reading: here, so that a file that comes much later does
  // not pass for one of the launch's gesture (opened_together.h).
  static_cast<void>(SDL_GetTicksNS());
  const std::shared_ptr<ClosingState> state = closing_state();
  if (state == nullptr) return;
  const std::scoped_lock lock(state->mutex);
  state->relaunching = true;
}

std::vector<std::string> take_left_files(bool after_closing) {
  if (const std::shared_ptr<ClosingState> state = closing_state(); state != nullptr) {
    const std::scoped_lock lock(state->mutex);
    state->relaunching = false;
    state->closing = true;
  }
  std::vector<std::string> files;
  const std::uint64_t from_ns = after_closing ? closed_at_ns() : 0;
  const auto left = [&files, from_ns](std::string_view file, std::uint64_t at_ns) {
    const std::filesystem::path path = core::path_from_utf8(file);
    const bool late = at_ns >= from_ns;
    if (drop_kind(path) != DropKind::Video) {
      if (late) files.emplace_back(file);
    } else if (const auto opened = opens_now(path, at_ns);
               opened && late) {  // an early one still leads others
      files.push_back(core::to_utf8(*opened));
    }
  };
  SDL_Event event{};
  while (SDL_PeepEvents(&event, 1, SDL_GETEVENT, SDL_EVENT_DROP_FILE, SDL_EVENT_DROP_FILE) == 1) {
    if (after_closing && !comes_from(event, kForwardedDrop)) continue;
    if (event.drop.data != nullptr && *event.drop.data != '\0') left(event.drop.data, event.common.timestamp);
  }
  const std::scoped_lock lock(g_kept_mutex);
  for (const KeptFile& kept : std::exchange(g_kept, {})) left(kept.path, kept.at_ns);
  return files;
}

namespace {

// The last activation token received, taken by the window (raise_for_forwarded): process state, under a
// mutex.
std::mutex g_activation_mutex;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
std::string g_activation;       // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

}  // namespace

std::string take_forwarded_activation() {
  const std::scoped_lock lock(g_activation_mutex);
  return std::exchange(g_activation, {});
}

namespace {

// The forwarded drops still in SDL's queue, at most `held`; `held` if the queue holds too many to count them
// (nothing will then be freed).
std::size_t forwarded_in_queue(std::size_t held) {
  if (held == 0) return 0;
  std::vector<SDL_Event> queued(held + 256);
  const int got = SDL_PeepEvents(queued.data(), static_cast<int>(queued.size()), SDL_PEEKEVENT,
                                 SDL_EVENT_DROP_FILE, SDL_EVENT_DROP_FILE);
  if (got < 0 || static_cast<std::size_t>(got) == queued.size()) return held;
  const auto ours = std::ranges::count_if(
      std::span(queued).first(static_cast<std::size_t>(got)),
      [](const SDL_Event& e) { return comes_from(e, kForwardedDrop) || comes_from(e, kWaitedDrop); });
  return std::min(held, static_cast<std::size_t>(ours));
}

}  // namespace

// The received files go into SDL's queue like a drag and drop; SDL keeps the pointer until the event is read,
// so the texts stay here (a few paths per session).
bool push_forwarded_files(const std::vector<std::string>& files, std::string_view activation_token,
                          std::string_view source) {
  if (!activation_token.empty()) {
    const std::scoped_lock lock(g_activation_mutex);
    g_activation = activation_token;
  }
  static std::mutex mutex;
  static std::deque<std::string> held;
  const std::scoped_lock lock(mutex);
  // Without a file (the icon launched again), an empty drop: the window comes to the front, nothing opens.
  const std::vector<std::string> dropped = files.empty() ? std::vector<std::string>{std::string()} : files;
  bool all = true;
  // SDL does not copy the string: a text whose event is still waiting in the queue stays kept, whatever the
  // number of messages arrived before the read (a season through "Open with", two launches during a pumped
  // wait). The queue is in order: those texts are the last ones pushed. Beyond that, a margin of 64 for an
  // event pulled but not yet read. deque does not move the other elements when removing the first, their
  // pointers stay valid.
  constexpr std::size_t kHeldFiles = 64;
  const std::size_t queued = forwarded_in_queue(held.size());
  while (held.size() > queued + kHeldFiles) held.pop_front();
  for (const std::string& file : dropped) {
    held.push_back(file);
    SDL_Event drop{};
    drop.type = SDL_EVENT_DROP_FILE;
    drop.drop.source = source.data();  // a literal, ended by a zero
    drop.drop.data = held.back().c_str();
    if (SDL_PushEvent(&drop)) continue;
    all = false;
    const auto log = log_channel("app");
    log->warn("instance: received file lost ({})", SDL_GetError());
  }
  return all;
}

namespace {

// Hands the files to SDL then answers the launch that sends them: "ok" only once the files are in the queue,
// otherwise it opens its own window. A player still starting (SDL not ready before the end of the wait on the
// other side) answers at once and hands the files over afterwards. A player leaving its loop answers
// "closing": nobody would read the queue any more (SDL_Quit empties it). One that leaves to start again keeps
// the files for the player that comes back, those it acknowledged before SDL started too.
template <class Reply>
void hand_over(std::string_view message, ClosingState& closing, const std::stop_token& stop, Reply reply) {
  const std::vector<std::string> files = instance_message_files(message);
  const std::string token = instance_message_token(message);
  const auto log = log_channel("app");
  const auto received = [&] {
    log->info("instance: {} file(s) received from another launch{}", files.size(),
              token.empty() ? "" : ", with an activation token");
  };
  const auto kept = [&] {
    const std::scoped_lock lock(closing.mutex);
    if (!closing.relaunching) return false;
    const std::scoped_lock keeping(g_kept_mutex);
    for (const std::string& file : files) g_kept.push_back({.path = file, .at_ns = SDL_GetTicksNS()});
    return true;
  };
  // Asked during the wait too: videos opened with one gesture are told by their dates (opened_together.h),
  // and one kept only after the wait would no longer be of the gesture.
  const auto until = std::chrono::steady_clock::now() + kAckWait / 2;
  do {
    if (kept()) {
      received();
      reply(kAck);
      return;
    }
    if (SDL_WasInit(SDL_INIT_EVENTS) != 0) break;
    std::this_thread::sleep_for(kSlice);
  } while (!stop.stop_requested() && std::chrono::steady_clock::now() < until);
  bool leaving = false;
  bool pushed = false;
  if (SDL_WasInit(SDL_INIT_EVENTS) != 0) {
    {
      const std::scoped_lock lock(closing.mutex);
      leaving = closing.closing;
      if (!leaving) {
        received();
        pushed = push_forwarded_files(files, token);
      }
    }
    if (leaving) {
      // Debug only: the other launch asks again every kClosingRetry until the channel goes.
      log->debug("instance: closing, {} file(s) left to the other launch", files.size());
      reply(kClosing);
    } else if (pushed) {
      reply(kAck);
    }
    return;
  }
  received();
  reply(kAck);
  while (SDL_WasInit(SDL_INIT_EVENTS) == 0) {
    const bool ended = stop.stop_requested();  // before kept: a player that starts again says so, then stops
    if (kept() || ended) return;
    std::this_thread::sleep_for(kSlice);
  }
  push_forwarded_files(files, token);
}

}  // namespace

bool shares_instance(std::span<const std::string_view> args) {
  // The options of everyday use, a shortcut or a .desktop entry ("kirari --fullscreen"): the launch stays the
  // user's player, with its crash watch, its updates and its HDR restore. A relaunch shares too. So do the
  // diagnostic options support asks for (docs/support.md: "kirari --log-debug") and the measurement asked of
  // testers (README: "--debug --vk-autotune --stats=…"): the session they reproduce must be written to
  // kirari.log, with its crash mark. A removed option does nothing, here either.
  constexpr std::array kShared{std::string_view("--fullscreen"),
                               std::string_view("--window"),
                               std::string_view("--mute"),
                               std::string_view("--start"),
                               std::string_view("--no-resume"),
                               std::string_view("--relaunched"),
                               std::string_view("--log-debug"),
                               std::string_view("--debug"),
                               std::string_view("--sdr"),
                               std::string_view("--software-gpu"),
                               std::string_view("--no-kernel-check"),
                               std::string_view("--vk-autotune"),
                               std::string_view("--stats")};
  for (const std::string_view arg : args) {
    if (arg == "--") break;  // files only after it
    if (!arg.starts_with("--")) continue;
    if (!retired_option(arg).empty()) continue;
    if (!std::ranges::contains(kShared, arg.substr(0, arg.find('=')))) return false;
  }
  return true;
}

std::string instance_key(const std::filesystem::path& settings_dir) {
  const std::string dir = core::to_utf8(settings_dir);
  return std::format("kirari-{:016x}", core::fnv1a(std::as_bytes(std::span(dir))));
}

std::string instance_message(const std::vector<std::string>& files, std::string_view activation_token) {
  std::string message;
  for (const std::string& file : files) {
    if (file.empty() || file.find('\n') != std::string::npos) continue;
    message += file;
    message += '\n';
  }
  message += '\n';
  // The token after the empty line: an older player reads the files up to it and ignores the rest, which also
  // ends with an empty line.
  if (!activation_token.empty() && activation_token.find('\n') == std::string_view::npos) {
    message += kActivationPrefix;
    message += activation_token;
    message += "\n\n";
  }
  return message;
}

std::string instance_message_token(std::string_view message) {
  // Skip the file lines and the empty line that ends them.
  while (!message.empty()) {
    const std::size_t end = message.find('\n');
    if (end == std::string_view::npos) return {};
    message.remove_prefix(end + 1);
    if (end == 0) break;
  }
  if (!message.starts_with(kActivationPrefix)) return {};
  message.remove_prefix(kActivationPrefix.size());
  const std::size_t end = message.find('\n');
  if (end == std::string_view::npos) return {};  // token cut: ignored
  return std::string(message.substr(0, end));
}

std::vector<std::string> instance_message_files(std::string_view message) {
  std::vector<std::string> files;
  while (!message.empty()) {
    const std::size_t end = message.find('\n');
    if (end == std::string_view::npos || end == 0) break;  // line cut or empty line: the end
    files.emplace_back(message.substr(0, end));
    message.remove_prefix(end + 1);
  }
  return files;
}

// --- Windows: named pipe ---

#ifdef _WIN32

namespace {

std::wstring pipe_name(std::string_view key) {
  std::wstring name = L"\\\\.\\pipe\\";
  for (const char c : key) name += static_cast<wchar_t>(c);  // ASCII: "kirari-" and digits
  return name;
}

}  // namespace

class InstanceListener {
 public:
  InstanceListener(HANDLE pipe, std::wstring name)
      : pipe_(pipe), name_(std::move(name)), closing_(register_closing_state()) {}
  InstanceListener(const InstanceListener&) = delete;
  InstanceListener& operator=(const InstanceListener&) = delete;
  ~InstanceListener() {
    if (thread_.joinable()) {
      thread_.request_stop();
      // ConnectNamedPipe waits for a client: this launch connects to it itself to release it. The thread may
      // be between DisconnectNamedPipe and ConnectNamedPipe (ERROR_PIPE_BUSY here, then an endless wait
      // there): retried until it exits, with CancelSynchronousIo which breaks the blocked call.
      constexpr int kReleaseAttempts = 300;  // 3 s
      for (int attempt = 0; attempt < kReleaseAttempts && !served_.load(std::memory_order_acquire);
           ++attempt) {
        CancelSynchronousIo(static_cast<HANDLE>(thread_.native_handle()));
        HANDLE self =
            CreateFileW(name_.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (self != INVALID_HANDLE_VALUE) CloseHandle(self);
        if (!served_.load(std::memory_order_acquire))
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      thread_.join();
    }
    CloseHandle(pipe_);
  }

  // False without a thread: nobody would serve the pipe, each launch would wait for its acknowledgement.
  bool start() {
    auto started = start_thread("instance", ThreadReport([](const Refusal& refusal) {
                                  const auto log = log_channel("app");
                                  log->warn("instance: {}", refusal.detail);
                                }),
                                [this](const std::stop_token& stop, const ThreadReport&) {
                                  serve(stop);
                                  served_.store(true, std::memory_order_release);
                                });
    if (!started) return false;
    thread_ = std::move(*started);
    return true;
  }

 private:
  void serve(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      if (ConnectNamedPipe(pipe_, nullptr) == 0) {
        const DWORD error = GetLastError();
        if (error != ERROR_PIPE_CONNECTED) {
          // ERROR_NO_DATA (a client that came then left) and any other error: the pipe disconnects before the
          // next attempt, otherwise each ConnectNamedPipe returns the same error and listening is dead.
          DisconnectNamedPipe(pipe_);
          if (error != last_error_) log_channel("app")->info("instance: ConnectNamedPipe, error {}", error);
          last_error_ = error;
          std::this_thread::sleep_for(kSlice);
          continue;
        }
      }
      last_error_ = 0;
      if (stop.stop_requested()) break;
      const std::string message = read_message(stop);
      // Empty: a relaunched player that checks whether the pipe is free. Cut: not acknowledged.
      if (!message.empty() && !message_ended(message))
        log_channel("app")->warn("instance: message of {} bytes cut, not acknowledged", message.size());
      if (!message_ended(message)) {
        DisconnectNamedPipe(pipe_);
        continue;
      }
      bool replied = false;
      hand_over(message, *closing_, stop, [&](std::string_view answer) {
        DWORD written = 0;
        WriteFile(pipe_, answer.data(), static_cast<DWORD>(answer.size()), &written, nullptr);
        wait_client_gone(stop);
        DisconnectNamedPipe(pipe_);
        replied = true;
      });
      if (!replied) DisconnectNamedPipe(pipe_);
    }
  }

  // DisconnectNamedPipe drops what the client has not read yet: the answer stays until the client closes its
  // end after reading it, at most kAckWait. FlushFileBuffers would wait without limit for a frozen client,
  // and the destructor would join this thread forever.
  void wait_client_gone(const std::stop_token& stop) const {
    const auto until = std::chrono::steady_clock::now() + kAckWait;
    DWORD available = 0;
    while (!stop.stop_requested() && std::chrono::steady_clock::now() < until &&
           PeekNamedPipe(pipe_, nullptr, 0, nullptr, &available, nullptr) != 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  // A client's message, read without a blocking ReadFile: only what PeekNamedPipe says is available, at most
  // kReadLimit, as under Linux. A connected client that stays silent blocks neither this thread nor the
  // destruction that joins it.
  std::string read_message(const std::stop_token& stop) const {
    std::string message;
    std::array<char, 4096> chunk{};
    const auto until = std::chrono::steady_clock::now() + kReadLimit;
    while (!message_complete(message) && !stop.stop_requested() && std::chrono::steady_clock::now() < until) {
      DWORD available = 0;
      if (PeekNamedPipe(pipe_, nullptr, 0, nullptr, &available, nullptr) == 0) break;  // client gone
      if (available == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        continue;
      }
      DWORD read = 0;
      const DWORD wanted = std::min(available, static_cast<DWORD>(chunk.size()));
      if (ReadFile(pipe_, chunk.data(), wanted, &read, nullptr) == 0 || read == 0) break;
      message.append(chunk.data(), read);
    }
    return message;
  }

  HANDLE pipe_;
  DWORD last_error_ = 0;  // the last ConnectNamedPipe error logged
  std::wstring name_;
  std::shared_ptr<ClosingState> closing_;
  std::atomic<bool> served_{false};  // serve has returned
  std::jthread thread_;
};

namespace {

// The answer of the player holding the pipe. The pipe has a single instance, served one launch at a time: a
// season opened from Explorer starts a launch per file, and every release of the pipe wakes all of them for
// one winner. Each one keeps trying while the pipe is busy, up to kTakeOverWait, as the Unix socket's queue
// waits; a fixed count of attempts let the losers start their own window.
Answer send_files(const std::wstring& name, const std::string& message) {
  HANDLE pipe = INVALID_HANDLE_VALUE;
  const auto busy_until = std::chrono::steady_clock::now() + kTakeOverWait;
  for (;;) {
    pipe = CreateFileW(name.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (pipe != INVALID_HANDLE_VALUE || GetLastError() != ERROR_PIPE_BUSY) break;
    const auto left =
        std::chrono::duration_cast<std::chrono::milliseconds>(busy_until - std::chrono::steady_clock::now());
    if (left.count() <= 0) break;
    if (WaitNamedPipeW(name.c_str(), static_cast<DWORD>(std::min<std::int64_t>(left.count(), 1000))) == 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  // Gone since this launch failed to take it: its player has just let it go.
  if (pipe == INVALID_HANDLE_VALUE)
    return GetLastError() == ERROR_FILE_NOT_FOUND ? Answer::Cut : Answer::Silent;
  AllowSetForegroundWindow(ASFW_ANY);  // the first player's window can come to the front
  DWORD written = 0;
  const bool sent =
      WriteFile(pipe, message.data(), static_cast<DWORD>(message.size()), &written, nullptr) != 0 &&
      written == message.size();
  // The acknowledgement, without a blocking read: a frozen first player does not hold this one up.
  std::string reply;
  bool ended = !sent;
  const auto until = std::chrono::steady_clock::now() + kAckWait;
  while (!ended && !reply.ends_with('\n') && std::chrono::steady_clock::now() < until) {
    DWORD available = 0;
    if (PeekNamedPipe(pipe, nullptr, 0, nullptr, &available, nullptr) == 0) {
      ended = true;
      break;
    }
    if (available == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      continue;
    }
    std::array<char, 16> chunk{};
    DWORD read = 0;
    if (ReadFile(pipe, chunk.data(), static_cast<DWORD>(chunk.size()), &read, nullptr) == 0) {
      ended = true;
      break;
    }
    reply.append(chunk.data(), read);
  }
  CloseHandle(pipe);
  return ended && reply.empty() ? Answer::Cut : answer_of(reply);
}

// The pipe taken by this launch (a claim with its listener), given up (an empty claim), or held by another
// player (nothing: the files go to it).
std::optional<InstanceClaim> take_pipe(const std::wstring& name, bool take_over,
                                       std::chrono::steady_clock::time_point until) {
  const auto old_gone = std::chrono::steady_clock::now() + kOldPlayerWait;
  for (;;) {
    HANDLE pipe =
        CreateNamedPipeW(name.c_str(), PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
                         PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1,
                         4096, 4096, 0, nullptr);
    if (pipe != INVALID_HANDLE_VALUE) {
      auto listener = std::make_shared<InstanceListener>(pipe, name);
      if (!listener->start()) return starts_alone(std::string(kNoThread));
      return InstanceClaim{.forwarded = false, .listener = std::move(listener), .alone = {}};
    }
    // A pipe already held: ERROR_ACCESS_DENIED (FILE_FLAG_FIRST_PIPE_INSTANCE), or ERROR_PIPE_BUSY when its
    // only instance is taken (nMaxInstances = 1).
    if (const DWORD error = GetLastError(); error != ERROR_ACCESS_DENIED && error != ERROR_PIPE_BUSY)
      return starts_alone(std::format("pipe impossible (error {}), no single instance", error));
    if (!take_over) return std::nullopt;
    // The frozen player that has just relaunched this one still holds the pipe; it exits shortly.
    if (std::chrono::steady_clock::now() >= old_gone &&
        send_files(name, instance_message({})) == Answer::Acked)
      return InstanceClaim{.forwarded = true, .listener = nullptr, .alone = {}};
    if (std::chrono::steady_clock::now() >= until) return starts_alone(std::string(kStillHeld));
    std::this_thread::sleep_for(kSlice);
  }
}

}  // namespace

InstanceClaim claim_instance(const std::filesystem::path& /*channel_dir*/, std::string_view key,
                             const std::vector<std::string>& files, bool take_over) {
  try {
    const std::wstring name = pipe_name(key);
    for (ClaimWait wait;;) {
      if (std::optional<InstanceClaim> taken = take_pipe(name, take_over, wait.until))
        return std::move(*taken);
      const Answer answer = send_files(name, instance_message(files));
      if (answer == Answer::Acked) return {.forwarded = true, .listener = nullptr, .alone = {}};
      if (auto again = wait_to_claim_again(wait, answer); !again)
        return starts_alone(std::move(again.error()));
    }
  } catch (...) {  // NOLINT(bugprone-empty-catch): without a single instance, the player starts anyway
  }
  return {};
}

#else

// --- POSIX: Unix socket ---

using namespace local_socket;  // Fd, unix_socket, socket_address… (unix_socket.h)

class InstanceListener {
 public:
  InstanceListener(Fd socket, std::filesystem::path path)
      : socket_(std::move(socket)), path_(std::move(path)), closing_(register_closing_state()) {}
  InstanceListener(const InstanceListener&) = delete;
  InstanceListener& operator=(const InstanceListener&) = delete;
  ~InstanceListener() {
    if (thread_.joinable()) {
      thread_.request_stop();
      thread_.join();
    }
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  // False without a thread: nobody would answer on the socket.
  bool start() {
    auto started = start_thread("instance", ThreadReport([](const Refusal& refusal) {
                                  const auto log = log_channel("app");
                                  log->warn("instance: {}", refusal.detail);
                                }),
                                [this](const std::stop_token& stop, const ThreadReport&) { serve(stop); });
    if (!started) return false;
    thread_ = std::move(*started);
    return true;
  }

 private:
  void serve(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      if (!wait_readable(socket_.get(), kSlice)) continue;
      const Fd client(::accept(socket_.get(), nullptr, nullptr));
      if (!client) continue;
      std::string message;
      std::array<char, 4096> chunk{};
      const auto until = std::chrono::steady_clock::now() + kReadLimit;
      while (!message_complete(message) && !stop.stop_requested()) {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
        if (left.count() <= 0) break;
        if (!wait_readable(client.get(), std::min(left, std::chrono::milliseconds(kSlice)))) continue;
        const ssize_t got = ::recv(client.get(), chunk.data(), chunk.size(), 0);
        if (got <= 0) break;
        message.append(chunk.data(), static_cast<std::size_t>(got));
      }
      if (stop.stop_requested()) return;
      if (message.empty()) continue;  // a relaunched player that checks whether the pipe is free
      if (!message_ended(message)) {
        log_channel("app")->warn("instance: message of {} bytes cut, not acknowledged", message.size());
        continue;
      }
      hand_over(message, *closing_, stop, [&](std::string_view answer) { write_all(client.get(), answer); });
    }
  }

  Fd socket_;
  std::filesystem::path path_;
  std::shared_ptr<ClosingState> closing_;
  std::jthread thread_;
};

namespace {

// The activation token the launcher (file manager, menu) gives this launch: a window of this process will not
// have one, it is the open player that uses it.
std::string launcher_activation_token() {
  const char* token = std::getenv("XDG_ACTIVATION_TOKEN");  // env: system
  return token != nullptr ? std::string(token) : std::string();
}

// The answer of the player holding the socket.
Answer send_files(int fd, const std::string& message) {
  if (!write_all(fd, message)) return Answer::Cut;
  std::string reply;
  bool ended = false;
  std::array<char, 16> chunk{};
  const auto until = std::chrono::steady_clock::now() + kAckWait;
  while (!reply.ends_with('\n') && std::chrono::steady_clock::now() < until) {
    if (!wait_readable(fd, std::chrono::duration_cast<std::chrono::milliseconds>(
                               until - std::chrono::steady_clock::now())))
      break;
    const ssize_t got = ::recv(fd, chunk.data(), chunk.size(), 0);
    if (got <= 0) {
      ended = true;
      break;
    }
    reply.append(chunk.data(), static_cast<std::size_t>(got));
  }
  return ended && reply.empty() ? Answer::Cut : answer_of(reply);
}

// One claim under the lock: the channel taken, the files handed over, or the launch starts alone. Another
// answer than "ok" from the open player: the caller claims again, or not (wait_to_claim_again).
std::expected<InstanceClaim, Answer> claim_once(const std::filesystem::path& channel_dir,
                                                const sockaddr_un& address,
                                                const std::vector<std::string>& files, bool take_over) {
  const std::filesystem::path path = channel_dir / "instance.sock";
  // Two simultaneous launches: without a lock, the second can find the first's socket bound but not yet
  // listening (ECONNREFUSED), take it for an orphan and remove it. The lock holds from connection to
  // listening; it falls with the descriptor, even if the player is killed.
  const Fd lock(::open((channel_dir / "instance.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600));
  if (lock) ::flock(lock.get(), LOCK_EX);
  // Two rounds: a socket left by a player stopped dead is removed, and a simultaneous launch that has just
  // taken it is found on the second. take_over: one more round as long as the old one listens, for
  // kTakeOverWait at most.
  const auto old_gone = std::chrono::steady_clock::now() + kOldPlayerWait;
  const auto until = std::chrono::steady_clock::now() + kTakeOverWait;
  for (int attempt = 0; attempt < 2; ++attempt) {
    Fd client = unix_socket();
    if (!client) return starts_alone("no socket, no single instance");
    if (::connect(client.get(), as_sockaddr(address), sizeof(sockaddr_un)) == 0) {
      if (take_over) {
        if (std::chrono::steady_clock::now() >= old_gone &&
            send_files(client.get(), instance_message({}, launcher_activation_token())) == Answer::Acked)
          return InstanceClaim{.forwarded = true, .listener = nullptr, .alone = {}};
        if (std::chrono::steady_clock::now() >= until) return starts_alone(std::string(kStillHeld));
        std::this_thread::sleep_for(kSlice);
        attempt = -1;  // the old player has not exited yet: one more round
        continue;
      }
      const Answer answer = send_files(client.get(), instance_message(files, launcher_activation_token()));
      if (answer != Answer::Acked) return std::unexpected(answer);
      return InstanceClaim{.forwarded = true, .listener = nullptr, .alone = {}};
    }
    if (errno == ECONNREFUSED) ::unlink(path.c_str());  // nobody behind it: the socket is an orphan
    Fd server = unix_socket();
    if (!server) return starts_alone("no socket, no single instance");
    if (::bind(server.get(), as_sockaddr(address), sizeof(sockaddr_un)) == 0 &&
        ::listen(server.get(), 4) == 0) {
      ::chmod(path.c_str(), 0600);
      auto listener = std::make_shared<InstanceListener>(std::move(server), path);
      if (!listener->start()) return starts_alone(std::string(kNoThread));
      return InstanceClaim{.forwarded = false, .listener = std::move(listener), .alone = {}};
    }
    // File system without sockets (exFAT, mounted NTFS), quota, permissions: without a trace, two windows
    // would open without anything in the log explaining why.
    const int failure = errno;
    if (failure != EADDRINUSE)
      return starts_alone(std::format("socket {} impossible ({}), no single instance",
                                      core::to_utf8(path.filename()),
                                      std::generic_category().message(failure)));
  }
  return starts_alone("another launch holds the channel without listening, this launch starts alone");
}

}  // namespace

InstanceClaim claim_instance(const std::filesystem::path& channel_dir, std::string_view /*key*/,
                             const std::vector<std::string>& files, bool take_over) {
  try {
    const std::filesystem::path path = channel_dir / "instance.sock";
    const auto address = socket_address(path);
    if (!address)
      return starts_alone(
          std::format("socket path too long ({} bytes), single instance off", core::to_utf8(path).size()));
    // A player closing still holds the socket: claimed again, the lock let go in between, until it leaves.
    for (ClaimWait wait;;) {
      auto claim = claim_once(channel_dir, *address, files, take_over);
      if (claim) return std::move(*claim);
      if (auto again = wait_to_claim_again(wait, claim.error()); !again)
        return starts_alone(std::move(again.error()));
    }
  } catch (...) {  // NOLINT(bugprone-empty-catch): without a single instance, the player starts anyway
  }
  return {};
}

#endif

}  // namespace kirari::app::play
