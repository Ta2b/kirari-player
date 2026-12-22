// POSIX launcher (Linux, macOS): vfork and execve under Linux, posix_spawn under macOS, non-blocking pipe
// read through poll.
//
// The child takes its own process group: cancellation and the timeout kill it with everything it may have
// launched. The player's descriptors are all opened with O_CLOEXEC; the child only receives stdin (null),
// stdout and stderr. Under Linux, the child dies with the player (PR_SET_PDEATHSIG), as the Windows Job
// object ensures: no orphan download or extraction outlives it.
#include <array>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <optional>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

#include "core/process.h"
#include "core/utf8_path.h"

#ifdef __APPLE__
#include <crt_externs.h>
#endif
#ifdef __linux__
#include <sys/prctl.h>
#include <sys/resource.h>
#endif

namespace kirari::core {
namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

constexpr milliseconds kPollSlice{20};

// The signals the child takes back to their default action, whatever the player does with them.
constexpr std::array kDefaultSignals{SIGPIPE, SIGINT, SIGTERM, SIGQUIT, SIGHUP, SIGCHLD, SIGXFSZ};

std::unexpected<Refusal> spawn_failure(const std::filesystem::path& program, int error) {
  return std::unexpected(
      Refusal{RefusalCode::BuilderFailed,
              "cannot launch " + core::to_utf8(program) + ": " + std::generic_category().message(error)});
}

// The player's environment, passed on without being read.
char** inherited_environment() {
#ifdef __APPLE__
  return *_NSGetEnviron();  // env: inherited
#else
  return environ;  // env: inherited
#endif
}

class Fd {
 public:
  Fd() = default;
  explicit Fd(int fd) : fd_(fd) {}
  Fd(Fd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  Fd& operator=(Fd&&) = delete;
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  ~Fd() { reset(); }
  int get() const { return fd_; }
  void reset() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
  }

 private:
  int fd_ = -1;
};

struct Pipe {
  Fd read;
  Fd write;
};

// A descriptor above 0, 1 and 2: a player launched without them would receive its pipe at 1, which dup2(1, 1)
// would leave with O_CLOEXEC, and the child would lose its output.
int above_stdio(int fd) {
  if (fd > STDERR_FILENO) return fd;
  const int moved = ::fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
  if (moved < 0) return fd;
  ::close(fd);
  return moved;
}

std::expected<Pipe, int> make_pipe() {
  std::array<int, 2> fds{};
#ifdef __linux__
  if (::pipe2(fds.data(), O_CLOEXEC) != 0) return std::unexpected(errno);
#else
  if (::pipe(fds.data()) != 0) return std::unexpected(errno);
  ::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
  ::fcntl(fds[1], F_SETFD, FD_CLOEXEC);
#endif
  Pipe pipe{.read = Fd(above_stdio(fds[0])), .write = Fd(above_stdio(fds[1]))};
  ::fcntl(pipe.read.get(), F_SETFL, ::fcntl(pipe.read.get(), F_GETFL) | O_NONBLOCK);
  return pipe;
}

#ifndef __linux__
// posix_spawn actions and attributes, destroyed when leaving the scope.
class SpawnSetup {
 public:
  SpawnSetup(int output, const std::filesystem::path& working_dir) {
    ::posix_spawn_file_actions_init(&actions_);
    if (!working_dir.empty()) ::posix_spawn_file_actions_addchdir_np(&actions_, working_dir.c_str());
    ::posix_spawn_file_actions_addopen(&actions_, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    ::posix_spawn_file_actions_adddup2(&actions_, output, STDOUT_FILENO);
    ::posix_spawn_file_actions_adddup2(&actions_, output, STDERR_FILENO);
    ::posix_spawnattr_init(&attr_);
    sigset_t none;
    sigemptyset(&none);
    sigset_t defaults;
    sigemptyset(&defaults);
    for (const int sig : kDefaultSignals) sigaddset(&defaults, sig);
    ::posix_spawnattr_setsigmask(&attr_, &none);
    ::posix_spawnattr_setsigdefault(&attr_, &defaults);
    ::posix_spawnattr_setpgroup(&attr_, 0);
    ::posix_spawnattr_setflags(&attr_,
                               POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
  }
  SpawnSetup(const SpawnSetup&) = delete;
  SpawnSetup& operator=(const SpawnSetup&) = delete;
  ~SpawnSetup() {
    ::posix_spawnattr_destroy(&attr_);
    ::posix_spawn_file_actions_destroy(&actions_);
  }
  const posix_spawn_file_actions_t* actions() const { return &actions_; }
  const posix_spawnattr_t* attributes() const { return &attr_; }

 private:
  posix_spawn_file_actions_t actions_{};
  posix_spawnattr_t attr_{};
};
#endif

// Reads what is available, at most kDrainReads blocks; true when all the writers have closed. Leaving the
// rest to the next round goes through the timeout and cancellation again even if a child writes faster than
// us, like the Windows launcher.
constexpr int kDrainReads = 16;
bool drain(int fd, LineSplitter& lines, int reads = kDrainReads) {
  std::array<char, 4096> buffer{};
  while (reads > 0) {
    const ssize_t n = ::read(fd, buffer.data(), buffer.size());
    if (n > 0) {
      lines.feed(std::string_view(buffer.data(), static_cast<std::size_t>(n)));
      --reads;
    } else if (n == 0) {
      return true;
    } else if (errno != EINTR) {
      return errno != EAGAIN && errno != EWOULDBLOCK;
    }
  }
  return false;
}

#ifdef __linux__
// The child between vfork and exec: nothing but calls that are safe in a multithreaded process (no
// allocation, no lock). A failure goes out through `report` (errno), then _exit.
[[noreturn]] void child_failed(int report) {
  const int error = errno;
  while (::write(report, &error, sizeof error) < 0 && errno == EINTR) {
  }
  ::_exit(127);
}

[[noreturn]] void exec_child(const char* program, char* const* argv, char* const* envp,
                             const char* working_dir, int output, int report, pid_t parent) {
  const auto fail = [report] { child_failed(report); };
  // The player dies (crash, kill -9, session closed): the child receives SIGKILL. The signal follows the
  // thread that forked; run_process keeps it there until the child ends. A player already dead before prctl:
  // the child has changed parent and stops by itself.
  if (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) fail();
  if (::getppid() != parent) ::_exit(127);
  if (::setpgid(0, 0) != 0) fail();
  // The raised priority of the launching thread (negative nice, that of the main thread) does not pass to
  // curl or tar, which work in the background. As under Windows, where a child starts at normal priority:
  // never above nice 0. getpriority cannot fail on itself; -1 is a valid nice.
  if (::getpriority(PRIO_PROCESS, 0) < 0) ::setpriority(PRIO_PROCESS, 0, 0);
  struct sigaction fallback{};
  fallback.sa_handler = SIG_DFL;
  sigemptyset(&fallback.sa_mask);
  for (const int sig : kDefaultSignals) ::sigaction(sig, &fallback, nullptr);
  sigset_t none;
  sigemptyset(&none);
  ::sigprocmask(SIG_SETMASK, &none, nullptr);
  if (working_dir != nullptr && ::chdir(working_dir) != 0) fail();
  const int null = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
  if (null < 0 || (null != STDIN_FILENO && ::dup2(null, STDIN_FILENO) < 0)) fail();
  if (null == STDIN_FILENO) ::fcntl(STDIN_FILENO, F_SETFD, 0);  // kept across exec
  if (::dup2(output, STDOUT_FILENO) < 0 || ::dup2(output, STDERR_FILENO) < 0) fail();
  ::execve(program, argv, envp);
  child_failed(report);
}

// Launches the child; returns its pid, or the errno of fork or exec (like posix_spawn).
std::expected<pid_t, int> spawn_child(const std::filesystem::path& program, char* const* argv,
                                      char* const* envp, const std::filesystem::path& working_dir,
                                      int output) {
  std::array<int, 2> report{};
  if (::pipe2(report.data(), O_CLOEXEC) != 0) return std::unexpected(errno);
  const Fd report_read(above_stdio(report[0]));
  Fd report_write(above_stdio(report[1]));
  const pid_t parent = ::getpid();
  // vfork and not fork: the player carries a CUDA context, a Vulkan one and several GiB of address space,
  // whose page tables fork would copy (copy-on-write faults on the render thread until exec, ENOMEM under
  // vm.overcommit_memory=2). The child only makes safe system calls then execve or _exit (exec_child never
  // returns), which is what vfork allows; the parent resumes at exec.
  const pid_t pid = ::vfork();  // NOLINT(bugprone-unsafe-functions): choice explained above
  if (pid < 0) return std::unexpected(errno);
  if (pid == 0)
    exec_child(program.c_str(), argv, envp, working_dir.empty() ? nullptr : working_dir.c_str(), output,
               report_write.get(), parent);
  report_write.reset();
  // exec succeeded: the pipe closes (O_CLOEXEC) and read returns 0.
  int error = 0;
  ssize_t got = 0;
  do {
    got = ::read(report_read.get(), &error, sizeof error);
  } while (got < 0 && errno == EINTR);
  if (got == static_cast<ssize_t>(sizeof error)) {
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return std::unexpected(error);
  }
  return pid;
}
#endif

// The child of spec, its output on output: its pid, or the launch's errno.
std::expected<pid_t, int> spawn(const ProcessSpec& spec, char* const* argv, int output) {
  char** const envp = inherited_environment();
#ifdef __linux__
  return spawn_child(spec.program, argv, envp, spec.working_dir, output);
#else
  const SpawnSetup setup(output, spec.working_dir);
  pid_t pid = 0;
  const int error =
      ::posix_spawn(&pid, spec.program.c_str(), setup.actions(), setup.attributes(), argv, envp);
  if (error != 0) return std::unexpected(error);
  return pid;
#endif
}

}  // namespace

std::expected<ProcessExit, Refusal> run_process(const ProcessSpec& spec, const LineSink& on_line,
                                                const std::stop_token& stop) {
  if (spec.timeout <= milliseconds::zero()) {
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "process timeout zero or negative"});
  }
  auto pipe = make_pipe();
  if (!pipe) return spawn_failure(spec.program, pipe.error());

  std::vector<std::string> storage{core::to_utf8(spec.program)};
  storage.insert(storage.end(), spec.args.begin(), spec.args.end());
  std::vector<char*> argv;
  argv.reserve(storage.size() + 1);
  for (std::string& arg : storage) argv.push_back(arg.data());
  argv.push_back(nullptr);

  const auto start = Clock::now();
  const auto spawned = spawn(spec, argv.data(), pipe->write.get());
  if (!spawned) return spawn_failure(spec.program, spawned.error());
  const pid_t pid = *spawned;
  pipe->write.reset();  // only the child writes: its end closes the pipe

  LineSplitter lines(on_line);
  std::optional<ExitKind> killed;
  bool eof = false;
  int status = 0;
  for (;;) {
    const auto now = Clock::now();
    if (!killed && (stop.stop_requested() || now >= start + spec.timeout)) {
      killed = stop.stop_requested() ? ExitKind::Cancelled : ExitKind::TimedOut;
      ::kill(-pid, SIGKILL);
    }
    const auto left = std::chrono::duration_cast<milliseconds>(start + spec.timeout - now);
    const int slice =
        killed ? 0 : static_cast<int>(std::clamp(left, milliseconds::zero(), kPollSlice).count());
    pollfd ready{.fd = pipe->read.get(), .events = POLLIN, .revents = 0};
    if (!eof && ::poll(&ready, 1, slice) > 0) eof = drain(pipe->read.get(), lines);
    if (eof && !killed) ::poll(nullptr, 0, slice);  // the child lives without output: plain wait
    const pid_t waited = ::waitpid(pid, &status, killed ? 0 : WNOHANG);
    if (waited == pid) break;
    if (waited < 0 && errno != EINTR) {
      status = -1;  // SIGCHLD ignored by the host: the child was reaped without us
      break;
    }
  }
  // The child and its group are gone: what remains in the pipe is finite.
  if (!eof) drain(pipe->read.get(), lines, std::numeric_limits<int>::max());
  lines.finish();

  ProcessExit exit{.elapsed = std::chrono::duration_cast<milliseconds>(Clock::now() - start)};
  if (killed) {
    exit.kind = *killed;
  } else if (status >= 0 && WIFEXITED(status)) {
    exit.code = WEXITSTATUS(status);
  } else {
    exit.kind = ExitKind::Crashed;
    exit.code = status >= 0 && WIFSIGNALED(status) ? WTERMSIG(status) : -1;
  }
  return exit;
}

}  // namespace kirari::core
