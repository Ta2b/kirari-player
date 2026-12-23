// flock under POSIX, LockFileEx under Windows, waiting in slices of 20 ms.
#include "onnx/key_lock.h"

#include <chrono>
#include <format>
#include <thread>
#include <utility>

#include "core/utf8_path.h"
#include "onnx/cache_io.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kirari::onnx {
namespace {

constexpr std::intptr_t kInvalid = -1;  // INVALID_HANDLE_VALUE as the absent descriptor
constexpr auto kPollInterval = std::chrono::milliseconds(20);

enum class Attempt : std::uint8_t { Locked, Busy, Failed };

#ifdef _WIN32
HANDLE as_handle(std::intptr_t handle) {
  return reinterpret_cast<HANDLE>(handle);
}

std::intptr_t open_lock(const std::filesystem::path& path, std::error_code& error) {
  HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) error = {static_cast<int>(GetLastError()), std::system_category()};
  return reinterpret_cast<std::intptr_t>(handle);
}

Attempt try_lock(std::intptr_t handle, std::error_code& error) {
  OVERLAPPED offset{};
  if (LockFileEx(as_handle(handle), LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &offset)) {
    return Attempt::Locked;
  }
  const DWORD code = GetLastError();
  if (code == ERROR_LOCK_VIOLATION) return Attempt::Busy;
  error = {static_cast<int>(code), std::system_category()};
  return Attempt::Failed;
}

void close_lock(std::intptr_t handle) {
  CloseHandle(as_handle(handle));
}

// The file opened without FILE_SHARE_DELETE cannot be removed while it is held: nothing to check again.
bool still_named(std::intptr_t /*handle*/, const std::filesystem::path& /*path*/) {
  return true;
}
#else
std::intptr_t open_lock(const std::filesystem::path& path, std::error_code& error) {
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
  if (fd < 0) error = {errno, std::generic_category()};
  return fd;
}

Attempt try_lock(std::intptr_t handle, std::error_code& error) {
  if (::flock(static_cast<int>(handle), LOCK_EX | LOCK_NB) == 0) return Attempt::Locked;
  if (errno == EWOULDBLOCK || errno == EAGAIN || errno == EINTR) return Attempt::Busy;
  error = {errno, std::generic_category()};
  return Attempt::Failed;
}

void close_lock(std::intptr_t handle) {
  ::close(static_cast<int>(handle));
}

// Does the lock taken still bear this path? The file may have been removed while we were waiting (a cache
// folder emptied by hand): the lock then holds an inode nobody finds anymore, and a third process creates a
// new one. Both would believe they are alone.
bool still_named(std::intptr_t handle, const std::filesystem::path& path) {
  struct stat held{};
  struct stat named{};
  if (::fstat(static_cast<int>(handle), &held) != 0) return false;
  if (::stat(path.c_str(), &named) != 0) return false;
  return held.st_dev == named.st_dev && held.st_ino == named.st_ino;
}
#endif

// Some locks are only waited for a few seconds.
std::string wait_text(std::chrono::milliseconds wait) {
  if (wait < std::chrono::minutes(1))
    return std::format("{} s", std::chrono::ceil<std::chrono::seconds>(wait).count());
  return std::format("{} min", std::chrono::duration_cast<std::chrono::minutes>(wait).count());
}

}  // namespace

std::expected<KeyLock, Refusal> KeyLock::acquire(const std::filesystem::path& lock_file,
                                                 const std::stop_token& stop, LockWait wait,
                                                 std::chrono::milliseconds max_wait) {
  const auto deadline = std::chrono::steady_clock::now() + max_wait;
  std::error_code error;
  KeyLock lock(open_lock(lock_file, error));
  if (lock.handle_ == kInvalid) return std::unexpected(io_refusal("opening the lock", lock_file, error));
  for (;;) {
    if (stop.stop_requested()) {
      return std::unexpected(Refusal{RefusalCode::Cancelled,
                                     "cancelled while waiting for the lock " + core::to_utf8(lock_file)});
    }
    switch (try_lock(lock.handle_, error)) {
      case Attempt::Locked:
        if (still_named(lock.handle_, lock_file)) return lock;
        // Removed during the wait: the lock of this path is another file, reopened and taken again.
        lock = KeyLock(open_lock(lock_file, error));
        if (lock.handle_ == kInvalid)
          return std::unexpected(io_refusal("opening the lock", lock_file, error));
        continue;
      case Attempt::Failed:
        return std::unexpected(io_refusal("taking the lock", lock_file, error));
      case Attempt::Busy:
        break;
    }
    if (wait == LockWait::TryOnly) {
      return std::unexpected(Refusal{RefusalCode::CacheBusy, "lock held: " + core::to_utf8(lock_file)});
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return std::unexpected(Refusal{RefusalCode::CacheBusy,
                                     std::format("lock held for more than {} by another process: {}; close "
                                                 "the other kirari players, then reopen the video",
                                                 wait_text(max_wait), core::to_utf8(lock_file))});
    }
    std::this_thread::sleep_for(kPollInterval);
  }
}

KeyLock::KeyLock(KeyLock&& other) noexcept : handle_(std::exchange(other.handle_, kInvalid)) {}

KeyLock& KeyLock::operator=(KeyLock&& other) noexcept {
  if (this != &other) {
    close();
    handle_ = std::exchange(other.handle_, kInvalid);
  }
  return *this;
}

KeyLock::~KeyLock() {
  close();
}

void KeyLock::close() noexcept {
  if (handle_ != kInvalid) close_lock(handle_);
  handle_ = kInvalid;
}

}  // namespace kirari::onnx
