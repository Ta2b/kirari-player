// Retries of a failing file read: the playback demuxer and the export's copied tracks follow the same rule.
// Header only, module av.
#pragma once

#include <algorithm>
#include <cerrno>

extern "C" {
#include <libavutil/error.h>
#include <libavutil/time.h>
}

namespace kirari::av {

// An input-output error (disk, hesitating network share) is retried with a doubling wait, 50, 100, 200, 400,
// 800 then 1 s at most, up to kIoRetryBudgetMs in total: a Wi-Fi changing access point or a USB disk waking
// up take well over 1.5 s.
inline constexpr int kIoRetryBudgetMs = 20'000;
inline constexpr int kFirstRetryWaitMs = 50;
inline constexpr int kMaxRetryWaitMs = 1000;
// Damaged data: the container advances at each retry and usually realigns on the next block, without waiting.
// Beyond, the rest of the file is held unreadable.
inline constexpr int kDataRetries = 64;

// A read error that can heal by waiting: an I/O or network failure. ENOMEM, EINVAL, AVERROR_BUG… do not heal:
// no 20 s freeze for nothing. Except under Windows, once the file has already been read: the C library maps
// the Win32 errors of a vanishing share or disk (ERROR_NETNAME_DELETED, ERROR_UNEXP_NET_ERR,
// ERROR_SEM_TIMEOUT, ERROR_DEVICE_NOT_CONNECTED) to EINVAL through _dosmaperr, so an EINVAL on a file that
// read a moment ago is such a failure, not a bad argument.
inline bool io_error_may_heal(int err, bool read_before = false) {
#ifdef _WIN32
  if (read_before && err == AVERROR(EINVAL)) return true;
#else
  (void)read_before;
#endif
  for (const int code : {EIO, ETIMEDOUT, ECONNRESET, ECONNABORTED, ENETDOWN, ENETUNREACH, ENETRESET,
                         EHOSTUNREACH, EAGAIN, ENODEV, ENXIO, EPIPE}) {
    if (err == AVERROR(code)) return true;
  }
#ifdef ESTALE  // absent from Windows's C library, like EHOSTDOWN
  if (err == AVERROR(ESTALE)) return true;
#endif
#ifdef EHOSTDOWN  // an SMB share mounted soft (Linux's default), once the reconnection is given up
  if (err == AVERROR(EHOSTDOWN)) return true;
#endif
  return false;
}

// The retries of a read: I/O errors (cumulated wait) and data errors (no wait), counted separately.
class ReadRetry {
 public:
  explicit ReadRetry(int io_budget_ms = kIoRetryBudgetMs) : io_budget_ms_(io_budget_ms) {}

  // An error worth a retry: damaged data, or a failure that can heal. read_before: the file has already
  // given packets in this reading.
  static bool heals(int err, bool read_before = false) {
    return err == AVERROR_INVALIDDATA || io_error_may_heal(err, read_before);
  }

  // Retries already made for this kind of error: 0 at the first.
  int attempts(int err) const { return err == AVERROR_INVALIDDATA ? data_errors_ : io_errors_; }

  // False: the retries (data) or the allowed wait (I/O) are used up.
  bool may_retry(int err) const {
    return err == AVERROR_INVALIDDATA ? data_errors_ < kDataRetries : io_waited_ms_ < io_budget_ms_;
  }

  // Counts the retry; before an I/O failure's, waits in 10 ms slices so that a stop does not wait. False if
  // stopped() became true.
  template <class Stopped>
  bool wait(int err, Stopped&& stopped) {
    if (err == AVERROR_INVALIDDATA) {
      ++data_errors_;
      return true;
    }
    const int wait_ms = std::min(kFirstRetryWaitMs << std::min(io_errors_, 8), kMaxRetryWaitMs);
    for (int waited = 0; waited < wait_ms; waited += 10) {
      if (stopped()) return false;
      av_usleep(10'000);
    }
    if (stopped()) return false;
    io_waited_ms_ += wait_ms;
    ++io_errors_;
    return true;
  }

 private:
  int io_budget_ms_;
  int io_errors_ = 0;
  int io_waited_ms_ = 0;
  int data_errors_ = 0;
};

}  // namespace kirari::av
