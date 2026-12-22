// The retry rule of a failing read (av/read_retry.h), shared by the playback demuxer and the export.
#include "av/read_retry.h"

#include <cerrno>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::av {

TEST_CASE("ReadRetry: the failures that can heal are retried, the others are not", "[media][read_retry]") {
  CHECK(ReadRetry::heals(AVERROR_INVALIDDATA));
  for (const int code : {EIO, ETIMEDOUT, ECONNRESET, ENETDOWN, EPIPE, ENODEV})
    CHECK(ReadRetry::heals(AVERROR(code)));
#ifdef EHOSTDOWN
  CHECK(ReadRetry::heals(AVERROR(EHOSTDOWN)));  // an SMB share whose reconnection was given up
#endif
  CHECK_FALSE(ReadRetry::heals(AVERROR(ENOMEM)));
  CHECK_FALSE(ReadRetry::heals(AVERROR_BUG));
  CHECK_FALSE(ReadRetry::heals(AVERROR(EINVAL)));  // nothing read yet: a real bad argument
#ifdef _WIN32
  // The C library maps a vanished share or disk to EINVAL: on a file that already read, it is retried.
  CHECK(ReadRetry::heals(AVERROR(EINVAL), true));
#else
  CHECK_FALSE(ReadRetry::heals(AVERROR(EINVAL), true));
#endif
}

TEST_CASE("ReadRetry: an I/O failure waits 50, 100, 200, 400, 800 then 1000 ms, within the budget",
          "[media][read_retry]") {
  ReadRetry retry(2'550);
  const int err = AVERROR(EIO);
  std::vector<int> attempts;
  while (retry.may_retry(err)) {
    attempts.push_back(retry.attempts(err));
    REQUIRE(retry.wait(err, [] { return false; }));
  }
  // 50 + 100 + 200 + 400 + 800 + 1000 = 2550 ms: six waits, then the budget is used up.
  CHECK(attempts == std::vector<int>{0, 1, 2, 3, 4, 5});
  CHECK(retry.may_retry(AVERROR_INVALIDDATA));  // damaged data is counted apart
}

TEST_CASE("ReadRetry: a stop requested during the wait ends it", "[media][read_retry]") {
  ReadRetry retry;
  CHECK_FALSE(retry.wait(AVERROR(EIO), [] { return true; }));
  CHECK(retry.attempts(AVERROR(EIO)) == 0);
}

}  // namespace kirari::av
