// One computation shared between a few threads (core/parallel.h).
#include "core/parallel.h"

#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using kirari::in_parallel;
using kirari::working_threads;

TEST_CASE("in_parallel: each part runs once, whatever the threads", "[parallel][core]") {
  for (const unsigned threads : {0U, 1U, 2U, 4U, 16U}) {
    for (const std::size_t count : {0U, 1U, 3U, 200U}) {
      std::vector<std::atomic<int>> runs(count);
      in_parallel("trial", count, threads, [&](std::size_t k) { ++runs[k]; });
      std::size_t once = 0;
      for (const std::atomic<int>& one : runs) once += one == 1 ? 1U : 0U;
      CHECK(once == count);
    }
  }
}

TEST_CASE("in_parallel: a part's exception stops the next ones and leaves as from a loop",
          "[parallel][core]") {
  std::atomic<std::size_t> run{0};
  const auto part = [&](std::size_t k) {
    if (k == 5) throw std::runtime_error("thrown");
    ++run;
  };
  CHECK_THROWS_AS(in_parallel("trial", 100, 1, part), std::runtime_error);
  CHECK(run == 5);
  CHECK_THROWS_AS(in_parallel("trial", 100, 4, part), std::runtime_error);
}

TEST_CASE("working_threads: one processor left, the calling thread always counted", "[parallel][core]") {
  CHECK(working_threads(8, 4) == 3);
  CHECK(working_threads(8, 12) == 8);
  CHECK(working_threads(4, 12) == 4);
  CHECK(working_threads(8, 2) == 1);
  CHECK(working_threads(8, 1) == 1);
  CHECK(working_threads(8, 0) == 1);
  CHECK(working_threads(1, 12) == 1);
}
