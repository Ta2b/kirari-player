// What a fuzz target checks beyond "no crash and no undefined behaviour": a false property stops the process,
// like an ASan report, and the replay driver says which input breaks it.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <source_location>

namespace kirari::fuzz {

inline void require(bool ok, const char* what, std::source_location where = std::source_location::current()) {
  if (ok) return;
  std::fprintf(stderr, "fuzz : propriété fausse : %s (%s:%u)\n", what, where.file_name(),
               static_cast<unsigned>(where.line()));
  std::abort();
}

}  // namespace kirari::fuzz
