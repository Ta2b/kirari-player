// The lambdas of a std::visit gathered in a single object (cppreference's "overloaded" pattern).
// tools/ci/check-utilities.sh refuses a local copy.
#pragma once

namespace kirari::core {

template <class... F>
struct Overloaded : F... {
  using F::operator()...;
};

}  // namespace kirari::core
