// Les lambdas d'un std::visit réunies en un seul objet (le motif « overloaded » de cppreference).
// tools/ci/check-utilities.sh refuse une copie locale.
#pragma once

namespace kirari::core {

template <class... F>
struct Overloaded : F... {
  using F::operator()...;
};

}  // namespace kirari::core
