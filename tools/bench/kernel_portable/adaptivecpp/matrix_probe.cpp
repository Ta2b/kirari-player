// Sonde de compilation de l'extension SYCL des matrices de sous-groupe.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace matrix = sycl::ext::oneapi::experimental::matrix;
using Accumulator = matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::accumulator, 16, 16>;
