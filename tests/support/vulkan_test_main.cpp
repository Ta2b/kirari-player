// main of the test executables that create a Vulkan device: Catch2, then the validation layer errors recorded
// during the tests (vulkan_validation.h), which make the executable fail even when each test passed. CTest
// launches one test per run: the failure carries the test's name.
#include <cstdio>
#include <string>
#include <vector>

#include <catch2/catch_session.hpp>

#include "vulkan_validation.h"

int main(int argc, char* argv[]) {
  const int result = Catch::Session().run(argc, argv);
  const std::vector<std::string> errors = kirari::test::validation_errors();
  if (errors.empty()) return result;
  std::fprintf(stderr, "\n%zu Vulkan validation layer error(s):\n", errors.size());
  for (const std::string& error : errors) std::fprintf(stderr, "  %s\n", error.c_str());
  // 1 whatever Catch2 returned: its 4 ("everything skipped", SKIP_RETURN_CODE in tests/CMakeLists.txt) would
  // have turned a recorded layer error into a green "Skipped".
  return 1;
}
