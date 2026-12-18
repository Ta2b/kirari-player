// The GuardedKernelOps proxy relays every virtual of KernelOps. A virtual added to KernelOps has a default
// version that refuses; forgotten in the proxy, it would compile and always return that refusal, on every
// backend. The test reads both headers and compares the names.
#include <cstddef>
#include <fstream>
#include <iterator>
#include <regex>
#include <set>
#include <sstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

namespace {

std::string read_source(const std::string& relative) {
  std::ifstream in(std::string(KIRARI_GPU_SOURCE_DIR) + "/" + relative, std::ios::binary);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// The text between `from` and `to` (excluded); empty if one is missing.
std::string between(const std::string& text, const std::string& from, const std::string& to) {
  const std::size_t start = text.find(from);
  if (start == std::string::npos) return {};
  const std::size_t end = text.find(to, start + from.size());
  if (end == std::string::npos) return {};
  return text.substr(start, end - start);
}

std::set<std::string> matches(const std::string& text, const std::regex& pattern) {
  std::set<std::string> out;
  for (auto it = std::sregex_iterator(text.begin(), text.end(), pattern); it != std::sregex_iterator(); ++it)
    out.insert((*it)[1].str());
  return out;
}

}  // namespace

TEST_CASE("GuardedKernelOps relaie chaque virtuelle de KernelOps (A21-04)", "[gpu][guarded]") {
  const std::string interface = between(read_source("kernel_ops.h"), "class KernelOps {", "\n};");
  const std::string relay =
      between(read_source("guarded_backend.h"), "class GuardedKernelOps", "class GuardedBackend");
  REQUIRE_FALSE(interface.empty());
  REQUIRE_FALSE(relay.empty());
  std::set<std::string> virtuals = matches(interface, std::regex(R"(virtual\s+[^;{(~]*?\b(\w+)\s*\()"));
  virtuals.erase("KernelOps");  // the destructor
  const std::set<std::string> relayed =
      matches(relay, std::regex(R"(\b(\w+)\s*\([^()]*\)\s*(?:const\s*)?override)"));
  // Today's 27; the count bounds the reading of the headers (an expression that found nothing would pass
  // otherwise).
  CHECK(virtuals.size() >= 27);
  CHECK(relayed == virtuals);
}

// Likewise for Backend and GuardedBackend. enqueue_ring has a default body; forgotten in the proxy, it would
// fall back to enqueue then write_ring, and silently bypass the native SPAN's epilogue.
TEST_CASE("GuardedBackend relaie chaque virtuelle de Backend (B21-06)", "[gpu][guarded]") {
  const std::string interface = between(read_source("backend.h"), "class Backend {", "\n};");
  const std::string relay = between(read_source("guarded_backend.h"), "class GuardedBackend", "\n};");
  REQUIRE_FALSE(interface.empty());
  REQUIRE_FALSE(relay.empty());
  std::set<std::string> virtuals = matches(interface, std::regex(R"(virtual\s+[^;{(~]*?\b(\w+)\s*\()"));
  virtuals.erase("Backend");  // the destructor
  const std::set<std::string> relayed =
      matches(relay, std::regex(R"(\b(\w+)\s*\([^()]*\)\s*(?:const\s*)?override)"));
  CHECK(virtuals.size() >= 12);  // bounds the reading of the headers, as above
  CHECK(virtuals.contains("enqueue_ring"));
  CHECK(virtuals.contains("drain"));
  CHECK(relayed == virtuals);
}
