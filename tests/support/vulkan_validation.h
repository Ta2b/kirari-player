// The Vulkan validation layer in the tests. The benches that create a device request it according to
// KIRARI_TEST_VULKAN_VALIDATION: "off" never; "on" (the default) when it is installed, and without it
// otherwise, with a warning; "require": its absence makes the test fail, which the CI and the preflight
// require. Each layer error is recorded under the current test's name, and the Catch2 main
// (vulkan_test_main.cpp) makes the executable fail if one remains: a validation error is a failure, even when
// the test passed.
#pragma once

#include <cstddef>
#include <expected>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/types.h"

namespace kirari::test {

enum class ValidationMode : std::uint8_t { Off, IfPresent, Require };
ValidationMode validation_mode();

using ValidationSink = std::function<void(bool error, std::string_view message)>;
// Relay for CreateOptions::validation_sink or BackendOptions::validation_sink: the errors are recorded under
// the current test's name (read at creation), the warnings written to stderr. Callable from any thread.
ValidationSink validation_sink();
// Records an error under the current test's name (the test's thread), or under a given name.
void note_validation_error(std::string_view message);
void note_validation_error(std::string_view test, std::string_view message);
std::vector<std::string> validation_errors();

// The refusal that says the layer is missing (FeatureUnavailable naming VK_LAYER_KHRONOS_validation).
bool layer_missing(const Refusal& refusal);
// The refusal of a loader without any driver.
bool driver_missing(const Refusal& refusal);
// Forgets the errors recorded after the first `kept`.
void forget_validation_errors(std::size_t kept);
// Says once, on stderr, that the tests run without the layer.
void warn_without_layer(std::string_view why);

// Creates with the layer according to the mode: create(validation, sink) returns a std::expected<T, Refusal>.
// When the layer is missing without being required, creates again without it.
template <class Create>
auto with_validation(Create&& create) {
  const ValidationMode mode = validation_mode();
  if (mode == ValidationMode::Off) return create(false, ValidationSink{});
  const std::size_t recorded = validation_errors().size();
  auto made = create(true, validation_sink());
  if (made || mode == ValidationMode::Require) return made;
  // The loader says through the layer that it found no driver: the reason of the skip, not a failure.
  if (driver_missing(made.error())) forget_validation_errors(recorded);
  if (!layer_missing(made.error())) return made;
  warn_without_layer(made.error().detail);
  return create(false, ValidationSink{});
}

}  // namespace kirari::test
