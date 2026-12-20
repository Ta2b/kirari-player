// The first start of a swapped player (update_install.h): before the old files are given up, the new
// executable must start and answer --version with the version the manifest announced. A library missing or
// too recent for this system (glibc, a DLL) stops it before main: the old version then comes back at once.
#pragma once

#include <expected>
#include <filesystem>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

// Does this output of "kirari --version" name version?
bool answers_version(std::string_view line, std::string_view version);

// executable --version, one minute at most, without a box from the system if a library is missing.
std::expected<void, Refusal> run_self_test(const std::filesystem::path& executable, std::string_view version);

}  // namespace kirari::app::play
