#pragma once

#include "prepare/builder.h"

namespace kirari::prepare {

inline constexpr std::string_view kCertifiedWheel115Sha =
    "cb9bfff609c289d349c4782dedd16d38f4bb5417c444c62acba45ba80fb99268";

inline bool certified_115_raw_identity(const TrtexecConfig& config) {
  const auto& runtime = config.runtime;
  return config.raw_vendor && runtime.major == 11 && runtime.minor == 5 && runtime.patch == 0 &&
         runtime.headers_build == 63 && config.prebuilt_runtime_build == 63 &&
         runtime.cuda_runtime == 13050 &&
         config.prebuilt_builder_sha256 == "af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85";
}

}  // namespace kirari::prepare
