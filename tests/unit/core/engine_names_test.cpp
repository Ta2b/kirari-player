#include "core/engine_names.h"

#include <catch2/catch_test_macros.hpp>

using namespace kirari::core;

TEST_CASE("Engine names: stable and reciprocal", "[engine_names]") {
  for (const EngineId id : {EngineId::Vulkan, EngineId::Metal, EngineId::Cuda}) {
    CHECK(parse_engine(engine_name(id)) == id);
    CHECK_FALSE(retired_engine(engine_name(id)));
  }
  for (const char* retired : {"migraphx", "openvino", "directml", "rtx_video_sdk", "maxine_vfx",
                              "coreml", "zml", "hip", "slang", "triton"}) {
    CHECK_FALSE(parse_engine(retired));
    CHECK(retired_engine(retired));
  }
  CHECK(engine_name(EngineId::Metal) == "metal");
  CHECK(engine_name(EngineId::Cuda) == "cuda");
  CHECK_FALSE(parse_engine("TensorRT"));
  CHECK(parse_engine("tensorrt") == EngineId::Cuda);  // the old name of the CUDA module
}
