// The source as the automatic choice of the chain sees it: size and frame rate.
#pragma once

namespace kirari::core {

struct SourceInfo {
  int width = 0;
  int height = 0;
  double fps = 0.0;
};

}  // namespace kirari::core
