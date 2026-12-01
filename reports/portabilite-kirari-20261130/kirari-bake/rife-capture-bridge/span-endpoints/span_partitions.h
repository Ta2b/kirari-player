// Généré par split_ncnn.py, conserver les noms de blobs d'origine.
#pragma once

#include <array>
#include <span>
#include <string_view>

namespace kirari::ncnn_portable::span_partitions {

struct Port {
  std::string_view name;
  int width, height, channels;
};

struct Part {
  std::string_view folder;
  std::span<const Port> inputs, outputs;
};

inline constexpr std::array<Port, 1> k0_inputs{{
    {"in0", 1920, 1080, 3},
}};
inline constexpr std::array<Port, 2> k0_outputs{{
    {"3", 960, 540, 64},
    {"14", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k1_inputs{{
    {"14", 960, 540, 64},
}};
inline constexpr std::array<Port, 2> k1_outputs{{
    {"15", 960, 540, 64},
    {"26", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k2_inputs{{
    {"26", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k2_outputs{{
    {"37", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k3_inputs{{
    {"37", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k3_outputs{{
    {"48", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k4_inputs{{
    {"48", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k4_outputs{{
    {"59", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k5_inputs{{
    {"59", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k5_outputs{{
    {"70", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k6_inputs{{
    {"70", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k6_outputs{{
    {"81", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k7_inputs{{
    {"81", 960, 540, 64},
}};
inline constexpr std::array<Port, 2> k7_outputs{{
    {"85", 960, 540, 64},
    {"94", 960, 540, 64},
}};
inline constexpr std::array<Port, 4> k8_inputs{{
    {"3", 960, 540, 64},
    {"94", 960, 540, 64},
    {"15", 960, 540, 64},
    {"85", 960, 540, 64},
}};
inline constexpr std::array<Port, 1> k8_outputs{{
    {"out0", 3840, 2160, 3},
}};
inline constexpr std::array<Part, 9> kParts{{
    {"part-00", k0_inputs, k0_outputs},
    {"part-01", k1_inputs, k1_outputs},
    {"part-02", k2_inputs, k2_outputs},
    {"part-03", k3_inputs, k3_outputs},
    {"part-04", k4_inputs, k4_outputs},
    {"part-05", k5_inputs, k5_outputs},
    {"part-06", k6_inputs, k6_outputs},
    {"part-07", k7_inputs, k7_outputs},
    {"part-08", k8_inputs, k8_outputs},
}};

}  // namespace kirari::ncnn_portable::span_partitions
