#pragma once

#include <string_view>

namespace kirari::gpu::cuda {
// Provenance : mêmes 66 formes historiques, revalidées sur deux passages indépendants avant la
// garde synthétique et les deux paires réelles (grid-hints-v1 et grid-ablation-v1). Ne suppose
// pas qu'elles restent valides sur une autre architecture/ABI pilote. 13050 désigne l'ABI CUDA
// renvoyée par cudaDriverGetVersion, pas le numéro de patch du pilote (testé ici : 620.70.06).
inline constexpr int kGmfssSplitGridDriver = 13050;
inline constexpr std::string_view kGmfssSplitGridTag = "ifnet115-nonconv-f32-grid-combo14-hints-v1-";
inline constexpr std::string_view kGmfssSplitGridMixedTag = "ifnet115-nonconv-f32-grid-mixed-hints-v1-";
enum class GmfssSplitGridMode { Fixed, Combo14, Mixed };
inline constexpr std::string_view gmfss_split_grid_name(GmfssSplitGridMode mode) {
  switch (mode) {
    case GmfssSplitGridMode::Combo14:
      return "combo14";
    case GmfssSplitGridMode::Mixed:
      return "mixte";
    case GmfssSplitGridMode::Fixed:
      return "fixe FP32";
  }
  return "inconnu";
}
inline constexpr std::string_view kGmfssSplitGridHintsSha =
    "4732f89f606da377cfa4eafbebd3cb410e7cef677e9b71df8135df16cb000c31";
inline constexpr std::string_view kGmfssSplitGridHints = R"(kirari-gmfss-conv 1
0 0 16 64 1 1 0 0 0 0
0 1 64 32 1 1 0 0 0 0
0 2 32 32 2 1 0 0 0 0
1 0 32 64 1 1 0 0 0 0
1 1 64 32 1 1 72 0 0 0
1 2 32 32 2 1 0 0 0 0
2 0 16 64 2 1 0 0 0 0
2 1 16 32 2 1 0 0 0 0
2 2 16 32 2 1 0 0 0 0
3 0 32 64 1 1 0 0 0 0
3 1 64 32 1 1 72 0 0 0
3 2 32 32 2 1 0 0 0 0
4 0 64 64 2 1 0 1 0 0
4 1 64 32 1 1 72 0 0 0
4 2 32 32 2 1 0 0 0 0
6 0 64 64 2 1 0 1 0 0
6 1 64 32 1 1 0 1 0 0
6 2 32 32 2 1 0 0 0 0
7 0 32 64 1 1 0 0 0 0
7 1 64 32 1 1 0 0 0 0
7 2 32 32 2 1 0 0 0 0
8 0 32 64 1 1 0 0 0 0
8 1 32 32 1 1 0 0 0 0
8 2 32 32 1 1 0 0 0 0
9 0 32 64 1 1 0 0 0 0
9 1 64 32 1 1 0 1 0 0
9 2 32 32 2 1 0 0 0 0
10 0 64 64 1 1 0 0 0 0
10 1 64 32 1 1 0 0 0 0
10 2 32 32 2 1 0 0 0 0
11 0 64 64 1 1 0 0 0 0
11 1 32 32 1 1 0 0 0 0
11 2 32 32 2 1 0 0 0 0
12 0 16 64 1 1 0 0 0 0
12 1 32 32 1 1 0 0 0 0
12 2 16 32 1 1 0 0 0 0
13 0 64 64 1 1 0 0 0 0
13 1 64 32 1 1 0 0 0 0
13 2 16 16 2 1 0 0 0 0
14 0 32 64 1 1 0 0 0 0
14 1 64 32 1 1 0 0 0 0
14 2 32 32 2 1 0 0 0 0
18 0 64 64 1 1 0 0 0 0
18 1 64 32 2 1 0 1 0 0
18 2 32 32 2 1 0 0 0 0
28 0 64 64 2 1 0 0 0 0
28 1 64 32 1 1 0 0 0 0
28 2 32 32 2 1 0 0 0 0
29 0 32 64 1 1 0 0 0 0
29 1 64 32 1 1 0 1 0 0
29 2 32 32 2 1 0 0 0 0
32 0 32 64 1 1 0 0 0 0
32 1 32 32 1 1 0 0 0 0
32 2 32 32 2 1 0 0 0 0
33 0 64 64 2 1 0 0 0 0
33 1 64 32 1 1 0 0 0 0
33 2 32 32 2 1 0 0 0 0
42 0 64 64 1 1 0 0 0 0
42 1 64 32 1 1 72 0 0 0
42 2 32 32 2 1 0 0 0 0
43 0 64 64 2 1 0 0 0 0
43 1 64 32 1 1 0 0 0 0
43 2 64 32 2 1 0 0 0 0
44 0 64 16 1 1 0 0 0 0
44 1 32 16 2 1 0 1 0 0
44 2 32 16 2 1 0 0 0 0
)";
}  // namespace kirari::gpu::cuda
