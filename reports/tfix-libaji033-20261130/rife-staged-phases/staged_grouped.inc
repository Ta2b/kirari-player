// Prototype privé : une seule traversée pour la production du flot et les warps de X[0:16].
// Le flot reste dans les quatre mots de padding lus par la tranche 1 ; le masque non.
template <int K, class Geo, bool Packed, bool Fixed>
__device__ __forceinline__ void stage_motion_warp_grouped(__half* s, const FusedGlueParams& g,
                                                          const warp::Staged (&src)[K], int x0, int y0) {
  for (int q = static_cast<int>(threadIdx.x); q < Geo::kIR * Geo::kIC; q += kThreads) {
    const int row = q / Geo::kIC, col = q % Geo::kIC;
    const int x = x0 + col, y = y0 + row;
    auto* slot = s + (row * Geo::kIC + smem_col<2, Geo::kIC>(col)) * kLds;
    float v[28]{};
    if (x >= 0 && x < g.width && y >= 0 && y < g.height) {
      uint2 pack;
      {
        warp::Axis ax{}, ay{};
        float f[4];
        glue::flow_at<K, Fixed>(g, src, x, y, f, ax, ay);
        pack = make_uint2(half_bits(f[0], f[1]), half_bits(f[2], f[3]));
        v[15] = __half2float(__float2half_rn(glue::z_enlarge(src[K - 1], 4, ax, ay)));
      }
      *reinterpret_cast<uint2*>(slot + 16) = pack;
      const float2 a = half_pair(pack.x), b = half_pair(pack.y);
      const float flow[4]{a.x, a.y, b.x, b.y};
      glue::warp_images<Packed>(g, x, y, flow, v);
      v[14] = glue::instant(g);
    }
    auto* to = reinterpret_cast<uint4*>(slot);
    to[0] = make_uint4(half_bits(v[0], v[1]), half_bits(v[2], v[3]), half_bits(v[4], v[5]),
                       half_bits(v[6], v[7]));
    to[1] = make_uint4(half_bits(v[8], v[9]), half_bits(v[10], v[11]), half_bits(v[12], v[13]),
                       half_bits(v[14], v[15]));
  }
}
