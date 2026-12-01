inline constexpr int kWarps = 4;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kTW = 32;

template <int KH, int S, int Rows>
struct Geometry {
  static constexpr int kTH = kWarps * Rows;
  static constexpr int kIR = (kTH - 1) * S + KH;
  static constexpr int kIC = (kTW - 1) * S + KH;
  static constexpr int kEven = (kIC + 1) / 2;  // pas 2 : colonnes paires, puis impaires à partir d'ici
};

// La colonne en mémoire partagée de la colonne c de la tuile d'entrée.
template <int S, int IC>
__device__ __forceinline__ int smem_col(int c) {
  if constexpr (S == 1) {
    return c;
  } else {
    return (c & 1) != 0 ? (IC + 1) / 2 + (c >> 1) : c >> 1;
  }
}

template <int Kc, int S, int IR, int IC, bool Blocked8 = false>
__device__ __forceinline__ void load_nhwc(__half* s, const Params& p, int c0, int y0, int x0) {
  constexpr int kChunks = Kc / 8, kLds = Kc + 8;
  const std::uint32_t base = smem_u32(s);
  for (int i = static_cast<int>(threadIdx.x); i < IR * IC * kChunks; i += kThreads) {
    const int q = i / kChunks, c = i - q * kChunks;
    const int r = q / IC, col = q - r * IC;
    const int y = y0 + r, x = x0 + col;
    const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
    const long pixel = static_cast<long>(y) * p.iw + x;
    const long src = Blocked8 ? ((c0 / 8 + c) * p.in_plane + pixel) * 8 : pixel * p.in_ld + c0 + c * 8;
    const __half* from = ok ? p.in + src : p.in;
    const int at = r * IC + smem_col<S, IC>(col);
    cp_async16(base + static_cast<std::uint32_t>((at * kLds + c * 8) * 2), from, ok);
  }
}

template <int Kc, int CT, int KH, int S, int Rows, Acc A, bool Ahead = false>
__device__ __forceinline__ void accumulate(Frag<A> (&acc)[Rows * 2][CT / 8], const __half* s, const uint4* w,
                                           int q, int kcs, int t0, int t1, int warp, int lane) {
  using G = Geometry<KH, S, Rows>;
  constexpr int kLds = Kc + 8, kSub = Kc / 16, kNP = CT / 16, kMF = Rows * 2;
  // ldmatrix.x4 : la lane l donne la ligne l % 16 du fragment (la colonne de sortie), demi-K l / 16. En pas
  // 2, ces 16 colonnes sont voisines dans la moitié paire ou impaire de la tuile.
  const std::uint32_t base =
      smem_u32(s) + static_cast<std::uint32_t>(((lane & 15) * kLds + (lane >> 4) * 8) * 2);
  const uint4* wl = w + lane;
  const auto fetch = [&](uint4(&b)[kNP], int tap, int sub) {
    const long ks = static_cast<long>(tap) * kcs + q * kSub + sub;
#pragma unroll
    for (int np = 0; np < kNP; ++np) b[np] = __ldg(wl + (ks * kNP + np) * 32);
  };
  // Le pas sub de la prise (dy, col0) : les fragments A depuis la tuile, puis les mma sur les fragments b.
  const auto step = [&](const uint4(&b)[kNP], int dy, int col0, int sub) {
    std::uint32_t a[kMF][4];
#pragma unroll
    for (int f = 0; f < kMF; ++f) {
      const int row = (warp * Rows + (f >> 1)) * S + dy;
      const int col = 16 * (f & 1) + col0;
      ldmatrix4(a[f], base + static_cast<std::uint32_t>(((row * G::kIC + col) * kLds + sub * 16) * 2));
    }
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int np = 0; np < kNP; ++np) {
        acc[f][2 * np].mma(a[f], b[np].x, b[np].y);
        acc[f][2 * np + 1].mma(a[f], b[np].z, b[np].w);
      }
  };
  const auto promote = [&] {
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].promote();
  };
  if constexpr (Ahead) {
    uint4 b[kSub][kNP];  // la prise suivante
#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) fetch(b[sub], t0, sub);
#pragma unroll 1
    for (int tap = t0; tap < t1; ++tap) {
      const int dy = tap / KH, dx = tap - dy * KH;
      const int col0 = S == 1 ? dx : ((dx & 1) != 0 ? G::kEven : 0) + (dx >> 1);
      uint4 cur[kSub][kNP];
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub)
#pragma unroll
        for (int np = 0; np < kNP; ++np) cur[sub][np] = b[sub][np];
      if (tap + 1 < t1)
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) fetch(b[sub], tap + 1, sub);
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) step(cur[sub], dy, col0, sub);
      promote();
    }
  } else {
    uint4 b[kNP];
    fetch(b, t0, 0);
#pragma unroll 1
    for (int tap = t0; tap < t1; ++tap) {
      const int dy = tap / KH, dx = tap - dy * KH;
      const int col0 = S == 1 ? dx : ((dx & 1) != 0 ? G::kEven : 0) + (dx >> 1);
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) {
        uint4 next[kNP];
#pragma unroll
        for (int np = 0; np < kNP; ++np) next[np] = b[np];
        if (sub + 1 < kSub)
          fetch(next, tap, sub + 1);
        else if (tap + 1 < t1)
          fetch(next, tap + 1, 0);
        step(b, dy, col0, sub);
#pragma unroll
        for (int np = 0; np < kNP; ++np) b[np] = next[np];
      }
      promote();
    }
  }
}

