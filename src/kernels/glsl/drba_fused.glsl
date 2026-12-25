// The instant of fused DistilDRBA (kernels/spec/drba_fused.h), read the same way by its glues and by its end.
#ifndef KIRARI_DRBA_FUSED_GLSL
#define KIRARI_DRBA_FUSED_GLSL

// The image warped with the middle one, as the graph chooses it: the first one if tau < 1, the last one
// otherwise; tau = 2 × plane 6 of pair01.
uint drba_side(float half_tau) {
  const float tau = 2.0 * half_tau;
  return clamp((1.0 - tau) * 4096.0, 0.0, 1.0) >= 0.5 ? 0u : 2u;
}

#endif  // KIRARI_DRBA_FUSED_GLSL
