// Reference of the transfer functions and of the primaries conversion (spec/transfer.h), in float. Tests:
// tests/unit/kernels/transfer_test.cpp.
#pragma once

#include "kernels/image.h"
#include "kernels/spec/color.h"
#include "kernels/spec/transfer.h"

namespace kirari::kernels::ref {

// PQ: signal [0, 1] → cd/m² [0, 10000], and the inverse. Inputs clamped to their domain.
float pq_eotf(float signal);
float pq_inverse_eotf(float nits);

// HLG: scene light [0, 1] → signal [0, 1], and the inverse. Inputs clamped to [0, 1].
float hlg_oetf(float scene);
float hlg_inverse_oetf(float signal);

// Validated HLG display: peak Lw in [400, 2000] cd/m², black 0.
struct HlgDisplay {
  float peak = 1000.0F;
  float gamma = 1.2F;  // 1.2 + 0.42 log10(Lw / 1000)
};
Result<HlgDisplay> hlg_display(float peak_nits);

// HLG OOTF: RGB scene light [0, 1] → displayed light in cd/m².
Rgb hlg_ootf(const Rgb& scene, const HlgDisplay& display);

// sRGB: signal ↔ relative light [0, 1]. Inputs clamped to [0, 1].
float srgb_eotf(float signal);
float srgb_inverse_eotf(float light);

// Validated BT.1886 display: white Lw > black Lb ≥ 0, constants a and b precomputed.
struct Bt1886Display {
  float white = 1.0F;
  float black = 0.0F;
  float a = 1.0F;
  float b = 0.0F;
};
Result<Bt1886Display> bt1886_display(float white, float black);

// BT.1886: signal [0, 1] → luminance [Lb, Lw], and the inverse. Inputs clamped to their domain.
float bt1886_eotf(float signal, const Bt1886Display& display);
float bt1886_inverse_eotf(float light, const Bt1886Display& display);

// Matrix × linear RGB product, the matrix stored in float as in a port.
Rgb convert_primaries(const Rgb& linear, const Mat3& matrix);

}  // namespace kirari::kernels::ref
