// SPDX-License-Identifier: MPL-2.0
// Adaptateur pour le point d'entrée de calcul émis par Slang en C++.
#include "glue-cpu.cpp"

#if KIRARI_NCNN_F32
using Element = float;
#else
using Element = uint16_t;
#endif

static_assert(sizeof(GlueParams_0) == 22 * sizeof(uint32_t));

extern "C" void run_glue(GlueParams_0* config, uint16_t* pair, Element* ea, Element* eb, Element* y0,
                           Element* y1, Element* y2, Element* y3, Element* x, const size_t* sizes) {
  const uint32_t width = config->width_1 / config->reduce_0;
  const uint32_t height = config->height_1 / config->reduce_0;
  GlobalParams_0 globals{{pair, sizes[0]}, {ea, sizes[1]}, {eb, sizes[2]}, {y0, sizes[3]},
                         {y1, sizes[4]}, {y2, sizes[5]}, {y3, sizes[6]}, {x, sizes[7]}, config};
  ComputeVaryingInput dispatch{{0, 0, 0}, {(width + 7) / 8, (height + 7) / 8, 1}};
  main_0(&dispatch, nullptr, &globals);
}

extern "C" void round_glue(const float* values, uint16_t* output, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    output[i] = static_cast<uint16_t>(half_bits_0(values[i]));
  }
}
