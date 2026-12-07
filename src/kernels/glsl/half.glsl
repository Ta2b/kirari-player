// L'arrondi au float16 des noyaux Vulkan, écrit en float : unpackHalf2x16(packHalf2x16(v)) se replie en v chez
// certains compilateurs (llvmpipe : 60 cas sur 60), et le noyau ne ferait alors plus l'arrondi que la
// référence CPU et le noyau CUDA font.
#ifndef KIRARI_HALF_GLSL
#define KIRARI_HALF_GLSL

// v arrondi au float16 le plus proche, moitié vers le pair : la valeur que l'écriture d'un float16_t garde.
// Multiplier et diviser par une puissance de deux sont exacts ; sous 2^-14, le pas des sous-normaux (2^-24).
// Au-delà de 65504, l'infini ou NaN : rendus tels quels.
float half_rounded(float v) {
  float a = abs(v);
  if (!(a < 65504.0)) return v;
  int e = a < 6.103515625e-05 ? -14 : ((floatBitsToInt(a) >> 23) - 127);
  float scale = ldexp(1.0, 10 - e);
  return roundEven(v * scale) / scale;
}

#endif
