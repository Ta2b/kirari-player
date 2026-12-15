// L'arrondi au float16 des noyaux Vulkan, écrit en float : unpackHalf2x16(packHalf2x16(v)) se replie en v chez
// certains compilateurs (llvmpipe : 60 cas sur 60), et le noyau ne ferait alors plus l'arrondi que la
// référence CPU et le noyau CUDA font.
#ifndef KIRARI_HALF_GLSL
#define KIRARI_HALF_GLSL

// v arrondi au float16 le plus proche, moitié vers le pair : la valeur que l'écriture d'un float16_t garde.
// Multiplier par une puissance de deux est exact ; sous 2^-14, le pas des sous-normaux (2^-24). Les deux
// puissances, 2^(10 - e) et son inverse, sont écrites par leurs bits, sans ldexp ni division : mêmes valeurs.
// Au-delà de 65504, l'infini ou NaN : rendus tels quels.
float half_rounded(float v) {
  float a = abs(v);
  if (!(a < 65504.0)) return v;
  int e = max((floatBitsToInt(a) >> 23) - 127, -14);
  return roundEven(v * intBitsToFloat((137 - e) << 23)) * intBitsToFloat((117 + e) << 23);
}

#endif
