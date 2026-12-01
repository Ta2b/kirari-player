// Valeur FP32 exacte du résultat binary16, arrondi au plus proche et départage au pair.
// Le détour explicite par les bits préserve l'arrondi sur les pilotes qui l'élident
// lors d'un aller-retour immédiat PackHalf2x16 / UnpackHalf2x16.
float widen_half_rne(float value)
{
    uint bits = asuint(value);
    uint sign = bits & 0x80000000;
    uint magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000)
        return asfloat(sign | 0x7fc00000);
    if (magnitude >= 0x477ff000)
        return asfloat(sign | 0x7f800000);
    if (magnitude >= 0x38800000)
    {
        uint rounded = (magnitude + 0xfff + ((magnitude >> 13) & 1)) & 0x7fffe000;
        return asfloat(sign | rounded);
    }
    if (magnitude <= 0x33000000)
        return asfloat(sign);

    uint shift = 126 - (magnitude >> 23);
    uint fraction = (magnitude & 0x7fffff) | 0x800000;
    uint midpoint = 1u << (shift - 1);
    uint rounded = (fraction + midpoint - 1 + ((fraction >> shift) & 1)) >> shift;
    // Un sous-normal binary16 a pour unité 2⁻²⁴, exactement représentable en FP32.
    return asfloat(sign | asuint(float(rounded) * 0x1p-24));
}
