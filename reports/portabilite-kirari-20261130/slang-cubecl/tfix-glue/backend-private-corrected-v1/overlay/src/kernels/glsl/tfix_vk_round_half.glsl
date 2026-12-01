// IEEE binary32 -> binary16 RNE -> binary32, frontière explicite sans pack/unpack
// que le pilote peut contracter en identité. La même source est compilée en C++
// pour le test exhaustif CPU avec les intrinsics bit-cast équivalents.
float round_half(float v){
    uint b=floatBitsToUint(v),sign=b&0x80000000u,m=b&0x7fffffffu;
    uint e=m>>23u;
    // Classe/sign des non-finis conservées ; NaN quiet canonique (payload non contractuel).
    if(e==255u)return uintBitsToFloat(sign|((m&0x007fffffu)!=0u?0x7fc00000u:0x7f800000u));
    // Normaux binary16 : supprimer 13 bits avec arrondissement tie-to-even et carry.
    if(e>=113u){
        if(e>142u)return uintBitsToFloat(sign|0x7f800000u);
        uint q=(m+0x00000fffu+((m>>13u)&1u))&0xffffe000u;
        return uintBitsToFloat(sign|(q>=0x47800000u?0x7f800000u:q));
    }
    // Sous la demi-ULP minimale binary16 : zéro signé. exp=102 inclut le tie 2^-25.
    if(e<102u)return uintBitsToFloat(sign);
    uint sig=(m&0x007fffffu)|0x00800000u,shift=126u-e;
    uint q=sig>>shift,rem=sig&((1u<<shift)-1u),mid=1u<<(shift-1u);
    if(rem>mid||(rem==mid&&(q&1u)!=0u))++q;
    if(q==0u)return uintBitsToFloat(sign);
    // q * 2^-24 représenté exactement en binary32, y compris q=1024 (min normal).
    int lead=findMSB(q);
    return uintBitsToFloat(sign|(uint(lead+103)<<23u)|((q<<(23u-uint(lead)))&0x007fffffu));
}
