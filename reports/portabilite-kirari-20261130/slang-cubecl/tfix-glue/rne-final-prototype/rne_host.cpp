// Test CPU de la source GLSL exacte, intrinsics bit-cast remplacés par C++ standard.
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>

using uint=std::uint32_t;
static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native==std::endian::little);
uint floatBitsToUint(float x){return std::bit_cast<uint>(x);}
float uintBitsToFloat(uint x){return std::bit_cast<float>(x);}
int findMSB(uint x){return 31-std::countl_zero(x);}
#include "round_half_bits.glsl"

int main(){
    uint b;
    while(std::cin.read(reinterpret_cast<char*>(&b),sizeof(b))){
        const uint out=floatBitsToUint(round_half(uintBitsToFloat(b)));
        std::cout.write(reinterpret_cast<const char*>(&out),sizeof(out));
    }
    return std::cin.eof()&&std::cin.gcount()==0&&std::cout.good()?0:1;
}
