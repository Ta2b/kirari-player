// CPU-only host bridge to the independent Kirari softsplat reference.
// No new mathematical implementation; avoid hundreds of MiB of intermediate files.
#include <algorithm>
#include <cstddef>
#include <vector>
#include "kernels/ref/gmfss.h"

using namespace kirari::kernels;

extern "C" int splat_memory_f32(const float* source, const float* motion, float* output,
                                int width, int height, int channels, float instant) noexcept {
  try {
    if(!source || !motion || !output || width<=0 || height<=0 || channels<=0 || channels>192 ||
       !(instant>0.F && instant<1.F)) return 1;
    const auto plane=static_cast<std::size_t>(width)*static_cast<std::size_t>(height);
    std::vector<PlaneF> data;data.reserve(static_cast<std::size_t>(channels));
    for(int c=0;c<channels;++c){auto& p=data.emplace_back(width,height);std::copy_n(source+static_cast<std::size_t>(c)*plane,plane,p.data.data());}
    ref::SplatMotion m{.planes={PlaneF(width,height),PlaneF(width,height),PlaneF(width,height)}};
    for(std::size_t c=0;c<3;++c)std::copy_n(motion+c*plane,plane,m.planes[c].data.data());
    auto result=ref::soft_splat(data,m,instant);if(!result || result->size()!=static_cast<std::size_t>(channels))return 2;
    for(std::size_t c=0;c<result->size();++c)std::copy_n((*result)[c].data.data(),plane,output+c*plane);
    return 0;
  } catch(...) {return 3;}
}
