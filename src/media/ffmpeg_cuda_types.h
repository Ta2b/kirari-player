#pragma once
// Les types du pilote CUDA qu'attend libavutil/hwcontext_cuda.h (depuis FFmpeg 9.1, aussi CUarray et
// CUDA_ARRAY3D_DESCRIPTOR), sans en-tête du kit CUDA : ceux de nv-codec-headers (dynlink_cuda.h) quand il
// est là, sinon (macOS) les mêmes déclarations. À inclure avant hwcontext_cuda.h.
#include <cstddef>

#if __has_include(<ffnvcodec/dynlink_cuda.h>)
#include <ffnvcodec/dynlink_cuda.h>
#else
#define CUDA_VERSION 7050
using CUcontext = struct CUctx_st*;
using CUstream = struct CUstream_st*;
using CUarray = struct CUarray_st*;
struct CUDA_ARRAY3D_DESCRIPTOR {
  std::size_t Width;
  std::size_t Height;
  std::size_t Depth;
  int Format;  // CUarray_format : un enum de la taille d'un int
  unsigned int NumChannels;
  unsigned int Flags;
};
#endif
