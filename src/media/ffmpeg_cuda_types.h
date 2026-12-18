#pragma once
// The CUDA driver types libavutil/hwcontext_cuda.h expects (since FFmpeg 9.1, also CUarray and
// CUDA_ARRAY3D_DESCRIPTOR), without a CUDA toolkit header: those of nv-codec-headers (dynlink_cuda.h) when
// present, otherwise (macOS) the same declarations. To be included before hwcontext_cuda.h.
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
  int Format;  // CUarray_format: an enum the size of an int
  unsigned int NumChannels;
  unsigned int Flags;
};
#endif
