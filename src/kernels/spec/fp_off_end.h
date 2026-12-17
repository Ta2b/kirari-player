// Closes the region opened by fp_off_begin.h.
// NOLINTBEGIN(llvm-header-guard)
#if defined(__CUDACC__)
// nvcc: the CUDA ports follow their own settings.
#elif defined(__clang__)
#pragma float_control(pop)
#endif
// NOLINTEND(llvm-header-guard)
