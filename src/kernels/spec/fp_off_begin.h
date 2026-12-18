// Opens a region where a × b + c is not contracted into an FMA: the inline formulas of spec/ are evaluated in
// the file that includes them, with its options; the region makes their roundings those written here without
// imposing -ffp-contract=off on the rest of the player. Closed by fp_off_end.h. No guard: each spec/ header
// includes it once. MSVC does not contract under /fp:precise. Nothing under GCC: `#pragma GCC optimize` gives
// the functions an optimization attribute that their callers outside kernels do not have, and GCC then
// refuses to inline them; kernels and the tests (kirari_add_unit_tests) are compiled with -ffp-contract=off,
// and the rest of the player does not need the contract's roundings to the bit.
// NOLINTBEGIN(llvm-header-guard)
#if defined(__CUDACC__)
// nvcc: the CUDA ports follow their own settings.
#elif defined(__clang__)
#pragma float_control(push)
#pragma clang fp contract(off)
#endif
// NOLINTEND(llvm-header-guard)
