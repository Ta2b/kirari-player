"""Petite adaptation CUDA Driver pour qualifier le source HIP commun sur NVIDIA."""
from contextlib import contextmanager

from triton_hip import C, I, P, PP, U, Z


class CudaProbe:
    def __init__(self):
        self.api = C.CDLL("libcuda.so.1")
        for alias, symbol, signature in (
            ("init", "cuInit", [U]),
            ("retain", "cuDevicePrimaryCtxRetain", [PP, I]),
            ("release", "cuDevicePrimaryCtxRelease_v2", [I]),
            ("current", "cuCtxSetCurrent", [P]),
            ("hipDeviceGetName", "cuDeviceGetName", [P, I, I]),
            ("hipModuleLoad", "cuModuleLoad", [PP, C.c_char_p]),
            ("hipModuleGetFunction", "cuModuleGetFunction", [PP, P, C.c_char_p]),
            ("hipModuleUnload", "cuModuleUnload", [P]),
            ("hipModuleLaunchKernel", "cuLaunchKernel", [P, U, U, U, U, U, U, U, P, PP, PP]),
            ("hipMalloc", "cuMemAlloc_v2", [PP, Z]),
            ("hipFree", "cuMemFree_v2", [P]),
            ("hipMemset", "cuMemsetD8_v2", [P, C.c_ubyte, Z]),
            ("upload", "cuMemcpyHtoD_v2", [P, P, Z]),
            ("download", "cuMemcpyDtoH_v2", [P, P, Z]),
            ("hipDeviceSynchronize", "cuCtxSynchronize", []),
            ("event", "cuEventCreate", [PP, U]),
            ("hipEventDestroy", "cuEventDestroy_v2", [P]),
            ("hipEventRecord", "cuEventRecord", [P, P]),
            ("hipEventSynchronize", "cuEventSynchronize", [P]),
            ("hipEventElapsedTime", "cuEventElapsedTime", [C.POINTER(C.c_float), P, P]),
        ):
            func = getattr(self.api, symbol)
            func.argtypes = signature
            func.restype = I
            func.errcheck = self.check
            setattr(self, alias, func)

    @staticmethod
    def check(code, func, _):
        if code:
            raise RuntimeError(f"{func.__name__} : statut CUDA {code}")

    @contextmanager
    def device(self, ordinal):
        self.init(0)
        context = P()
        self.retain(C.byref(context), ordinal)
        try:
            self.current(context)
            yield self
        finally:
            self.current(None)
            self.release(ordinal)

    def hipMemcpy(self, dst, src, length, direction):
        (self.upload if direction == 1 else self.download)(dst, src, length)

    def hipEventCreate(self, ptr):
        self.event(ptr, 0)
