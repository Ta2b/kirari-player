"""Extrait à l'identique les opérations de transport et de produit matriciel du direct C64."""
import argparse
import hashlib
from pathlib import Path
import shutil


def extract_kernel(header, out):
    source = header.read_bytes()
    expected = "111afed181be68218407fe6887869f6a88c33cb63342dc2655c92b6b54c33f96"
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"{header} a changé : revalider les plages du témoin")
    lines = source.decode().splitlines(keepends=True)
    transport = "".join(lines[108:132])
    mma = "".join(lines[153:158])
    declarations = "#include <cuda_runtime.h>\n#include <cstdint>\n"
    wrapper = """extern "C" __global__ void mesure(std::uint32_t* sortie, const uint4* entree) {
  __shared__ uint4 tuile[32];
  unsigned int lane = threadIdx.x & 31;
  auto adresse = smem_u32(tuile + lane);
  cp_async16(adresse, entree + lane, true);
  cp_async_wait_all();
  std::uint32_t a[4];
  ldmatrix4(a, adresse);
  uint4 b = lds128(adresse);
  Fragment frag{};
  frag.mma(a, b.x, b.y);
  sortie[2 * lane] = frag.r[0];
  sortie[2 * lane + 1] = frag.r[1];
}
"""
    out.write_text(declarations + transport + "\nstruct Fragment {\n  std::uint32_t r[2];\n" + mma + "};\n" + wrapper)
    only_mma = """extern "C" __global__ void mesure(std::uint32_t* sortie, const std::uint32_t* entree) {
  const unsigned lane = threadIdx.x & 31;
  const auto* in = entree + lane * 6;
  std::uint32_t a[4] = {in[0], in[1], in[2], in[3]};
  Fragment frag{};
  frag.mma(a, in[4], in[5]);
  sortie[2 * lane] = frag.r[0];
  sortie[2 * lane + 1] = frag.r[1];
}
"""
    out.with_name("mma-seul.cu").write_text(
        declarations + "struct Fragment {\n  std::uint32_t r[2];\n" + mma + "};\n" + only_mma)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worktree", type=Path)
    parser.add_argument("resultats", type=Path)
    args = parser.parse_args()
    args.resultats.mkdir(parents=True, exist_ok=True)
    native = args.worktree / "src/gpu/cuda/backend"
    header = native / "span_native16_kernels.cuh"
    for path in (header, native / "span_native_conv.cuh", args.worktree / "build/nvidia-specialise/reference-c64/reference.cu"):
        shutil.copyfile(path, args.resultats / path.name)
    extract_kernel(header, args.resultats / "fragment.cu")
