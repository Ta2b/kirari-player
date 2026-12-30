#!/usr/bin/env python3
"""What Apple's compiler makes of our kernels on a chip nobody has at hand: registers, spills, code size.

metal_registers.py [--arch g16s]... [--jobs N] <folder of .metal>

macOS with Xcode's Metal toolchain; no Metal 4 GPU needed. Each source goes through metal, metallib then metal-tt,
which produces the machine code of a given chip: g13g is an M1, g16s an M4 Pro or Max. A line per source and chip:

  TT|<file>|<chip>|regs=96|spill=160|text=9056|front=0.2|back=0.3|<the line of index.txt>

The archive says neither registers nor spills in clear. They are two fields of the table __GPU_METADATA of the inner
Mach-O (a FlatBuffer), recognized on small kernels that keep 4 to 256 values alive at once: field 0 of the pipeline
counts the 32-bit registers (capped at 128 on an M1, 96 on an M4), field 14 the bytes that each lane sends to memory
beyond them. An Xcode that moves these fields would show it there first: check_fields compiles two of these kernels
before the rest and stops if they no longer read as expected.
"""

import argparse
import concurrent.futures
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

MACHO = b"\xcf\xfa\xed\xfe"
REGISTERS, SPILL = 0, 14


# --- Reading the archive ---

def sections(data: bytes, start: int):
    """The sections of the Mach-O at `start`: segment, name, contents."""
    at = start + 32
    for _ in range(struct.unpack_from("<I", data, start + 16)[0]):
        command, size = struct.unpack_from("<II", data, at)
        if command == 0x19:  # LC_SEGMENT_64
            for k in range(struct.unpack_from("<I", data, at + 64)[0]):
                head = at + 72 + 80 * k
                name, segment = (data[head + i:head + i + 16].rstrip(b"\0").decode() for i in (0, 16))
                _, length, offset = struct.unpack_from("<QQI", data, head + 32)
                yield segment, name, data[start + offset:start + offset + length]
        at += size


def field(table: bytes, at: int, index: int):
    """Where the field of a FlatBuffer table starts, None when it has its default value."""
    vtable = at - struct.unpack_from("<i", table, at)[0]
    if 4 + 2 * index >= struct.unpack_from("<H", table, vtable)[0]:
        return None
    offset = struct.unpack_from("<H", table, vtable + 4 + 2 * index)[0]
    return at + offset if offset else None


def read_archive(data: bytes) -> dict[str, int]:
    """Registers, spilled bytes and code size of the only pipeline of an archive."""
    inner = data.find(MACHO, 4)
    out = {"regs": 0, "spill": 0, "text": 0}
    for segment, name, contents in sections(data, inner):
        if name == "__text":
            out["text"] = len(contents)
        elif segment == "__GPU_METADATA":
            root = struct.unpack_from("<I", contents, 0)[0]
            link = field(contents, root, 0)
            pipeline = link + struct.unpack_from("<I", contents, link)[0]
            for key, index in (("regs", REGISTERS), ("spill", SPILL)):
                at = field(contents, pipeline, index)
                if at is not None:
                    out[key] = struct.unpack_from("<I", contents, at)[0]
    return out


# --- Compiling ---

def run(*command: str) -> None:
    done = subprocess.run(["xcrun", "-sdk", "macosx", *command], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{command[0]}: {done.stderr.strip()[:2000]}")


def compile_source(source: pathlib.Path, work: pathlib.Path, archs: list[str]):
    base = str(work / source.stem)
    begun = time.monotonic()
    run("metal", "-std=metal4.0", "-c", str(source), "-o", base + ".air")
    front = time.monotonic() - begun
    run("metallib", base + ".air", "-o", base + ".metallib")
    script = {"libraries": {"paths": [{"label": "L", "path": base + ".metallib"}]},
              "pipelines": {"compute_pipelines": [{"compute_function": "alias:L#main_entrypoint"}]}}
    pathlib.Path(base + ".mtlp-json").write_text(json.dumps(script))
    for arch in archs:
        begun = time.monotonic()
        run("metal-tt", "-arch", f"applegpu_{arch}", base + ".metallib", base + ".mtlp-json", "-o", f"{base}.{arch}")
        stats = read_archive(pathlib.Path(f"{base}.{arch}").read_bytes())
        yield arch, stats | {"front": round(front, 1), "back": round(time.monotonic() - begun, 1)}


def live_values(count: int) -> str:
    """A kernel that keeps `count` floats alive through a loop."""
    each = range(count)
    return "\n".join(
        ["#include <metal_stdlib>", "using namespace metal;",
         "kernel void main_entrypoint(device float* a [[buffer(0)]], device const float* k [[buffer(1)]],",
         "                            uint g [[thread_position_in_grid]]) {", f"float v[{count}];"]
        + [f"v[{i}] = a[g * {count} + {i}];" for i in each]
        + ["for (uint t = 0; t < 100; t++) { float x = k[g + t];"]
        + [f"v[{i}] = fma(v[{(i + 1) % count}], x, v[{i}]);" for i in each] + ["}"]
        + [f"a[g * {count} + {i}] = v[{i}];" for i in each] + ["}"])


def check_fields(work: pathlib.Path, archs: list[str]) -> None:
    read = {}
    for count in (32, 256):
        source = work / f"live{count}.metal"
        source.write_text(live_values(count))
        read[count] = dict(compile_source(source, work, archs))
    for arch in archs:
        few, many = read[32][arch], read[256][arch]
        if not (32 <= few["regs"] < 128 and few["spill"] == 0 and many["regs"] <= 256 and many["spill"] >= 512):
            sys.exit(f"{arch}: 32 and 256 live values read as {few} and {many}: the fields of the archive moved")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", action="append")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("folder", type=pathlib.Path)
    options = parser.parse_args()
    archs = options.arch or ["g13g", "g16s"]
    sources = sorted(options.folder.glob("*.metal"))
    index_file = options.folder / "index.txt"
    index = dict(line.split(" ", 1) for line in index_file.read_text().splitlines()) if index_file.exists() else {}
    refused = 0
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(options.jobs) as pool:
        work = pathlib.Path(folder)
        check_fields(work, archs)
        tasks = {source: pool.submit(lambda s: list(compile_source(s, work, archs)), source) for source in sources}
        for source, task in tasks.items():
            try:
                for arch, stats in task.result():
                    numbers = "|".join(f"{k}={v}" for k, v in stats.items())
                    print(f"TT|{source.stem}|{arch}|{numbers}|{index.get(source.stem, '')}", flush=True)
            except RuntimeError as error:
                refused += 1
                print(f"::error::{source.name}: {error}", flush=True)
    print(f"{len(sources) - refused} Metal sources compiled for {', '.join(archs)}, {refused} refused")
    return 1 if refused or not sources else 0


if __name__ == "__main__":
    sys.exit(main())
