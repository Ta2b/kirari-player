#!/usr/bin/env python3
"""Traduit et valide syntaxiquement les sondes ; n'instancie aucun runtime GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys

import crosstl


def main():
    directory = Path(__file__).resolve().parent
    slangc = Path(sys.argv[1]).resolve()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(slangc.parent.parent / "lib")
    cases = {"scalar": (64, "scalar"), "shared": (64, "shared_probe"),
             "shuffle_full": (32, "shuffle_full"),
             "shuffle_mask": (32, "shuffle_mask"), "inline_ptx": (32, "inline_ptx")}
    records = {}
    for case, (threads, entry) in cases.items():
        src = directory / f"{case}.cu"
        out = directory / f"{case}.generated.slang"
        target = directory / f"{case}.generated.spv"
        record = {"threads": threads}
        try:
            code = crosstl.translate(str(src), backend="slang", format_output=False,
                                     source_options={"threadgroup_size": (threads, 1, 1)})
            out.write_text(code, encoding="utf-8")
            record["translation"] = "emitted"
        except Exception as e:
            record["translation"] = "refused"
            record["diagnostic"] = f"{type(e).__name__}: {e}"
            records[case] = record
            continue
        step = subprocess.run([str(slangc), str(out), "-entry", entry,
                               "-target", "spirv", "-profile", "spirv_1_5",
                               "-o", str(target)], env=env, capture_output=True, text=True)
        record["slangc_exit"] = step.returncode
        record["slangc_diagnostic"] = step.stderr
        if step.returncode == 0:
            val = subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(target)],
                                 capture_output=True, text=True)
            record["spirv_val_exit"] = val.returncode
            record["spirv_val_diagnostic"] = val.stderr
        records[case] = record
    serialized = json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    (directory / "results.json").write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
