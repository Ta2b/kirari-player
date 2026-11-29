"""Contrôle limité à C1 et au greffon de banc pour comparer deux types d'accumulation."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace

import c1_bords
import c1_interieur as core
import numpy as np


ALGORITHM = ("algorithm = <lhs_precision_type = f16, rhs_precision_type = f16, accumulation_type = f16, "
             "lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, "
             "allow_imprecise_accumulation = false>")


def prepare(args, out, env):
    from jaxlib import _jax

    # Les deux modules sont compilés à partir du candidat plein cadre déjà qualifié.
    # Dans la branche demi, la seule différence avant PJRT est l'attribut d'un seul dot.
    text = args.source.read_text()
    pattern = r"(%dot = stablehlo\.dot_general %windows, %w, [^\n]*?precision = \[DEFAULT, DEFAULT\]) :"
    half, count = re.subn(pattern, r"\1, " + ALGORITHM + " :", text)
    core.require(count == 1 and text.count("%edge_dot = stablehlo.dot_general ") == 1, "les deux GEMM de C1 sont requis")
    inspections = {}
    for name, src in (("fp32", text), ("fp16", half)):
        path = out / (name + ".mlir")
        path.write_text(src)
        raw = _jax.mlir.mlir_module_to_xla_computation(src, False, False).as_serialized_hlo_module_proto()
        marked = out / (name + ".hlo.pb")
        marked.write_bytes(core.annotated(raw, [core.NAME]))
        exe = core.cache(path)
        # Garder en clair les motifs de refus de l'autotuner, y compris si aucun plan n'est admissible.
        with (out / (name + ".log")).open("w") as stream:
            result = subprocess.run([args.compile, args.plugin, "hlo", marked, exe], env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            return inspections, {name: result.returncode}
        inspection = out / name
        inspection.mkdir(exist_ok=True)
        inspections[name] = core.check_executable(exe, inspection, edges=True, accumulator=name.upper().replace("P", ""))
        helpers = [s for s in inspections[name]["sass"] if core.NAME not in s["thunk"]]
        core.require(any("HMMA.16816.F32" in s["hmma"] for s in helpers), "le petit GEMM des bords doit employer FP32")
    return inspections, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "entree", "plugin", "compile", "banc", "resultats"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--temp", type=Path)
    args = parser.parse_args()
    out = args.resultats.resolve()
    out.mkdir(exist_ok=True)
    env = core.cuda_environment(args.plugin)
    env["LD_LIBRARY_PATH"] = (args.plugin.parents[2] / "zml-ld-library-path").read_text().strip()
    env["XLA_FLAGS"] += " --xla_disable_hlo_passes=algorithm-checker"
    env["TF_CPP_VMODULE"] = env["ABSL_VMODULE"] = "autotuner=3,codegen_orchestrator=2"
    report = {"flags_communs": env["XLA_FLAGS"], "sha256": {k: core.digest(getattr(args, k))
              for k in ("source", "entree", "plugin", "compile", "banc")}}
    with core.essai_exclusif():
        inspections, failed = prepare(args, out, env)
        report["refus"] = failed
        report["inspections"] = inspections
        if not failed:
            names = ["fp32", "fp16"]
            side = [{x["thunk"]: x["cubin_sha256"] for x in inspections[n]["sass"] if core.NAME not in x["thunk"]} for n in names]
            report["noyaux_bords_identiques"] = side[0] == side[1]
            with tempfile.TemporaryDirectory(dir=args.temp) as temporary:
                working = Path(temporary)
                for n in names:
                    program = out / f"{n}.mlir"
                    (working / program.name).symlink_to(program)
                    core.cache(working / program.name).symlink_to(core.cache(program))
                (working / "entree.fp16").symlink_to(args.entree.resolve())
                shape = [1, core.H, core.W, core.C]
                (working / "case.json").write_text(json.dumps({"variants": names, "inputs": [{"file":"entree.fp16", "shape":shape}],
                                                                "output":shape, "reuse_executables": True}))
                with (out / "mesure.tsv").open("w") as stream:
                    subprocess.run([args.banc, "measure-fragment", args.plugin, working, "60", "12"],
                                   check=True, stdout=stream, stderr=subprocess.STDOUT, env=env)
                report.update(rounds=[], memory_bytes={})
                core.records(SimpleNamespace(passes=60), (out / "mesure.tsv").read_text(), report, names)
                results = [np.memmap(working / f"{n}.fp16", "<f2", "r") for n in names]
                report["comparaison"] = c1_bords.comparison(*results, core.H, core.W, core.C)
    (out / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "inspections"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
