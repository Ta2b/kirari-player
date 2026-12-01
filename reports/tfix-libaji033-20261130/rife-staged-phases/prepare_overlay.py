"""Prépare un couple A/B privé et imprime les commandes ptxas ; ne les exécute jamais."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex


HERE = Path(__file__).resolve().parent
TU = "src/gpu/cuda/backend/rife_native_glue.cu"
PINNED = {
    "d521cfa5386340cf8e120c969fa0df610d17a67d9f087ae4dcc0af7fb45de81b": "main",
    "88a08d53f6a09fb9394e8e18349b56c26f244cb57f734a2c59999494fca1f01c": "11.5-stock",
    "37743203a13804cf87f4aae08aa037d5826928056eb7660464684da0eda9a776": "11.5-a0-crd-env0",
}
GLUE_HEADER_SHA = "0bedd53bd96020889b993c20f473bf7754884f516562880ffcbec96d3081e6ee"
INSERT_AT = "struct Narrow {\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"ancre absente ou ambiguë : {before!r}")
    return text.replace(before, after, 1)


def transform(original, helper, version):
    private = version != "main"
    indent = "    " if private else "  "
    phase = (f"{indent}stage_motion<K, N, Fixed>(s, g, src, x0, y0);\n"
             f"{indent}warp_staged_tile<N, Packed>(s, g, x0, y0);\n")
    cond = "K == 4 && Packed && Fixed" + (" && A == Acc::kF16" if private else "")
    grouped = (f"{indent}if constexpr ({cond}) {{\n"
               f"{indent}  stage_motion_warp_grouped<K, N, Packed, Fixed>(s, g, src, x0, y0);\n"
               f"{indent}}} else {{\n"
               + "".join("  " + line for line in phase.splitlines(keepends=True))
               + f"{indent}}}\n")
    result = replace_once(original, phase, grouped)
    return replace_once(result, INSERT_AT, helper + "\n" + INSERT_AT)


def command_for(database, source, generated, obj):
    rows = [item for item in json.loads(database.read_text()) if item["file"].endswith("/" + TU)]
    if len(rows) != 1:
        raise ValueError("attendu : une commande de compilation CUDA pour la colle")
    row = rows[0]
    args = row.get("arguments") or shlex.split(row["command"])
    expected = {"-O3", "-DNDEBUG", "--generate-code=arch=compute_89,code=[sm_89]",
                "--ptxas-options=--verbose,--warn-on-spills"}
    if Path(args[0]).name != "nvcc" or not expected.issubset(args):
        raise ValueError("attendu : nvcc Release, SM89 réel et ptxas verbeux")
    if args.count("-o") != 1 or args.count("-c") != 1 or args[args.index("-c") + 1] != row["file"]:
        raise ValueError("forme de commande non reconnue")
    if any(arg.startswith(("-M", "--dependency", "--keep", "@")) for arg in args[1:]):
        raise ValueError("la commande écrit d’autres artefacts ou charge des arguments non vérifiables")
    recorded_root = Path(row["file"]).parents[4]
    base_root = source.parents[4]
    if source != Path(row["file"]):
        old_include = f"-I{recorded_root / 'src'}"
        if args.count(old_include) != 1:
            raise ValueError("racine d’en-têtes de la commande non reconnue")
        args[args.index(old_include)] = f"-I{base_root / 'src'}"
        old_map = f"-ffile-prefix-map={recorded_root}=."
        if old_map in args:
            args[args.index(old_map)] = f"-ffile-prefix-map={base_root}=."
    args[args.index("-c") + 1] = str(generated)
    args[args.index("-o") + 1] = str(obj)
    return [str(arg) for arg in args]


def prepare(database, source, out):
    raw = source.read_bytes()
    source_sha = sha(raw)
    if not source.as_posix().endswith("/" + TU) or source_sha not in PINNED:
        raise ValueError("unité source non reconnue : pas de transformation")
    header = source.with_name("rife_glue.cuh")
    if sha(header.read_bytes()) != GLUE_HEADER_SHA:
        raise ValueError("contrat du flot/warp différent : pas de transformation")
    helper = (HERE / "staged_grouped.inc").read_text()
    candidate = transform(raw.decode(), helper, PINNED[source_sha]).encode()
    stock = out / "A" / source.name
    grouped = out / "B" / source.name
    obj = out / "probe.o"  # un seul objet à la fois ; aucun lien ni stage de lecture
    commands = {
        label: command_for(database, source, path, obj)
        for label, path in (("A", stock), ("B", grouped))
    }
    if obj.exists():
        raise ValueError("objet préexistant : refus")
    out.mkdir()  # exige un dossier neuf et un parent déjà existant
    for path, data in ((stock, raw), (grouped, candidate)):
        path.parent.mkdir()
        path.write_bytes(data)
    manifest = {"base": str(source), "version": PINNED[source_sha], "A_sha256": source_sha,
                "B_sha256": sha(candidate), "compile_db": str(database), "commands": commands}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compile_db", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path, help="dossier neuf, sous un parent existant")
    opts = parser.parse_args()
    out = opts.out.resolve()
    try:
        manifest = prepare(opts.compile_db.resolve(), opts.source.resolve(), out)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"Refus : {exc}\n")
    print(f"Base : {manifest['version']} / {manifest['A_sha256']}")
    print("Commandes à exécuter séquentiellement, seulement après autorisation :")
    for name, args in manifest["commands"].items():
        log = shlex.quote(str(out / f"{name}.ptxas.log"))
        print(f"(ulimit -f 4096; {shlex.join(args)} >{log} 2>&1)")


if __name__ == "__main__":
    main()
