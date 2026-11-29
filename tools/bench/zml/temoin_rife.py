#!/usr/bin/env python3
"""Rejoue l'export RIFE avec le réseau TensorRT entier et compare les deux exports conservés."""
import argparse
import json
from pathlib import Path
import re
import tomllib

from lecture import compare_frames, configuration, frames
from modeles import empreinte, measure
from serie import essai_exclusif


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lecture", type=Path, required=True, help="dossier du banc modeles.py avec export des deux moteurs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--analyser", action="store_true", help="relire un export déjà terminé dans --out")
    args = parser.parse_args()
    args.out = args.out.resolve()
    bench = args.lecture.resolve()
    saved = json.loads((bench / "configuration.json").read_text())["arguments"]
    def option(name, default=None):
        return saved[saved.index(name) + 1] if name in saved else default

    model = Path(option("--models"))
    if not model.name.startswith("rife_v") or "--rife-image" in saved:
        parser.error("un banc RIFE mouvement avec un modèle est requis")
    args.kirari_cuda = Path(option("--kirari-cuda"))
    expected = {Path(p): sha for sha, p in (line.split("  ", 1) for line in (bench / "SHA256").read_text().splitlines())}
    for path in (model, args.kirari_cuda, args.kirari_cuda.parent / "kirari_backend_tensorrt.so"):
        if expected.get(path) != empreinte(path):
            raise ValueError(f"{path} a changé depuis les exports")
    args.gpu = option("--gpu")
    args.motion_height = int(option("--motion-height", 720))
    args.facteur = int(option("--facteur", 2))
    args.sans_restauration = "--sans-restauration" in saved
    args.window = option("--window", "1600x900")
    args.ffmpeg, args.ffprobe, args.timeout = "ffmpeg", "ffprobe", 1800
    args.trace_zml, args.rife_image, args.canaux = False, False, {}
    clip = bench / "extrait-mouvement.mkv"
    previous = {label: bench / model.stem / f"qualité-{label}.mkv" for label in ("zml", "cuda-natif")}
    settings = args.out / "cuda-natif/play.toml"
    export = args.out / "qualité-tensorrt-entier.mkv"
    if not args.analyser:
        args.out.mkdir(parents=True, exist_ok=False)
        configuration(args.out / "cuda-natif", "cuda-natif")
        settings.write_text(settings.read_text().replace("[interpolation]\n", "[interpolation]\nrife_fused = false\n"))
        measure(args, args.out, model, "cuda-natif", 0, clip=clip, export=export)
    with settings.open("rb") as stream:
        if tomllib.load(stream)["interpolation"]["rife_fused"] is not False:
            raise ValueError("la configuration de l'export active le réseau découpé")
    log = (args.out / "export-cuda-natif.log").read_text()
    chaine = re.search(rf"export : [^\n]*FFV1[^\n]*RIFE ×{args.facteur} · " + re.escape(model.stem) + r" ·", log)
    if not chaine or not re.search(r"moteur RIFE aji-v3-[a-f0-9]{64}\.engine", log) or "RIFE fusionné chargé" in log:
        raise ValueError("le journal ne confirme pas le réseau TensorRT entier")
    fmt, pts = frames(args, export)
    if len(pts) <= len(frames(args, clip)[1]):
        raise ValueError("aucune interpolation dans l'export témoin")
    scores = {}
    for label, path in previous.items():
        if frames(args, path) != (fmt, pts):
            raise ValueError(f"format ou horodatages différents dans {path}")
        scores[label] = compare_frames(args, path, export, len(pts), label)
    signatures = {str(f): empreinte(f) for f in [model, args.kirari_cuda, clip, export, *previous.values()]}
    report = {"images": len(pts), "format": fmt, "psnr_minimal_contre_tensorrt_entier_db": scores, "sha256": signatures}
    (args.out / "rapport.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    with essai_exclusif():
        main()
