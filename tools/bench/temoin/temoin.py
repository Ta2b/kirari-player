#!/usr/bin/env python3
"""Témoin d'un changement du backend NVIDIA : exports sans perte d'un clip, avant / après, comparés.

Un même binaire du lecteur, deux modules (le backend d'avant et celui d'après, échangés à côté du binaire) :
seul le backend change, le reste de la chaîne est identique. Chaque interpolation (rife, drba, gmfss) est
exportée par les deux modules ; RIFE et DistilDRBA se jugent au bit (framemd5), GMFSS, non déterministe
(atomiques), au PSNR contre son propre bruit (deux lancements du module d'avant).

  temoin.py --lecteur build/…/src/app/kirari --avant avant.so --apres apres.so \\
            --donnees <dossier de réglages> --clip clip.mkv [--sortie dossier] [--interp rife,drba,gmfss]

Chaque export doit avoir tourné sur le moteur attendu (--moteur, cuda par défaut) : sinon, si le verdict des noyaux
envoie la chaîne sur Vulkan, les deux exports sont Vulkan et « identiques au bit » ne prouve rien. Le journal du
lancement doit nommer ce moteur dans la ligne « export : » (le SPAN de la chaîne, « · cuda · », ou DistilDRBA
« Direct CUDA ») et ne pas dire « la chaîne passe sur » : la chaîne des réglages garde donc SPAN, ou DistilDRBA direct.

Le dossier de réglages est recopié pour chaque lancement (play.toml, settings.toml : la chaîne voulue). Le
verdict du RIFE natif est gardé par identité de code (verdict/rife_native_verdict.h) : un changement qui ne
touche pas le code de RIFE le reprend tel quel. Les lancements se sérialisent sur le verrou du banc GPU
(--verrou), comme les autres bancs.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile


def moteur_refuse(journal, moteur):
    """La raison pour laquelle ce journal ne prouve pas un export sur le moteur voulu, ou None."""
    if "verdict des noyaux : la chaîne passe sur" in journal:
        return "le verdict des noyaux a envoyé la chaîne sur Vulkan"
    lignes = [l for l in journal.splitlines() if "export : " in l and " ; " in l]
    if not lignes:
        return "aucune ligne « export : » au journal"
    # « Direct CUDA » passe par i18n::tr : le journal le porte dans la langue de l'interface.
    nommes = [f" · {moteur} · "] + ([" · Direct CUDA", " · CUDA direct"] if moteur == "cuda" else [])
    if not any(n in l for l in lignes for n in nommes):
        return f"la chaîne exportée ne nomme pas le moteur {moteur} : {lignes[0].split(' ; ')[-1]}"
    return None


def export(args, module, interp, out_dir, tag):
    data = os.path.join(out_dir, f"donnees-{tag}")
    shutil.rmtree(data, ignore_errors=True)
    shutil.copytree(args.donnees, data, ignore=shutil.ignore_patterns("kirari.log*", "resume.tsv*"))
    shutil.copy(module, args.module_installe)
    mkv = os.path.join(out_dir, f"{tag}.mkv")
    cmd = ["flock", args.verrou, args.lecteur, "--debug", f"--data-dir={data}", "--mute", "--start=0",
           f"--keys=1:export-lossless={mkv}", f"--motion={interp}", args.clip]
    with open(os.path.join(out_dir, f"{tag}.log"), "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    if not os.path.exists(mkv):
        sys.exit(f"{tag} : pas d'export (voir {tag}.log)")
    journal_path = os.path.join(data, "kirari.log")
    if not os.path.exists(journal_path):
        journal_path = os.path.join(out_dir, f"{tag}.log")
    with open(journal_path, encoding="utf-8", errors="replace") as f:
        refus = moteur_refuse(f.read(), args.moteur)
    if refus:
        sys.exit(f"{tag} : {refus} (voir {journal_path})")
    return mkv


def framemd5(mkv):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", mkv, "-map", "0:v", "-f", "framemd5", "-"],
                         capture_output=True, text=True, check=True).stdout
    return [l.split(",")[-1].strip() for l in out.splitlines() if not l.startswith("#")]


def psnr(a, b):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", a, "-i", b, "-lavfi", "[0:v][1:v]psnr=stats_file=-",
                          "-f", "null", "-"], capture_output=True, text=True, check=True).stdout
    v = [float(m.group(1).replace("inf", "1e9")) for m in re.finditer(r"psnr_avg:(\S+)", out)]
    d = [x for x in v if x < 1e8]
    return len(v), len(d), (min(d) if d else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lecteur", required=True)
    p.add_argument("--avant", required=True)
    p.add_argument("--apres", required=True)
    p.add_argument("--donnees", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--sortie", default=None)
    p.add_argument("--interp", default="rife,drba,gmfss")
    p.add_argument("--moteur", default="cuda", help="le moteur que chaque export doit nommer au journal")
    p.add_argument("--verrou", default=os.path.expanduser("~/kirari-reports/gpu-bench.lock"))
    args = p.parse_args()
    lecteur_dir = os.path.dirname(os.path.realpath(args.lecteur))
    args.module_installe = os.path.realpath(os.path.join(lecteur_dir, "kirari_backend_cuda.so"))
    out_dir = args.sortie or tempfile.mkdtemp(prefix="temoin-")
    os.makedirs(out_dir, exist_ok=True)
    garde = os.path.join(out_dir, "module-installe.so")
    shutil.copy(args.module_installe, garde)
    ok = True
    try:
        for interp in args.interp.split(","):
            a = export(args, args.avant, interp, out_dir, f"{interp}-avant")
            b = export(args, args.apres, interp, out_dir, f"{interp}-apres")
            if interp == "gmfss":
                bruit = export(args, args.avant, interp, out_dir, f"{interp}-avant-2")
                n, d0, m0 = psnr(a, bruit)
                n, d, m = psnr(a, b)
                tenu = m is None or (m0 is not None and m >= m0 - 0.5)
                print(f"{interp} : {d}/{n} images différentes, PSNR min {m} dB ; bruit propre {d0} images, "
                      f"min {m0} dB : {'au niveau du bruit' if tenu else 'AU-DELÀ DU BRUIT'}")
                ok &= tenu
            else:
                fa, fb = framemd5(a), framemd5(b)
                diff = sum(x != y for x, y in zip(fa, fb)) + abs(len(fa) - len(fb))
                print(f"{interp} : {'identiques au bit' if diff == 0 else f'{diff} images différentes'} "
                      f"({len(fa)} images)")
                ok &= diff == 0
            for f in (a, b) + ((bruit,) if interp == "gmfss" else ()):
                os.remove(f)
    finally:
        shutil.copy(garde, args.module_installe)
    print("témoin tenu" if ok else "témoin NON tenu")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
