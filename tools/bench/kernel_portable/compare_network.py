"""Contrôle les sorties NCHW FP16 de réseaux complets sur la même capture."""
import argparse
import json
from pathlib import Path

import numpy as np


def quality(reference, candidate):
    shape = 3 * 2160 * 3840
    inputs = []
    for path in (reference,candidate):
        if path.stat().st_size != shape * 2:
            raise ValueError(f"Taille NCHW FP16 4K incorrecte pour {path}")
        inputs.append(np.memmap(path,"<f2","r",shape=(shape,)))
    square = peak = 0.0
    equal = 0
    for start in range(0,shape,65536):
        a,b = [v[start:start+65536] for v in inputs]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Composante non finie après {start} valeurs")
        equal += int(np.count_nonzero(a.view("<u2")==b.view("<u2")))
        diff = np.clip(a.astype(np.float64),0,1)-np.clip(b.astype(np.float64),0,1)
        square += np.sum(diff**2)
        peak = max(peak,float(np.max(np.abs(diff))))
    return {"codes":shape,"codes_identiques":equal,"rms":float(np.sqrt(square/shape)),"maximum":peak,
            "psnr_db":None if square==0 else float(-10*np.log10(square/shape))}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path);p.add_argument("sortie",type=Path)
    p.add_argument("--rapport",type=Path)
    args=p.parse_args()
    record=json.dumps(quality(args.reference,args.sortie),ensure_ascii=False,indent=2)
    if args.rapport:args.rapport.write_text(record+"\n")
    print(record)
