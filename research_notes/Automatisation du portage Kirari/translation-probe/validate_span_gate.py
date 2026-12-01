#!/usr/bin/env python3
"""CPU-only candidate gate, exact RC11 peak convention and prospective strict floor."""

import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    d=Path(sys.argv[1]); out=d/'slang-gate.json'
    assert not out.exists()
    text=(d/'gate-export.log').read_text()
    m=re.search(r'^PASS exact gate floor=([0-9.]+) base=([0-9.]+)$',text,re.M)
    assert m and abs(float(m[1])-75.5711)<1e-4 and abs(float(m[2])-75.6937)<1e-4
    count=3*2160*3840
    twin=d/'gate-twin.f32';candidate=d/'gate-candidate.f16';input_=d/'gate-input.f16'
    assert twin.stat().st_size==count*4 and candidate.stat().st_size==count*2
    assert input_.stat().st_size==3*1080*1920*2
    a=np.memmap(twin,mode='r',dtype='<f4',shape=(count,))
    b=np.memmap(candidate,mode='r',dtype='<f2',shape=(count,))
    diff=0.;peak=0.;finite=True
    for start in range(0,count,1<<20):
        x=a[start:start+(1<<20)].astype(np.float64)
        y=b[start:start+(1<<20)].astype(np.float64)
        finite &= bool(np.isfinite(x).all() and np.isfinite(y).all())
        if not finite: break
        peak=max(peak,float(np.max(np.abs(x))))
        diff+=float(np.sum((x-y)**2,dtype=np.float64))
    db=min(200.,10.*math.log10(peak**2*count/diff)) if finite and peak>0 and diff>0 else (200. if finite and diff==0 else None)
    floor=float(m[1]); threshold=75.5711
    passed=bool(db is not None and db>=threshold)
    result={'scope':'exact RC11 gate drawn input/FP32 twin, challenger prospective ≥75.5711 dB; no timing',
            'floor_db':floor,'base_db':float(m[2]),'threshold_db':threshold,'candidate_db':db,
            'rc11_code_threshold_db':floor-.5,'rc11_historical_rule_pass':bool(db is not None and db>=floor-.5),
            'meets_reference_floor':bool(db is not None and db>=floor),'strict_pass':passed,'finite':finite,
            'input_sha256':sha(input_),'twin_sha256':sha(twin),'candidate_sha256':sha(candidate),
            'gate_log_sha256':sha(d/'gate-export.log'),'candidate_log_sha256':sha(d/'slang-quality.log')}
    out.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
    return 0 if passed else 1


if __name__=='__main__':sys.exit(main())
