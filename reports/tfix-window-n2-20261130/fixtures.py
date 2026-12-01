#!/usr/bin/env python3
"""Fenêtres S1 réelles du banc N2, oracle indépendant FP32 CPU. Aucun EP GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools/bench/span_native'), str(ROOT / 'tools/temporalfix')]
from prepare_tfix_block_inputs import pool_rgb48, pack_window, decode_command, array_digest
from prepare_rife_block_inputs import capture_model
from fused_reference import resize

H, W = 540, 960
CAPTURES = {
    2: ('/tmp/kirari-tfix-s1-b2-conf-first2-20261129/manifest.json',
        'b38d47630561ab2b2ecbdd0e761f9b4a46d2cd99e5b812aaf8f494baf1e41696'),
    13: ('/tmp/kirari-tfix-s1-conf-first13-20261129/manifest.json',
         'b73f11d3c5b6d783fa44a91f1d52c342d0566a17be75319315cbd09696670850'),
}

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def check(ok, why):
    if not ok:
        raise ValueError(why)

def generate(out):
    import onnxruntime as ort
    sources = []
    for first, (manifest, want) in CAPTURES.items():
        check(sha(manifest) == want, 'capture historique divergente')
        info = json.loads(Path(manifest).read_text())
        check(info['windows'][0]['first'] == first, 'identité fenêtre')
        check(sha(info['video']) == info['video_sha256'] and sha(info['model']) == info['model_sha256'], 'artefact historique divergent')
        sources.append((first, info, want))
    check(sources[0][1]['model_sha256'] == sources[1][1]['model_sha256'], 'modèles différents')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    original = onnx.load(sources[0][1]['model'])
    model = capture_model(original, {'output': [1, 3, H, W]})
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
    check(session.get_providers() == ['CPUExecutionProvider'], 'EP CPU attendu')
    out.mkdir(exist_ok=False)
    receipts = []
    for first, info, want in sources:
        window = info['windows'][0]
        prefix = f'first{first:03}'
        raw = subprocess.check_output(decode_command(Path(info['video']), first))
        rgb = np.frombuffer(raw, dtype='<u2').reshape(7,2*H,2*W,3)
        pooled = [pool_rgb48(frame) for frame in rgb]
        value = pack_window(pooled)
        check([array_digest(f) for f in pooled] == window['source_half_sha256'], 'sources pool divergentes')
        check(array_digest(value) == window['window_half_sha256'], 'fenêtre pool divergente')
        rgb16 = np.ascontiguousarray((rgb.transpose(0,3,1,2).astype(np.float32) / np.float32(65535)).astype('<f2'))
        rgb16.tofile(out / f'{prefix}.rgb.f16')
        del rgb, raw
        print(f'{prefix}: hashes pool identiques; ORT CPU FP32', flush=True)
        net, = session.run(['output'], {'input': value.astype(np.float32)})
        check(net.shape == (1,3,H,W) and np.isfinite(net).all(), 'oracle réseau invalide')
        full = rgb16[3].astype(np.float32) + resize(net[0] - pooled[3].astype(np.float32), 2*H, 2*W)
        check(np.isfinite(full).all(), 'oracle RGB invalide')
        net.astype('<f4').tofile(out / f'{prefix}.net.ref.f32')
        full.astype('<f4').tofile(out / f'{prefix}.output.ref.f32')
        receipts.append({'first': first, 'pts':window['pts'], 'historical_capture_sha256':want,
                         'pool_sha256':window['window_half_sha256'], 'model_sha256':info['model_sha256'], 'video_sha256':info['video_sha256'],
                         'files':{p.name: {'sha256':sha(p),'bytes':p.stat().st_size} for p in out.glob(prefix+'.*')}})
        print(f'{prefix}: sorties FP32 finies', flush=True)
    receipt = {'providers':session.get_providers(),'ort_version':ort.__version__,'threads':2,
               'ref':'graphe S1 entier promu FP32 sur RGB48→FP16→pool FP16 ; RGB centre + resize half-pixel(net FP32 - pool centre)',
               'windows':receipts}
    (out/'manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')

def verify(fixtures, gpu_out, stock=False):
    receipt = json.loads((fixtures/'manifest.json').read_text())
    for w in receipt['windows']:
        for file, proof in w['files'].items():
            check(sha(fixtures/file)==proof['sha256'], 'fixture modifiée')
    stats = []
    for first in CAPTURES:
        prefix = f'first{first:03}'
        for field, n in [('conf',6*H*W//4),('net',3*H*W),('output',12*H*W)]:
            a = np.fromfile(gpu_out/f'{prefix}.N6.{field}.f16', dtype='<f2')
            b = np.fromfile(gpu_out/f'{prefix}.N2.{field}.f16', dtype='<f2')
            check(a.size == b.size == n and np.isfinite(a).all() and np.isfinite(b).all(), 'sortie non finie / longueur')
            different = int(np.count_nonzero(a.view('<u2')!=b.view('<u2')))
            check(stock or different==0, f'{prefix} {field} pas exact')
            if stock:
                cross=b.astype(np.float32)-a.astype(np.float32)
                stats.append({'window':first,'field':field,'cross_arm':True,'words_different':different,
                              'max_abs':float(np.max(np.abs(cross))),'rms':float(np.sqrt(np.mean(cross.astype(np.float64)**2)))})
            if field == 'conf':
                continue
            ref = np.fromfile(fixtures/f'{prefix}.{field}.ref.f32',dtype='<f4')
            check(ref.size == n and np.isfinite(ref).all(), 'oracle invalide')
            for label, value in [('N6',a),('N2',b)] if stock else [('N2',b)]:
                diff = value.astype(np.float32) - ref
                mse = float(np.mean(diff.astype(np.float64)**2))
                psnr = -10*np.log10(max(mse,1e-300))
                stats.append({'window':first,'field':field,'arm':label,'max_abs':float(np.max(np.abs(diff))), 'psnr_db':float(psnr), 'pass':bool(psnr >= 52)})
    print(json.dumps(stats,indent=2))
    check(all(s['pass'] for s in stats if 'pass' in s), 'porte oracle 52 dB non passée')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures',type=Path)
    parser.add_argument('--verify',type=Path)
    parser.add_argument('--stock',action='store_true',help='qualité indépendante des deux bras, différences croisées rapportées')
    args=parser.parse_args()
    verify(args.fixtures,args.verify,args.stock) if args.verify else generate(args.fixtures)
