"""Référence RIFE entière FP32 sur CPU et warp physique 1× des verdicts capturés."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

import replay

HISTORY = replay.ROOT / 'reports/portabilite-kirari-20261130/rife-fused-diagnostic'
RECEIPT = HISTORY / 'wide-private/prepare-v1.json'
NIA_RECEIPT = HISTORY / 'wide-private/nia1080-fixture-v1.json'
sys.path.insert(0, str(HISTORY))
import mixed_motion_cpu as motion  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402

CASE = '425-1080'
GATE_DB = 55.0


def expected(scene, fixture):
    contract = replay.load(RECEIPT)['contracts'][CASE]
    original = replay.load(NIA_RECEIPT) if scene == 'nia1080' else replay.load(RECEIPT)['fixtures'][scene]
    replay.require(fixture['t'] == .5 and fixture['sha256'] == original['sha256'] and
                   original['shape'] == [11, replay.HEIGHT, replay.WIDTH] and original['crop'] == [4, 1080, 1920]
                   and replay.sha(fixture['path']) == fixture['sha256'], f'fixture ou recadrage différent : {scene}')
    replay.require((contract['height'], contract['width'], contract['reduce']) == (1088, 1920, [8, 8, 4, 2, 1]) and
                   replay.sha(contract['whole']['file']) == contract['whole']['sha256'] ==
                   'de0fb71ae50fe082eb3903fd5cf752063dea5e9fd61e8bbf3c4577e11b877c9c', 'modèle entier différent')
    context = {'fixture_sha256': fixture['sha256'], 'whole_sha256': contract['whole']['sha256'],
               'crop': original['crop'], 't': fixture['t']}
    if scene == 'nia1080':
        truth = Path(original['B_file'])
        replay.require(truth.stat().st_size == 3 * 1080 * 1920 * 2 and
                       replay.sha(truth) == original['B_sha256'] == original['frame_sha256']['B.f16'],
                       'image Nia B non attestée')
        context['nia_b'] = {'path': str(truth), 'sha256': original['B_sha256'], 'pts': original['frame_pts']}
    return contract, context


def data_of(fixture):
    return np.fromfile(fixture['path'], '<f2').reshape(11, replay.HEIGHT, replay.WIDTH).astype(np.float32)


def prepare(out, scenes, evidence):
    replay.require(not out.exists(), 'référence déjà présente')
    replay.require(shutil.disk_usage(out.parent).free >= (70 * len(scenes) + 10) * 1024**2,
                   'espace insuffisant pour les références FP32')
    out.mkdir()
    for scene in scenes:
        fixture = evidence['fixtures'][scene]
        contract, context = expected(scene, fixture)
        top, height, width = context['crop']
        print(f'{scene} : inférence ONNX entière FP32 sur CPU', flush=True)
        data = data_of(fixture)
        onnx_rgb, flow, mask, tensors = motion.whole_outputs(contract, data)
        physical_rgb = motion.physical_warp(data, flow, mask, top, height, width, scale=1, store_half=False)
        replay.require(flow.dtype == mask.dtype == physical_rgb.dtype == np.float32 and
                       np.isfinite(flow).all() and np.isfinite(mask).all() and np.isfinite(physical_rgb).all() and
                       np.all((mask >= 0) & (mask <= 1)), f'référence FP32 invalide : {scene}')
        reference = out / f'{scene}.npz'
        np.savez(reference, flow=flow, mask=mask, physical_rgb=physical_rgb)
        meta = {**context, 'provider': 'CPUExecutionProvider', 'onnx': onnx.__version__,
                'onnxruntime': ort.__version__, 'npz_sha256': replay.sha(reference), 'whole_tensors': tensors,
                'physical_vs_onnx_geometry': motion.s.metric(physical_rgb, onnx_rgb[:, top:top + height, :width])}
        replay.save(out / f'{scene}.json', meta)
        del data, onnx_rgb, flow, mask, physical_rgb
        gc.collect()
        print(f'{scene} : référence {meta["npz_sha256"]}', flush=True)


def attest(directory, scenes, fixtures):
    result = {}
    for scene in scenes:
        _, context = expected(scene, fixtures[scene])
        metadata = replay.load(directory / f'{scene}.json')
        binary = directory / f'{scene}.npz'
        replay.require(all(metadata.get(key) == value for key, value in context.items()) and
                       metadata['provider'] == 'CPUExecutionProvider' and
                       replay.sha(binary) == metadata['npz_sha256'], f'référence FP32 modifiée : {scene}')
        with np.load(binary, allow_pickle=False) as arrays:
            top, height, width = context['crop']
            for name, shape in (('flow', (4, replay.HEIGHT, replay.WIDTH)),
                                ('mask', (1, replay.HEIGHT, replay.WIDTH)), ('physical_rgb', (3, height, width))):
                data = arrays[name]
                replay.require(data.dtype == np.float32 and data.shape == shape and np.isfinite(data).all(),
                               f'référence FP32 mal formée : {scene}/{name}')
        result[scene] = {**metadata, 'npz_path': str(binary)}
    return result


def compare(scene, fixture, captures, metadata):
    top, height, width = metadata['crop']
    data = data_of(fixture)
    with np.load(metadata['npz_path'], allow_pickle=False) as archive:
        wanted_flow, wanted_mask, wanted_rgb = (archive[name] for name in ('flow', 'mask', 'physical_rgb'))
    truth = None
    if scene == 'nia1080':
        notice = metadata['nia_b']
        replay.require(replay.sha(notice['path']) == notice['sha256'], 'image Nia B modifiée')
        truth = np.fromfile(notice['path'], '<f2').reshape(3, height, width).astype(np.float32)
    scores, rendered = {}, {}
    for arm, raw in captures.items():
        flow, mask = raw[:4].astype(np.float32), raw[4:5].astype(np.float32)
        rgb = motion.physical_warp(data, flow, mask, top, height, width, scale=1, store_half=True)
        metric = motion.s.metric(rgb, wanted_rgb)
        fields = motion.field_metrics(flow, mask, wanted_flow, wanted_mask)
        scores[arm] = {'fields_vs_whole_ort_fp32': fields, 'rgb_vs_whole_ort_fp32_fields': metric,
                       'diagnostic_rgb55': motion.psnr55(metric),
                       'rgb_sha256': hashlib.sha256(rgb.astype('<f2').tobytes()).hexdigest()}
        if truth is not None:
            scores[arm]['diagnostic_rgb_vs_nia_B'] = motion.s.metric(rgb, truth)
        rendered[arm] = rgb
    pairs = (('b1', 'a1'), ('b2', 'a2'), ('a2', 'a1'), ('b2', 'b1'))
    result = {'threshold_db_unit': GATE_DB, 'reference_npz_sha256': metadata['npz_sha256'],
              'arms': scores, 'rgb_pairwise': {f'{a}_vs_{b}': motion.s.metric(rendered[a], rendered[b]) for a, b in pairs}}
    if truth is not None:
        result['whole_fields_rgb_vs_nia_B'] = motion.s.metric(wanted_rgb, truth)
        result['nia_pts'] = metadata['nia_b']['pts']
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--scene', choices=replay.SCENES)
    parser.add_argument('--check', action='store_true', help='vérifie les références déjà produites')
    args = parser.parse_args()
    evidence = replay.preflight()
    scenes = [args.scene] if args.scene else list(replay.SCENES)
    if not args.check:
        prepare(args.out.resolve(), scenes, evidence)
    print(json.dumps(attest(args.out.resolve(), scenes, evidence['fixtures']), indent=2, ensure_ascii=False))
