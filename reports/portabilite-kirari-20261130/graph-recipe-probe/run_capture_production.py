#!/usr/bin/env python3
"""Capture la structure des vrais CUDA Graphs pendant la lecture de référence."""

import argparse
import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'portable-full-export-v1'))
import run_reader as reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=('v1', 'v2'), default='v1')
    args = parser.parse_args()
    out = reader.p.ROOT / 'build/chantier-nvidia/graph-recipe-probe' / f'production-{args.version}'
    link = json.loads((out / 'link.json').read_text())
    instrumented = out / 'kirari_backend_tensorrt.so'
    assert reader.p.sha(instrumented) == link['instrumented_sha256']
    prepared = reader.campaign.preflight(export=False, selection=('nvidia',), check_play=False)
    record = prepared['variants']['nvidia']
    drain = json.loads(reader.DRAIN_RECEIPT.read_text())
    assert reader.p.sha(record['module']) == link['baseline_sha256']
    assert reader.p.sha(drain['app']) == drain['app_sha256']
    assert drain['parent_app_sha256'] == record['app_sha256']
    source = json.loads(reader.NVIDIA_REFERENCE.read_text())
    video = source['argv'][2]
    assert reader.p.sha(video) == source['source_sha256']

    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as primary, (
            reader.p.ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as secondary:
        for lock in (primary, secondary):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (out / 'captures.ndjson').exists(), 'Capture déjà enregistrée'
        stage = out / 'bin'
        stage.mkdir(exist_ok=True)
        old_stage = Path(record['module']).parent
        targets = {item.name: item.resolve() for item in old_stage.iterdir() if item.is_symlink()}
        targets[instrumented.name] = instrumented
        for name, target in targets.items():
            path = stage / name
            if not path.is_symlink():
                path.symlink_to(target, target_is_directory=target.is_dir())
            assert path.resolve() == target
        app = stage / 'kirari'
        if not app.exists():
            reader.p.copy_reflink(Path(drain['app']), app)
        assert reader.p.sha(app) == drain['app_sha256']
        profile = out / 'profile'
        cache_root = profile / 'profil/.cache/kirari'
        for key in ('cache', 'models'):
            src = Path(record[key])
            destination = cache_root / src.name
            destination.mkdir(parents=True, exist_ok=True)
            for item in src.iterdir():
                if item.is_file():
                    copy = destination / item.name
                    if not copy.exists():
                        reader.p.copy_reflink(item, copy)
                    assert reader.p.sha(copy) == reader.p.sha(item)
            record[key] = str(destination)
        record.update(app=str(app), profile=str(profile), module=str(stage / instrumented.name))
        record['cache_initial'] = reader.campaign.inv('nvidia', Path(record['cache']))
        attempts = sum(path.name.startswith('lecture-') for path in out.iterdir())
        reading = out / f'lecture-{attempts + 1}'
        reading.mkdir()
        result = reader.measure(prepared, 'nvidia', video, reading, hdr=True, auto_instant=True)
        if not result['completed'] or not (out / 'captures.ndjson').is_file():
            return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
