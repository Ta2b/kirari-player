#!/usr/bin/env python3
"""MCP local de diagnostic NVIDIA : télémétrie et rapports existants, sans commandes arbitraires."""
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = (ROOT / 'build', ROOT / 'reports')
LIMIT = 30000
MAX_REPORT = 2 * 1024**3
NSYS_REPORTS = ('cuda_gpu_kern_sum', 'cuda_gpu_mem_time_sum', 'cuda_api_sum', 'nvtx_sum', 'osrt_sum')


def report_file(name: str, suffixes: tuple[str, ...], max_bytes: int = MAX_REPORT) -> Path:
    candidate = Path(name)
    path = (ROOT / candidate).resolve(strict=True)
    if not any(path.is_relative_to(folder.resolve()) for folder in ALLOWED):
        raise ValueError('Rapports autorisés uniquement sous build/ et reports/ de Kirari')
    if not path.is_file() or not path.name.endswith(suffixes) or path.stat().st_size > max_bytes:
        raise ValueError('Type ou taille du rapport non pris en charge')
    return path


def local_command(argv: list[str], timeout: int = 20) -> str:
    result = subprocess.run(argv, capture_output=True, text=True, errors='replace', timeout=timeout, check=False)
    output = result.stdout + result.stderr
    if result.returncode:
        raise RuntimeError(f'{Path(argv[0]).name} : sortie {result.returncode}: {output[-2000:]}')
    return output[:LIMIT] + ('\n[sortie tronquée ; rapport brut conservé]' if len(output) > LIMIT else '')


def gpu_status() -> list[dict]:
    """Télémétrie nvidia-smi en lecture seule : températures, horloges, puissance et VRAM."""
    fields = ('index', 'name', 'driver_version', 'temperature.gpu', 'utilization.gpu', 'memory.used',
              'memory.total', 'clocks.sm', 'clocks.mem', 'power.draw')
    output = local_command(['nvidia-smi', f'--query-gpu={",".join(fields)}', '--format=csv,noheader,nounits'], 10)
    return [dict(zip(fields, (value.strip() for value in row), strict=True)) for row in csv.reader(output.splitlines())]


def tool_versions() -> dict[str, str]:
    """Versions locales des outils CUDA/Nsight, sans lancer de calcul GPU."""
    versions = {}
    for program in ('nvcc', 'ptxas', 'ncu', 'nsys', 'compute-sanitizer', 'clangd'):
        if not shutil.which(program):
            versions[program] = 'indisponible'
            continue
        versions[program] = local_command([program, '--version'], 10).strip()
    return versions


def nsys_summary(report: str, kind: str = 'cuda_gpu_kern_sum') -> str:
    """Résumé local d'une trace Nsight Systems .nsys-rep/.sqlite existante ; aucune nouvelle capture."""
    if kind not in NSYS_REPORTS:
        raise ValueError(f'Rapport valide parmi {NSYS_REPORTS}')
    path = report_file(report, ('.nsys-rep', '.sqlite'))
    # L'export SQLite éventuel reste dans un temporaire : ne pas altérer la trace d'origine.
    with tempfile.TemporaryDirectory(prefix='kirari-nsys-') as directory:
        copy = Path(directory) / path.name
        shutil.copyfile(path, copy)
        return local_command(['nsys', 'stats', '--report', kind, '--format', 'csv', '--output', '-', str(copy)], 90)


def ncu_summary(report: str) -> str:
    """Analyse locale Nsight Compute d'un rapport .ncu-rep existant, sans profiler de nouveau."""
    path = report_file(report, ('.ncu-rep',))
    return local_command(['ncu', '--import', str(path), '--page', 'details', '--csv'], 60)


def ptxas_summary(log: str) -> dict:
    """Extrait ressources, spill et stack du journal de compilation ptxas ; conserver le journal d'origine."""
    path = report_file(log, ('.log', '.txt'), 256 * 1024**2)
    matching = []
    total = 0
    with path.open(encoding='utf-8', errors='replace') as stream:
        for number, line in enumerate(stream, 1):
            if 'ptxas' in line and re.search(r'Compiling entry|Function properties|Used \d+ registers|spill|stack frame', line):
                total += 1
                if sum(len(item['text']) for item in matching) < LIMIT:
                    matching.append({'line': number, 'text': line.rstrip()})
    return {'matches': total, 'lines': matching, 'truncated': len(matching) < total}


def engine_inspector_summary(report: str) -> dict:
    """Compte les types/reformatages d'un export JSON Engine Inspector, sans charger de plan exécutable."""
    path = report_file(report, ('.json',), 128 * 1024**2)
    data = json.loads(path.read_text())
    layers = data.get('Layers', []) if isinstance(data, dict) else data
    if not isinstance(layers, list) or not all(isinstance(layer, dict) for layer in layers):
        raise ValueError('Format Engine Inspector non reconnu')
    kinds = Counter(str(layer.get('LayerType', 'non renseigné')) for layer in layers)
    return {'layers': len(layers), 'layer_types': dict(kinds), 'reformats': kinds.get('Reformat', 0)}


def selftest() -> None:
    for name in ('/etc/passwd', '../.git/config'):
        try:
            report_file(name, ('.txt', '.json', '.config'))
        except (ValueError, FileNotFoundError):
            pass
        else:
            raise AssertionError('chemin hors périmètre accepté')
    versions = tool_versions()
    assert 'ptxas' in versions and 'nsys' in versions
    print('Selftest OK', ', '.join(versions))


def main() -> None:
    if sys.argv[1:] == ['--selftest']:
        selftest()
        return
    from mcp.server.fastmcp import FastMCP

    server = FastMCP('Kirari NVIDIA local')
    for function in (gpu_status, tool_versions, nsys_summary, ncu_summary, ptxas_summary, engine_inspector_summary):
        server.tool()(function)
    server.run(transport='stdio')


if __name__ == '__main__':
    main()
