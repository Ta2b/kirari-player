#!/usr/bin/env python3
"""Mesure les noyaux, les graphes CUDA et les copies dans une capture SQLite de Nsight Systems."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sqlite3
import statistics


@dataclass(frozen=True)
class Activity:
    start: int
    end: int
    stream: int
    correlation: int | None
    name: str
    grid: tuple = ()  # vide pour un intervalle GPU de graphe
    graph_id: int | None = None
    node_id: int | None = None
    exec_id: int | None = None

    def signature(self):
        if self.grid:
            return (self.name, self.grid, self.stream, self.graph_id, self.node_id)
        return ("graph", self.graph_id, self.exec_id, self.stream)


def columns(db, table):
    return {col[1] for col in db.execute(f'PRAGMA table_info({table})')}


def gpu_activities(db, pid, ctx):
    events = []
    kernels = 'CUPTI_ACTIVITY_KIND_KERNEL'
    graphs = 'CUPTI_ACTIVITY_KIND_GRAPH_TRACE'
    cols = columns(db, kernels)
    if cols:
        graph = 'k.graphId' if 'graphId' in cols else 'NULL'
        node = 'k.graphNodeId' if 'graphNodeId' in cols else 'NULL'
        for start, end, stream, corr, name, x, y, z, gid, nid in db.execute(f'''
            SELECT k.start,k.end,k.streamId,k.correlationId,s.value,k.gridX,k.gridY,k.gridZ,{graph},{node}
            FROM {kernels} k JOIN StringIds s ON s.id=k.shortName
            WHERE k.globalPid=? AND k.contextId=?''', (pid, ctx)):
            events.append(Activity(start, end, stream, corr, name, (x, y, z), gid, nid))
    cols = columns(db, graphs)
    if cols:
        exe = 'graphExecId' if 'graphExecId' in cols else 'NULL'
        for start, end, stream, corr, gid, eid in db.execute(f'''
            SELECT start,end,streamId,correlationId,graphId,{exe} FROM {graphs}
            WHERE globalPid=? AND contextId=?''', (pid, ctx)):
            events.append(Activity(start, end, stream, corr, 'graph', graph_id=gid, exec_id=eid))
    return sorted(events, key=lambda a: (a.start, bool(a.grid), a.end))


def covered(events):
    """Durée de l’union sur tous les flux, y compris si un graphe contient des noyaux détaillés."""
    end = total = 0
    for event in events:  # sous-séquence déjà triée par start
        total += max(0, event.end - max(end, event.start))
        end = max(end, event.end)
    return total


def distribution(label, nanoseconds):
    values = sorted(x / 1e6 for x in nanoseconds)
    p95 = values[math.ceil(0.95 * len(values)) - 1]
    print(f'{label} : médiane {statistics.median(values):.3f} ms, p95 {p95:.3f} ms.')


def api_kind(name):
    # Ex. cudaLaunchKernelExC_v11060, cuLaunchKernel_ptsz. CUDA Driver et CUDA Runtime
    # ont chacun des appels de lancement, qui peuvent s'imbriquer sur le même thread.
    stem = re.sub(r'(_v\d+|_ptsz|_ptds)+$', '', name)
    op = stem.removeprefix('cuda') if stem.startswith('cuda') else stem.removeprefix('cu')
    if op == 'GraphLaunch':
        return 'replay'
    if re.fullmatch(r'Launch(Kernel(ExC?)?|CooperativeKernel(MultiDevice)?|Grid(Async)?)?', op):
        return 'kernel'
    if op.startswith(('StreamBeginCapture', 'StreamEndCapture', 'StreamUpdateCaptureDependencies', 'GraphCreate', 'GraphInstantiate',
                      'GraphAdd', 'GraphClone', 'GraphUpload', 'GraphExecUpdate')) or (
            op.startswith('Graph') and 'Set' in op):
        return 'setup'
    if 'Graph' in op or 'Capture' in op:
        return 'other'
    return None


def api_calls(db, pid):
    calls = set()
    tracked = False
    for table in ('CUPTI_ACTIVITY_KIND_DRIVER', 'CUPTI_ACTIVITY_KIND_RUNTIME'):
        cols = columns(db, table)
        if not cols:
            continue
        tracked = True
        event_class = 'a.eventClass' if 'eventClass' in cols else 'NULL'
        status = 'a.returnValue' if 'returnValue' in cols else 'NULL'
        # Nsight stocke VM+PID dans globalPid, puis le TID sur les 24 bits de poids faible de globalTid.
        for start, end, tid, corr, name, cls, result in db.execute(f'''
            SELECT a.start,a.end,a.globalTid,a.correlationId,s.value,{event_class},{status}
            FROM {table} a JOIN StringIds s ON s.id=a.nameId WHERE (a.globalTid & ~16777215)=?
            AND (s.value LIKE '%Launch%' OR s.value LIKE '%Graph%' OR s.value LIKE '%Capture%')''', (pid,)):
            kind = api_kind(name)
            if kind:
                # Sur Nsight 2026 la table RUNTIME réunit aussi les appels DRIVER d'eventClass 1.
                interface = {0: 'RUNTIME', 1: 'DRIVER'}.get(cls, 'RUNTIME' if name.startswith('cuda') else 'DRIVER')
                calls.add((start, end, tid, corr, interface, name, kind, result))
    return tracked, calls


def report_api(calls, frames, pid):
    starts = [begin for begin, _, _, _ in frames]
    counts = Counter()
    setup = Counter()
    direct = {a.correlation for _, _, events, _ in frames for a in events if a.grid and a.correlation is not None}
    replays = {a.correlation for _, _, events, _ in frames for a in events if not a.grid and a.correlation is not None}
    correlated = Counter()
    for start, end, tid, corr, interface, name, kind, result in calls:
        index = bisect_right(starts, start) - 1
        useful = index >= 0 and start < frames[index][1]
        if result not in (0, None):
            if useful:
                counts[interface, 'error'] += 1
            continue
        if useful:
            counts[interface, kind] += 1
        if kind == 'setup' and (useful or start < starts[0]):
            setup['pendant' if useful else 'avant', interface, name] += 1
        if (kind == 'kernel' and corr in direct) or (kind == 'replay' and corr in replays):
            correlated[interface, kind] += 1
    print(f'API hôte du processus globalPid={pid}. Chaque appel est classé par son début entre les copies de '
          'sortie des passes retenues. DRIVER et RUNTIME sont présentés séparément car leurs appels peuvent s’imbriquer.')
    for interface in ('DRIVER', 'RUNTIME'):
        kernel, replay = counts[interface, 'kernel'], counts[interface, 'replay']
        print(f'  {interface} : {kernel} lancements individuels ({kernel/len(frames):.2f}/passe), '
              f'{replay} relectures de graphe ({replay/len(frames):.2f}/passe), '
              f'{counts[interface, "setup"]} constructions/mises à jour, {counts[interface, "other"]} autres API de graphe, '
              f'{counts[interface, "error"]} appels en erreur.')
        print(f'    Appels corrélés aux activités GPU des passes, même soumis en avance : '
              f'{correlated[interface, "kernel"]} lancements individuels, {correlated[interface, "replay"]} relectures.')
    for when in ('avant', 'pendant'):
        details = ', '.join(f'{api} {name} × {n}' for (scope, api, name), n in sorted(setup.items()) if scope == when)
        print(f'  Préparation {when} les passes retenues : {details or "aucune observée"}.')


def report_vulkan(db, pid, frames):
    if not columns(db, 'VULKAN_API'):
        return
    names = ('vkCreateCommandPool', 'vkAllocateCommandBuffers', 'vkCreateSemaphore', 'vkBeginCommandBuffer', 'vkQueueSubmit')
    starts = [frame[0] for frame in frames]
    query = """SELECT a.start, s.value FROM VULKAN_API a JOIN StringIds s ON s.id=a.nameId
               WHERE (a.globalTid & -16777216)=? AND a.start>=? AND a.start<?
                     AND s.value IN (?, ?, ?, ?, ?)"""
    counts = Counter()
    for when, name in db.execute(query, (pid, starts[0], frames[-1][1], *names)):
        index = bisect_right(starts, when) - 1
        if when < frames[index][1]:
            counts[name] += 1
    print(f'Vulkan côté hôte sur les {len(frames)} intervalles retenus, appels du processus du lecteur :')
    for name in names:
        print(f'  {name} : {counts[name]} appels, {counts[name]/len(frames):.3f}/intervalle.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sqlite', type=Path)
    parser.add_argument('--octets-sortie', type=int, required=True, help='taille exacte de la copie PJRT de sortie, en octets')
    parser.add_argument('--ignorer', type=int, default=3, help='copies complètes à ignorer à l’amorçage')
    args = parser.parse_args()
    db = sqlite3.connect(args.sqlite.resolve().as_uri() + '?mode=ro', uri=True)
    copies = db.execute('''
        SELECT m.start,m.end,m.streamId,m.globalPid,m.contextId
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN ENUM_CUDA_MEMCPY_OPER kind ON kind.id=m.copyKind
        WHERE m.bytes=? AND kind.name='CUDA_MEMCPY_KIND_DTOD' ORDER BY m.start''', (args.octets_sortie,)).fetchall()
    if not copies:
        raise SystemExit('Aucune copie directe de cette taille. Vérifier la forme et les types du module.')
    streams = {(s,p,c) for _,_,s,p,c in copies}
    if len(streams) != 1:
        raise SystemExit(f'Copies ambiguës ({len(streams)} flux/contextes), isoler un réseau.')
    if len(copies) <= args.ignorer + 1 or args.ignorer < 1:
        raise SystemExit('Pas assez de passes pour retirer l’amorçage.')
    d2d_stream, pid, ctx = next(iter(streams))
    activities = gpu_activities(db, pid, ctx)
    begin_times = [a.start for a in activities]
    frames = []
    for previous, output in zip(copies[args.ignorer-1:], copies[args.ignorer:]):
        begin = previous[1]
        first = bisect_left(begin_times, begin)
        last = bisect_right(begin_times, output[0])
        events = [a for a in activities[first:last] if a.end <= output[0]]
        if events:
            moved = db.execute('''
                SELECT SUM(m.end-m.start) FROM CUPTI_ACTIVITY_KIND_MEMCPY m
                JOIN ENUM_CUDA_MEMCPY_OPER kind ON kind.id=m.copyKind
                WHERE m.globalPid=? AND m.contextId=? AND m.streamId=? AND m.start>=? AND m.end<=?
                AND kind.name='CUDA_MEMCPY_KIND_DTOD' ''', (pid,ctx,d2d_stream,begin,output[1])).fetchone()[0]
            frames.append((begin, output[1], events, moved or 0))
    if not frames:
        raise SystemExit('Aucune activité de noyau ou graphe GPU entre deux sorties du réseau.')
    schedules = [tuple(a.signature() for a in events) for _, _, events, _ in frames]
    common, count = Counter(schedules).most_common(1)[0]
    retained = [frame for frame, sequence in zip(frames, schedules) if sequence == common]
    tracked, calls = api_calls(db, pid)
    report_vulkan(db, pid, retained)
    db.close()
    graph_corr = {corr for _, _, _, corr, _, _, kind, status in calls
                  if kind == 'replay' and status in (0, None) and corr is not None}
    graph_corr.update(a.correlation for a in activities if not a.grid and a.correlation is not None)
    totals = defaultdict(lambda: [0, 0])
    graph_durations = defaultdict(list)
    graph_members = Counter()
    positions = [0] * len(common)
    elapsed, busy, graph_times, graph_only, idle = [], [], [], [], []
    graph_count = copy_ns = 0
    for _, _, events, moved in retained:
        kernels = [a for a in events if a.grid]
        graphs = [a for a in events if not a.grid]
        graph_count += len(graphs)
        copy_ns += moved
        span = max(a.end for a in events) - events[0].start
        union = covered(events)
        elapsed.append(span)
        busy.append(union)
        idle.append(span - union)
        graph_only.append(union - covered(kernels))
        known_graph_work = []
        for i, a in enumerate(events):
            positions[i] += a.end - a.start
            if a.grid:
                totals[a.name][0] += a.end - a.start
                totals[a.name][1] += 1
                if a.node_id or a.graph_id or a.correlation in graph_corr:
                    graph_members[a.name] += 1
                    known_graph_work.append(a)
            else:
                known_graph_work.append(a)
                graph_durations[a.stream, a.graph_id, a.exec_id].append(a.end - a.start)
        graph_times.append(covered(known_graph_work))
    print(f'Séquence commune de {sum(1 for a in retained[0][2] if a.grid)} noyaux détaillés et '
          f'{graph_count//count} graphes GPU agrégés retrouvée dans {count}/{len(frames)} intervalles.')
    distribution('Entre première et dernière activité GPU', elapsed)
    distribution('Union des noyaux et graphes GPU', busy)
    distribution('Temps libre entre noyaux et graphes CUDA observés dans ce contexte', idle)
    distribution('Temps GPU des graphes (union des intervalles et des nœuds identifiés)', graph_times)
    distribution('Part des graphes en dehors des noyaux détaillés', graph_only)
    for (stream, gid, eid), samples in graph_durations.items():
        distribution(f'Graphe GPU {gid}, exécutable {eid}, flux {stream} : {len(samples)} exécutions '
                     f'({len(samples)/count:.2f}/passe), durée par exécution', samples)
    duration = sum(row[0] for row in totals.values())
    print(f'{count} intervalles après amorçage. Somme des temps noyaux détaillés {duration/count/1e6:.3f} ms/passe, '
          f'copies D2D du flux de sortie {copy_ns/count/1e6:.3f} ms/passe.')
    if tracked:
        report_api(calls, retained, pid)
    else:
        print('Activités API hôte indisponibles dans cet export.')
    if graph_members:
        print('Noyaux identifiés comme nœuds de graphe : ' + ', '.join(f'{n} × {c}' for n,c in graph_members.most_common()))
    elif graph_count:
        print('Les intervalles de graphe agrégés masquent leurs noyaux. Une capture Nsight avec --cuda-graph-trace=node '
              'permet d’identifier les convolutions exécutées à l’intérieur.')
    print('Moyenne en ms/passe | Part du temps noyaux détaillés | Lancements/passe | Noyau')
    for name, (ns, launches) in sorted(totals.items(), key=lambda item: -item[1][0])[:30]:
        print(f'{ns/count/1e6:9.3f}  {100*ns/duration if duration else 0:6.2f} %  {launches/count:7.1f}  {name}')
    print('Positions les plus coûteuses dans une passe (moyenne, ms)')
    for i, ns in sorted(enumerate(positions), key=lambda x: -x[1])[:12]:
        a = retained[0][2][i]
        which = f'grille {"×".join(map(str, a.grid))}  {a.name}' if a.grid else f'graphe {a.graph_id} exécutable {a.exec_id}'
        print(f'{i+1:4}  {ns/count/1e6:7.3f} ms  flux {a.stream}  {which}')


if __name__ == '__main__':
    main()
