#!/usr/bin/env python3
"""Small explicit recipe ↔ CUDA graph coverage check; never translate opaque nodes or pointers."""
import argparse
import json
from pathlib import Path
import re


def require(ok,reason):
    if not ok:raise RuntimeError(reason)


def qualify_capture(recipe,capture,known_symbols):
    resources=recipe['resources'];operations=recipe['operations']
    require(operations and len({o['id'] for o in operations})==len(operations),'identités opérations ambiguës')
    produced = {}
    readers = {resource: set() for resource in resources}
    predecessors = {}
    ancestors = {}
    for op in operations:
        name=op['id'];reads=op['reads'];writes=op['writes']
        require(not set(reads)&set(writes) and len(set(writes))==len(writes),'alias lecture/écriture')
        require(all(r in resources for r in (*reads,*writes)),'ressource inconnue')
        require(op['op'] in known_symbols,'opération non mappée')
        parents = set()
        for r in reads:
            require(resources[r]['external'] or r in produced,'dépendance sans producteur')
            if r in produced:
                parents.add(produced[r])
            readers[r].add(name)
        predecessors[name] = parents
        ancestors[name] = parents.union(*(ancestors[parent] for parent in parents))
        for r in writes:
            require(not resources[r]['external'] and r not in produced,'producteur non unique')
            produced[r]=name
    nodes={n['id']:n for n in capture['nodes']}
    require(len(nodes)==len(capture['nodes'])==len(operations),'nombre de nœuds différent')
    require(all(n['type']=='kernel' for n in nodes.values()),'nœud opaque non portable')
    edges={tuple(e) for e in capture['edges']}
    require(len(edges)==len(capture['edges']) and all(len(e)==2 and all(i in nodes for i in e) for e in edges),
            'dépendance capture invalide')
    captured_predecessors = {node: set() for node in nodes}
    for parent, child in edges:
        captured_predecessors[child].add(parent)
    remaining = set(nodes)
    mapping = {}
    for op in operations:
        name = op['id']
        parents = {mapping[parent] for parent in predecessors[name]}
        candidates = [node for node in remaining
                      if captured_predecessors[node] == parents
                      and nodes[node]['symbol'] == known_symbols[op['op']]
                      and ('launch' not in op or nodes[node].get('launch') == op['launch'])]
        require(candidates, 'dépendance, symbole ou géométrie source/capture différents')
        require(len(candidates) == 1, 'correspondance capture ambiguë')
        mapping[name] = candidates[0]
        remaining.remove(candidates[0])
    barriers = sorted((parent, name) for name, parents in predecessors.items() for parent in parents)
    last_consumers = {r: sorted(consumers.difference(*(ancestors[op] for op in consumers)))
                      for r, consumers in readers.items() if consumers}
    last_consumer = {r: consumers[0] for r, consumers in last_consumers.items() if len(consumers) == 1}
    return {'mapping': mapping, 'barriers': [list(edge) for edge in barriers],
            'last_consumer': last_consumer, 'last_consumers': last_consumers,
            'scope':'couverture structurelle exacte; ressources/arguments viennent de la recette, non du graphe CUDA'}


def render_dispatches(recipe):
    """Generate only the known bilinear warp dispatch; all roles are explicitly declared."""
    operations=recipe['operations'];resources=recipe['resources'];rows=[]
    for op in operations:
        require(op['op']=='warp_blend_bilinear','opération non mappée')
        roles=[*op['reads'],*op['writes']]
        require(len(op['reads'])==4 and len(op['writes'])==1 and len(roles)==len(set(roles))
                and all(r in resources and re.fullmatch(r'[a-zA-Z_][a-zA-Z_0-9]*',r) for r in roles),
                'rôles dispatch invalides')
        require(op['time']==0.5,'instant hors contrat de ce probe')
        rows.append('    {'+', '.join(json.dumps(r) for r in roles)+', 0.5F}')
    require(rows,'recette vide')
    return f'constexpr std::array<WarpOp, {len(rows)}> kOps{{{{\n'+',\n'.join(rows)+'\n}};\n'


def render_conv_config(recipe):
    """One known cooperative C64 conv+epilogue, two backend-specific launch mappings."""
    ops=recipe['operations'];resources=recipe['resources']
    require(len(ops)==1 and ops[0]['op']=='conv3x3_bias_relu','convolution non mappée')
    op=ops[0];roles=['activation','weights','bias','output']
    require(op['bindings']==roles and op['reads']==roles[:3] and op['writes']==roles[3:],'bindings C64 différents')
    require(set(resources)==set(roles) and all(resources[r]['external']==(r!='output') for r in roles),'rôles C64 différents')
    for r in ('activation','output'):
        require(resources[r]['layout']=='HWC' and resources[r]['type']=='f16' and resources[r]['shape']==[540,960,64], 'vue HWC C64 différente')
    require(resources['weights']['shape']==[64,3,3,64] and resources['weights']['layout']=='KRSC' and resources['weights']['type']=='f16','poids différents')
    require(resources['bias']['shape']==[64] and resources['bias']['type']=='f32','biais différent')
    require((op['padding'],op['accum'],op['epilogue'])==('zero','f16','f32-bias-relu'),'précision C64 différente')
    cu=op['launch'];vk=op['vulkan']
    require(cu=={'grid':[30,68,1],'block':[128,1,1],'shared_bytes':48960},'lancement CUDA C64 différent')
    require(vk=={'grid':[30,135,1],'local':[128,1,1],'tile':[32,4],'push':[960,540],'weight_layout':'K16-N16'},'lancement Vulkan C64 différent')
    vals={'Width':vk['push'][0],'Height':vk['push'][1],'Channels':resources['activation']['shape'][2],
          'CudaGridX':cu['grid'][0],'CudaGridY':cu['grid'][1],'CudaThreads':cu['block'][0],'CudaSmem':cu['shared_bytes'],
          'VkGridX':vk['grid'][0],'VkGridY':vk['grid'][1],'VkThreads':vk['local'][0],'VkTileX':vk['tile'][0],'VkTileY':vk['tile'][1]}
    return ''.join(f'constexpr unsigned k{k} = {v};\n' for k,v in vals.items())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe',type=Path,required=True)
    parser.add_argument('--capture',type=Path);parser.add_argument('--symbols',type=Path)
    emit=parser.add_mutually_exclusive_group();emit.add_argument('--emit-cpp',action='store_true');emit.add_argument('--emit-conv-cpp',action='store_true')
    args=parser.parse_args()
    if args.emit_cpp:
        print(render_dispatches(json.loads(args.recipe.read_text())),end='')
    elif args.emit_conv_cpp:
        print(render_conv_config(json.loads(args.recipe.read_text())),end='')
    else:
        require(args.capture and args.symbols,'capture et symboles nécessaires')
        value=qualify_capture(*(json.loads(getattr(args,name).read_text()) for name in ('recipe','capture','symbols')))
        print(json.dumps(value,indent=2))
