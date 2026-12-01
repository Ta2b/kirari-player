#!/usr/bin/env python3
"""Exact immutable duplicate plan cleanup, only four completed private profiles."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


ROOTS=tuple(Path(n) for n in (
    '/tmp/kirari-trt115-hwc8-rife-v3-combined-20261129',
    '/tmp/kirari-trt115-tfix-hwc8-export-combined-20261129',
    '/tmp/kirari-trt115-tfix-hwc8-export-control-20261129',
    '/tmp/kirari-rife-verdict-v3-rife425-repeat-20261129'))
HERE=Path(__file__).resolve().parent
MANIFEST=HERE/'dedup-tmp-plans-20261130-plan.json'
RESULT=HERE/'dedup-tmp-plans-20261130-result.json'


def check(test,reason):
    if not test:raise RuntimeError(reason)


def identity(path):
    check(path.is_file() and not path.is_symlink() and path.resolve()==path and
          any(path.is_relative_to(root) for root in ROOTS) and
          re.fullmatch(r'aji-v3-[a-f0-9]{64}\.engine',path.name),f'cible hors périmètre: {path}')
    st=path.stat()
    with path.open('rb') as fp:sha=hashlib.file_digest(fp,'sha256').hexdigest()
    return {'path':str(path),'inode':st.st_ino,'device':st.st_dev,'bytes':st.st_size,'links':st.st_nlink,
            'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns,'sha256':sha}


def dump(path,value):
    with path.open('x') as fp:json.dump(value,fp,indent=2);fp.write('\n')


def plan():
    groups=defaultdict(list)
    for root in ROOTS:
        check(root.is_dir() and not root.is_symlink() and root.resolve()==root,f'profil absent: {root}')
        for path in sorted(root.rglob('aji-v3-*.engine')):
            item=identity(path);groups[(path.name,item['bytes'],item['sha256'])].append(item)
    actions=[]
    for group in groups.values():
        source=group[0]
        for target in group[1:]:
            if target['inode']!=source['inode'] and target['links']==1:
                actions.append({'source':source,'target':target})
    value={'scope':[str(r) for r in ROOTS],'actions':actions,'reclaim_bytes':sum(a['target']['bytes'] for a in actions)}
    dump(MANIFEST,value);print(f'{len(actions)} copies, {value["reclaim_bytes"]} octets')


def apply():
    check(not RESULT.exists(),'action déjà commencée')
    doc=json.loads(MANIFEST.read_text());check(doc['scope']==[str(r) for r in ROOTS],'périmètre différent')
    # Before the first mutation, recheck all exact original identities and absence of open files.
    identities={i['path']:i for a in doc['actions'] for i in (a['source'],a['target'])}
    for name,expected in identities.items():check(identity(Path(name))==expected,f'identité modifiée: {name}')
    check(subprocess.run(['lsof','-t','--',*identities],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==1,
          'fichier ouvert ou lsof indéterminé')
    result={'manifest':str(MANIFEST),'completed':[],'status':'started'}
    try:
        for row in doc['actions']:
            source,target=map(lambda key:Path(row[key]['path']),('source','target'))
            # Source ctime/link count changes after first link. Content and inode may not.
            current=identity(source)
            check(all(current[k]==row['source'][k] for k in ('inode','device','bytes','mtime_ns','sha256')),
                  'source modifiée')
            check(identity(target)==row['target'],'copie modifiée')
            check(subprocess.run(['cmp','-s','--',source,target]).returncode==0,'octets différents')
            tmp=target.with_name(target.name+'.dedup-link')
            check(not tmp.exists(),'lien temporaire existant')
            os.link(source,tmp)
            try:os.replace(tmp,target)
            finally:
                if tmp.exists():tmp.unlink()
            check(target.stat().st_ino==source.stat().st_ino,'lien non établi')
            result['completed'].append({'source':str(source),'target':str(target),'inode':source.stat().st_ino,
                                        'bytes':row['target']['bytes'],'sha256':row['source']['sha256']})
        result['status']='completed'
    except Exception as exc:
        result.update(status='stopped',reason=str(exc));raise
    finally:
        result['reclaim_bytes']=sum(r['bytes'] for r in result['completed']);dump(RESULT,result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    apply() if args.apply else plan()
