"""CPU : public RC11 byte-exact (témoin OFF uniquement) et app diagnostic avec libs exactes."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile


job=Path(__file__).resolve().parent
root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
public_proof=up/'rc11-published-linux-smoke-20261130'
public=Path('/dev/shm/kirari-rc11-published.mxqODU/app/kirari-linux-x64')
archive=public.parents[1]/'kirari-linux-x64.tar.gz'
ARCHIVE_SHA='8db4095b3fc0f20f390c80ab7b99eddae6f68a6e330faea80d9f44e123bb6217'
stage=up/'tfix-vulkan-public-libs-v1'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok,why):
    if not ok:raise RuntimeError(why)


def record(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}


def run(argv,log,env):
    p=subprocess.run(argv,env=env,text=True,capture_output=True,timeout=20,check=True)
    with (job/log).open('x') as f:f.write(p.stdout);f.write(p.stderr)
    return p.stdout+p.stderr


def archive_inventory():
    require(archive.stat().st_size==135387182 and sha(archive)==ARCHIVE_SHA,'archive publiée différente')
    items={}
    with tarfile.open(archive,mode='r|gz') as tar:
        for m in tar:
            if not m.isfile():continue
            rel=Path(m.name.removeprefix('./')).relative_to('kirari-linux-x64')
            p=public/rel
            require(p.is_file() and not p.is_symlink() and p.stat().st_size==m.size,'fichier extrait modifié')
            stream=tar.extractfile(m);require(stream is not None,'membre absent')
            with stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            require(sha(p)==digest,f'archive != stage public : {rel}')
            items[str(rel)]=record(p)
    # Tous les fichiers de lib ainsi que les 16 poids et ressources réellement consommables.
    require(len([k for k in items if k.startswith('lib/')])==15 and len([k for k in items if k.endswith('.onnx')])==16,
            'inventaire librairies/modèles')
    require(items['kirari']['sha256']=='4b8b3190b4d60134440d11df6c1a6b84ba711480ca7cd469db6a5165e694add2' and
            items['kirari_backend_vulkan.so']['sha256']=='bf4072fd7d61005b0076dcdb933db5c1de586bdc16f3bdeccbd386d942ddc995',
            'binaire public inattendu')
    return items


def main():
    os.nice(10)
    inv=archive_inventory()
    receipts=json.loads((job/'relink-receipt.json').read_text())
    require(not receipts['gpu'] and receipts['boundary']['private']['abi']==66,'relink inattendu')
    module=Path(receipts['outputs']['kirari_backend_vulkan.so']['path'])
    diagnostic=Path(receipts['outputs']['kirari-tfix-vk-diagnostic']['path'])
    for name,p in (('kirari_backend_vulkan.so',module),('kirari-tfix-vk-diagnostic',diagnostic)):
        require(sha(p)==receipts['outputs'][name]['sha256'],'binaire levels modifié')
    # L'app publique ne peut pas appeler TemporalFix Vulkan. Même module substitué et
    # ABI compatible ne change pas ce contrat de sa branche d'orchestration.
    base=up/'rc115-stack-only-candidate/src/app/play/chain_temporal.cpp'
    text=base.read_text()
    require('if (c.backend_name != "tensorrt") {' in text and 'TensorRT seulement' in text and
            'kTrialTfixVulkanPrivate' not in text,'app publique attendue différente')
    require(shutil.disk_usage(up).free>1024**3,'disque insuffisant')
    stage.mkdir()
    out={}
    for label,program in (('public-off',public/'kirari'),('levels-diagnostic',diagnostic)):
        p=stage/label;p.mkdir()
        # Copier les programmes exécutables : /proc/self/exe doit rester dans le stage
        # isolé pour sélectionner le bon module. Les actifs publics sont en lecture seule logique.
        for name,src in (('kirari',program),('kirari_backend_vulkan.so',module)):
            dst=p/name;shutil.copyfile(src,dst);dst.chmod(0o500);require(sha(src)==sha(dst),'copie binaire différente')
        for name in ('lib','luts','models','fonts','kirari.png','engines.lock'):
            src=public/name;require(src.exists(),'ressource publique absente')
            (p/name).symlink_to(src,target_is_directory=src.is_dir())
        e={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH')}
        env_dir=p/'cpu-profile';env_dir.mkdir()
        e.update(LD_LIBRARY_PATH=str(public/'lib'),HOME=str(env_dir),XDG_CACHE_HOME=str(env_dir/'cache'),
                 XDG_CONFIG_HOME=str(env_dir/'config'),XDG_DATA_HOME=str(env_dir/'data'),XDG_STATE_HOME=str(env_dir/'state'))
        libraries={}
        for name in ('kirari','kirari_backend_vulkan.so'):
            log=run(['ldd','-r',str(p/name)],f'{label}.{name}.ldd.log',e)
            require('not found' not in log and 'undefined symbol' not in log,'bibliothèque/symbole introuvable')
            resolved={}
            for soname,path in re.findall(r'^\s*(\S+)\s+=>\s+(\S+)\s+\(',log,re.MULTILINE):
                if 'lib/'+soname in inv:
                    require(Path(path).resolve()==(public/'lib'/soname).resolve() and
                            sha(path)==inv['lib/'+soname]['sha256'],'bibliothèque publique différente')
                    resolved[soname]=sha(path)
            if name=='kirari':
                require({"libSDL3.so.0","libavcodec.so.63","libavformat.so.63","libavutil.so.61","libplacebo.so.387","libshaderc.so.1"}<=resolved.keys(),
                        'librairies essentielles non résolues dans le paquet')
            libraries[name]=resolved
        version=run([str(p/'kirari'),'--version'],f'{label}.version.log',e).strip()
        require('kirari' in version and ('rc.11' in version if label=='public-off' else '0.13.0' in version),'version inattendue')
        # Lecture des exports ABI, jamais la création d'appareil du module.
        code=('import ctypes,os,sys,json; d=ctypes.CDLL(sys.argv[1],mode=os.RTLD_NOW|os.RTLD_LOCAL); '
              'd.kirari_backend_abi.restype=ctypes.c_int; d.kirari_backend_layout.restype=ctypes.c_uint64; '
              'print(json.dumps({"abi":d.kirari_backend_abi(),"layout":format(d.kirari_backend_layout(),"016x")}))')
        abi=json.loads(run([os.sys.executable,'-c',code,str(p/'kirari_backend_vulkan.so')],f'{label}.abi.log',e))
        require(abi==receipts['boundary']['private'],'ABI publique/privée différente')
        out[label]={'bin':record(p/'kirari'),'module':record(p/'kirari_backend_vulkan.so'),'assets':str(public),
                    'ldd':libraries,'abi':abi,'version':version,'can_enable_tfix':label=='levels-diagnostic'}
    # Aucun actif source altéré, y compris par les commandes CPU précédentes.
    require(all(sha(x['path'])==x['sha256'] for x in inv.values()),'actif public modifié')
    result={'gpu':False,'archive_sha256':ARCHIVE_SHA,'public_assets':inv,'stages':out,
            'scope':'public app exact is OFF-only; levels diagnostic app tested with exact RC11 public libraries',
            'public_off_only_source':{'path':str(base),'sha256':sha(base)},'scratch':str(stage)}
    with (job/'public-libs-stage-receipt.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('CPU PASS: archive, libs/assets, ABI66, publique OFF uniquement, privée diagnostic + libs RC11')


if __name__=='__main__':main()
