"""Lien Release privé du prototype GMFSS à partir de la base attestée.

Lancer depuis la racine du dépôt, pour un essai local autorisé seulement.
"""
import sys

if sys.argv[1:] != ["--local-authorized"]:
    raise SystemExit("Exécution privée non autorisée")

from pathlib import Path
import concurrent.futures as cf
import fcntl, hashlib, json, shlex, shutil, subprocess, tempfile
root=Path.cwd()
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
out=up/'gmfss-seeded-builder-probe'
over=out/'overlay'
ref=up/'cert-exact-stage/stage'
b=up/'build'
src=up/'src/src'
module='src/gpu/cuda/backend/kirari_backend_tensorrt.so'
def need(x,msg):
    if not x: raise SystemExit(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,value):
    with (out/name).open('x') as f: json.dump(value,f,indent=2)
def cmd(argv,file,timeout=60):
    with (out/file).open('xb') as f: subprocess.run(argv,cwd=b,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout)
def proof_section(path,name):
    line=[ln for ln in subprocess.check_output(['readelf','-SW',path],text=True).splitlines() if f' {name} ' in ln]
    need(len(line)==1,f'Section {name} ambiguë')
    _,tail=line[0].split(']',1)
    _,_,_,offset,size,*_=tail.split()
    with path.open('rb') as f:
        f.seek(int(offset,16))
        return hashlib.sha256(f.read(int(size,16))).hexdigest()
need(shutil.disk_usage('/dev/shm').free >= 512*1024**2,'Espace RAM temporaire insuffisant')
need(sha(ref/'kirari_backend_tensorrt.so')==sha(b/module)=='bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4','Module stock différent')
with open('/run/user/1000/kirari-banc-zml-1000.lock','rb') as one,(up.parent/'rtx.lock').open('rb') as two:
    for lk in (one,two): fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ('kirari','trtexec','nsys','ncu','nvcc'):
        need(subprocess.run(['pgrep','-x',name],stdout=subprocess.DEVNULL).returncode==1,f'Charge active : {name}')
    ram=Path(tempfile.mkdtemp(dir='/dev/shm',prefix='kirari-gmfss-seed-builder-'))
    sources=[src/'prepare/builder.cpp',*(src/'gpu/cuda/backend'/f'{x}.cpp' for x in ('tensorrt_backend','tensorrt_gmfss_fused'))]
    lookup=json.loads((b/'compile_commands.json').read_text())
    args={}
    for source in sources:
        [rec]=[i for i in lookup if i['file']==str(source) and i['directory']==str(b)]
        tokens=shlex.split(rec['command'])
        need(tokens[0]=='/usr/bin/c++' and '-O3' in tokens and '-DNDEBUG' in tokens,'Flags hors Release')
        next_object=ram/Path(rec['output']).name
        index=tokens.index('-o')+1
        old=tokens[index]
        tokens[index]=str(next_object)
        tokens.insert(1,f'-I{over}')
        if source.name=='builder.cpp':
            tokens[tokens.index(str(source))]=str(over/'prepare/builder.cpp')
        args[old]=(tokens,next_object)
    raw=subprocess.check_output(['ninja','-t','commands',module],cwd=b,text=True)
    link=shlex.split(raw.splitlines()[-1])
    need(link[:3]==[':','&&','/usr/bin/c++'] and link[-2:]==['&&',':'],'Commande de lien inattendue')
    link=link[2:-2]
    slot=link.index('-o')+1
    need(link[slot]==module,'Sortie du linker inattendue')
    target=ram/'kirari_backend_tensorrt.so'
    link[slot]=str(target)
    deps=[i for i,t in enumerate(link) if t.startswith('-Wl,--dependency-file=')]
    need(len(deps)==1,'Dépendances lien inattendues')
    link[deps[0]]=f'-Wl,--dependency-file={ram / "link.d"}'
    for name,(_,obj) in args.items():
        if obj.name=='builder.cpp.o':
            need(name not in link,'Builder déjà explicite')
            archive=[i for i,x in enumerate(link) if x.endswith('/libkirari_prepare.a')]
            need(len(archive)==1,'Archive prepare ambiguë')
            link.insert(archive[0],str(obj))
        else:
            need(link.count(name)==1,'Objet backend non unique')
            link[link.index(name)]=str(obj)
    save('commands.json',{'compile':[x[0] for x in args.values()],'link':link,'ram':str(ram),'source_sha256':{str(p):sha(p) for p in sources}})
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(cmd,t,obj.name+'.log') for t,obj in args.values()]
        for result in tasks: result.result()
    cmd(link,'link.log')
    nv=proof_section(target,'.nv_fatbin')
    need(nv==proof_section(ref/'kirari_backend_tensorrt.so','.nv_fatbin'),'Cubins CUDA modifiés')
    def dynamic(path):
        return sorted(ln.split(')',1)[1].strip() for ln in subprocess.check_output(['readelf','-d',path],text=True).splitlines()
                      if '(NEEDED)' in ln or '(RUNPATH)' in ln)
    need(dynamic(target)==dynamic(ref/'kirari_backend_tensorrt.so'),'Dépendances du module modifiées')
    stage=out/'stage'
    stage.mkdir()
    for p in ref.iterdir():
        if p.name=='kirari_backend_tensorrt.so':
            (stage/p.name).symlink_to(target)
        elif p.name in ('kirari','kirari_backend_vulkan.so'):
            subprocess.run(['cp','-a','--reflink=always',p,stage/p.name],check=True,timeout=15)
        else:
            (stage/p.name).symlink_to(p)
    save('build-proof.json',{'module_sha256':sha(target),'same_nv_fatbin':nv,'cuda_compilations':0,
                            'release_cpp_objects':3,'ram':str(ram),'dependencies':dynamic(target)})
    print((out/'build-proof.json').read_text())
