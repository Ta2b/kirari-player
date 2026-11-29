#!/usr/bin/env python3
"""Isole le contrôle des tuiles dans une copie du lecteur. Aucun fichier du build n’est remplacé.

`instrumenter` recompile upscale_span.cpp et relie une copie de kirari depuis un build Ninja déjà complet.
KIRARI_BENCH_SEUIL peut régler le seuil régional en centièmes de niveau dans le lecteur instrumenté.
KIRARI_BENCH_MASQUES désigne un dossier existant lors d'une lecture avec --span-tiles-check. Le diagnostic
écrit le masque de chaque demande et les scores de luma de chaque contrôle ; aucun tampon RGB ne quitte le GPU.
`lire` attribue chaque bloc de contrôle aux pixels fraîchement calculés ou aux pixels de la sortie précédente.
"""
import argparse
from pathlib import Path
import hashlib
import json
import shlex
import shutil
import subprocess

import numpy as np


def remplacer(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'point d’instrumentation ambigu ou absent : {old}')
    return source.replace(old,new)


SONDE = """
struct RegionAudit {
  std::filesystem::path stem;
  void mask(const TilePlan& plan, const kernels::SpanTileGrid& grid, bool kept, std::uint32_t id,
            std::int64_t pts, std::uint32_t before) {
    const char* dir = std::getenv("KIRARI_BENCH_MASQUES");
    if (!dir || !grid.usable()) return;
    stem = std::filesystem::path(dir) / std::format("{}-{}-{}-{}x{}-{}x{}-x{}-{}", id, pts, before,
            grid.rows, grid.cols, grid.tile_h, grid.tile_w, grid.scale, kept ? "pris" : "refus");
    dump(".u8", std::as_bytes(std::span(plan.core)));
    if (kept) {
      const auto spec=std::format(".{}.{}", audit_cols,audit_px);
      dump(spec+".borne",std::as_bytes(std::span(audit_bound)));
      dump(spec+".paire",std::as_bytes(std::span(audit_raw)));
    }
  }
  void scores(const gpu::PairScores& s, const gpu::Tensor& frame) const {
    if (stem.empty() || !s.blocks_x || frame.shape.dims.size() != 4) return;
    const auto suffix = std::format(".{}x{}.{}.u32", frame.shape.dims[2],frame.shape.dims[3],s.blocks_x);
    dump(suffix, std::as_bytes(std::span(s.blocks)));
  }
  void dump(std::string_view suffix, std::span<const std::byte> bytes) const {
    std::ofstream out(stem.string()+std::string(suffix),std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("impossible de sauvegarder les blocs de l’audit SPAN");
  }
};
thread_local RegionAudit audit;
"""


def objet(command_lines, build, source, copy):
    candidates = [s for s in command_lines if s.endswith(' '+str(source))]
    if len(candidates) != 1:
        raise ValueError(f'commande de compilation absente ou ambiguë : {source}')
    command = shlex.split(candidates[0])
    obj = copy.parent / Path(command[command.index('-o')+1]).name
    command[command.index('-o')+1] = str(obj)
    command[command.index('-MF')+1] = str(obj)+'.d'
    command[-1] = str(copy)
    subprocess.run(command,cwd=build,check=True)
    return obj


def instrumenter(build, dest, ninja, chaque_image):
    root = Path(__file__).resolve().parents[3]
    target = 'src/app/kirari'
    command_lines = subprocess.check_output([ninja,'-t','commands',target],cwd=build,text=True).splitlines()
    source = root / 'src/app/play/upscale_span.cpp'
    code = source.read_text()
    code = '#include <cstdlib>\n#include <filesystem>\n#include <format>\n#include <fstream>\n#include <stdexcept>\n' + code
    ns = 'namespace kirari::app::play {\n'
    captures = ('thread_local std::vector<std::uint32_t> audit_bound, audit_raw;',
                'thread_local std::uint32_t audit_cols;', 'thread_local float audit_px;',
                'thread_local std::vector<std::uint8_t> audit_quadrants;')
    code = remplacer(code,ns,ns+'\n'.join('extern '+line for line in captures)+'\n')
    code = remplacer(code,'bool send_tiles(',SONDE+'\nbool send_tiles(')
    code = remplacer(code,'const gpu::Tensor* previous) {\n  const TilePlan',
                     'const gpu::Tensor* previous, std::uint32_t id, std::int64_t pts, std::uint32_t before) {\n  const TilePlan')
    old = 'if (engine.next_span_tiles(plan.core, plan.shift_x, plan.shift_y, previous)) return true;'
    code = remplacer(code,old,'''const bool accepted = engine.next_span_tiles(plan.core, plan.shift_x, plan.shift_y, previous);
  if (reuse.check) audit.mask(plan, reuse.tiles.grid(), accepted, id, pts, before);
  if (accepted) return true;''')
    pair = '  const bool pair_measured = facts.scores.has_value();'
    code = remplacer(code,pair,'''  audit_quadrants.clear();
  if (const char* q = std::getenv("KIRARI_BENCH_QUADRANTS"); q && previous_ && facts.same_epoch && facts.scores) {
    const auto path = std::filesystem::path(q) / std::format("{}-{}.u8",previous_->pts_us,frame.pts_us);
    std::ifstream input(path,std::ios::binary);
    const auto grid = reuse_.tiles.grid();
    audit_quadrants.resize(static_cast<std::size_t>(grid.count()));
    if (!input) {
      std::ranges::fill(audit_quadrants,1);
      log_channel("gpu")->info("audit des quadrants : paire source absente, image entière ({})",path.string());
    } else {
      input.read(reinterpret_cast<char*>(audit_quadrants.data()),static_cast<std::streamsize>(audit_quadrants.size()));
      if (!input || input.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("géométrie des quadrants incompatible");
    }
  }
'''+pair)
    for prev in ('previous','nullptr'):
        call = 'send_tiles(reuse_, *setup_.engine, '+prev
        code = remplacer(code,call+')',call+', head_.id.value, head_.pts_us, previous_ ? previous_->id.value : 0U)')
    code = remplacer(code,'  reuse.tiles.checked(', '  audit.scores(*scores, tiled);\n  reuse.tiles.checked(')
    if chaque_image:
        code = remplacer(code,'!reuse.check || !reuse.tiles.check_due()', '!reuse.check')
    dest.mkdir(parents=True,exist_ok=False)
    copy = dest / source.name
    copy.write_text(code)
    src_tiles = root / 'src/app/play/upscale_tiles.cpp'
    tiles = '#include <cstdlib>\n' + src_tiles.read_text()
    tiles = remplacer(tiles,ns,ns+'\n'.join(captures)+'\n')
    begin = '  std::vector<Cause> why(age_.size(), Cause::None);'
    tiles = remplacer(tiles, begin, '  const char* setting = std::getenv("KIRARI_BENCH_SEUIL");\n'
                      '  const auto threshold = setting ? static_cast<std::uint32_t>(std::atoi(setting)) : kThreshold;\n'+begin)
    tiles = remplacer(tiles,'kernels::is_held(sums_[b], kThreshold)', 'kernels::is_held(sums_[b], threshold)')
    raw = '  std::vector<std::uint8_t> raw(age_.size(), 0);'
    tiles = remplacer(tiles,raw,'''  if (!audit_quadrants.empty()) {
    for (std::size_t i=0; i<why.size(); ++i)
      if (why[i]==Cause::None && audit_quadrants[i]) why[i]=Cause::Block;
  }
'''+raw)
    tiles = remplacer(tiles,raw,'  audit_bound = sums_;\n  audit_raw.assign(facts.blocks.deviation.begin(), facts.blocks.deviation.end());\n'
                      '  audit_cols = facts.blocks.cols;\n  audit_px = facts.blocks.side_px;\n'+raw)
    tile_copy = dest / src_tiles.name
    tile_copy.write_text(tiles)
    objects = [objet(command_lines,build,source,copy),objet(command_lines,build,src_tiles,tile_copy)]
    lib = Path('src/app/libkirari_app.a')
    archive = dest / lib.name
    shutil.copy2(build/lib,archive)
    subprocess.run(['ar','r',archive,*objects],check=True)
    subprocess.run(['ranlib',archive],check=True)
    links = [s for s in command_lines if f' -o {target} ' in s]
    if len(links) != 1:
        raise ValueError('commande de liaison du lecteur absente ou ambiguë')
    raw = shlex.split(links[0])
    start = raw.index('&&')+1
    command = raw[start:raw.index('&&',start)]
    exe = dest / 'kirari'
    command[command.index('-o')+1] = str(exe)
    command = [str(archive) if a == str(lib) else f'-Wl,--dependency-file={exe}.d' if a.startswith('-Wl,--dependency-file=') else a for a in command]
    subprocess.run(command,cwd=build,check=True)
    print(exe)


def mesurer(path):
    meta, shape, cols, _ = path.name.split('.')
    frame, pts, before, grid, tile, scale, verdict = meta.split('-')
    rows, cells = map(int,grid.split('x'))
    th, tw = map(int,tile.split('x'))
    h, w = map(int,shape.split('x'))
    k = int(scale[1:])
    if verdict != 'pris' or th*k%16 or tw*k%16:
        raise ValueError(f'bloc de mesure à cheval ou masque absent : {path}')
    core = np.fromfile(path.with_name(meta+'.u8'),dtype='u1').reshape(rows,cells).astype(bool)
    scores = np.fromfile(path,dtype='<u4').reshape((h+15)//16,int(cols))
    if scores.shape[1] != (w+15)//16:
        raise ValueError(f'largeur des scores incorrecte : {path}')
    y,x = np.indices(scores.shape)
    area = np.minimum(h-y*16,16) * np.minimum(w-x*16,16)
    cy,cx = y*16//(th*k), x*16//(tw*k)
    active = core[cy,cx]
    # Bande d'un bloc de mesure de 16 px au contact des quatre voisins non rafraîchis.
    seam = np.zeros_like(active)
    for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
        yy,xx = np.clip(y+dy,0,scores.shape[0]-1),np.clip(x+dx,0,scores.shape[1]-1)
        seam |= active & ~active[yy,xx]
    groups = {'repris':~active,'bord_coeur':seam,'interieur_coeur':active & ~seam}
    result = {'id':int(frame),'pts_us':int(pts),'precedente':int(before),'masque_sha256':hashlib.sha256(core.tobytes()).hexdigest(),
              'coeur':int(core.sum()),'tuiles':core.size}
    for key, mask in groups.items():
        worst = int(scores[mask].max()) if np.any(mask) else 0
        pos = np.flatnonzero(mask & (scores == worst))
        iy,ix = np.unravel_index(pos[0],scores.shape) if pos.size else (-1,-1)
        result[key] = {'blocs':int(mask.sum()),'pire_256':worst,'x':int(ix*16),'y':int(iy*16),
                       'niveaux':worst/256.,'pixels':int(area[mask].sum()),
                       'somme_ponderee_256':int(np.sum(scores[mask]*area[mask],dtype=np.uint64))}
    return result


def lire(source):
    checks = sorted((mesurer(p) for p in source.glob('*.u32')),key=lambda s:s['id'])
    counts = {kind:len(list(source.glob(f'*-{kind}.u8'))) for kind in ('pris','refus')}
    print(json.dumps({'masques':counts,'controle_observe':bool(checks),'controles':checks},ensure_ascii=False,indent=2))


def quadrants(video,dest,seuil):
    """Indice calculé sur le seul Y 8 bits du film, avant lecture du graphe ou de ses résultats."""
    meta = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v','-show_entries',
        'stream=width,height,pix_fmt,color_range,color_space:frame=best_effort_timestamp_time','-of','json',video]))
    stream = meta['streams'][0]
    h,w = stream['height'],stream['width']
    if (h%8 or w%64 or stream['pix_fmt']!='yuv420p' or stream['color_range']!='tv' or stream['color_space']!='bt709'):
        raise ValueError('cette sonde attend le Y 8 bits BT.709 limité, H divisible par 8 et W par 64')
    stamps = [round(float(f['best_effort_timestamp_time'])*1e6) for f in meta['frames']]
    if len(set(stamps))!=len(stamps) or not 0 < seuil:
        raise ValueError('PTS non uniques ou seuil invalide')
    dest.mkdir(parents=True,exist_ok=False)
    argv=['ffmpeg','-hide_banner','-v','error','-threads','2','-i',str(video),'-map','0:v','-vf','extractplanes=y',
          '-pix_fmt','gray','-fps_mode','passthrough','-c:v','rawvideo','-f','rawvideo','pipe:1']
    previous=None
    with subprocess.Popen(argv,stdout=subprocess.PIPE) as proc:
        for i,pts in enumerate(stamps):
            raw=proc.stdout.read(h*w)
            if len(raw)!=h*w:
                raise ValueError(f'plan Y incomplet au PTS {pts}')
            current=np.frombuffer(raw,'u1').reshape(h,w).astype('i2')
            if previous is not None:
                sums=np.abs(current-previous).reshape(h//8,8,w//8,8).sum(axis=(1,3),dtype=np.int32)
                flags=sums>64*seuil
                if flags.shape[0]%2:
                    flags=np.pad(flags,((0,1),(0,0)),constant_values=False)
                tiles=flags.reshape(flags.shape[0]//2,2,w//64,8).any((1,3))
                tiles.astype('u1').tofile(dest/f'{stamps[i-1]}-{pts}.u8')
            previous=current
        if proc.stdout.read(1) or proc.wait()!=0:
            raise ValueError('nombre de plans Y incompatible avec les PTS')
    with video.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    (dest/'source.json').write_text(json.dumps({'video':str(video.resolve()),'sha256':digest,'seuil':seuil,
        'paires':len(stamps)-1,'forme_y':[h,w],'tuile_entree':[16,64]},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest='operation',required=True)
    add = subs.add_parser('instrumenter')
    add.add_argument('build',type=Path)
    add.add_argument('dest',type=Path)
    add.add_argument('--ninja',default='ninja')
    add.add_argument('--chaque-image',action='store_true',help='contrôler chaque image régionale dans cette capture diagnostique')
    read = subs.add_parser('lire')
    read.add_argument('source',type=Path)
    sg = subs.add_parser('quadrants',help='générer les indices par 8×8 depuis la source Y seule (audit de qualité)')
    sg.add_argument('video',type=Path)
    sg.add_argument('dest',type=Path)
    sg.add_argument('--seuil',type=float,required=True)
    args = parser.parse_args()
    if args.operation == 'quadrants':
        quadrants(args.video,args.dest,args.seuil)
    elif args.operation == 'lire':
        lire(args.source)
    else:
        instrumenter(args.build.resolve(),args.dest.resolve(),args.ninja,args.chaque_image)
