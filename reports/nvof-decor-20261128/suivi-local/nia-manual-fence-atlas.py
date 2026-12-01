"""Prototype visuel hors ligne, à annotation manuelle, du panneau frontal Nia E07.

Ne caractérise ni la détection automatique, ni la présentation écran, ni le
runtime. L'atlas utilise aussi les sources futures du plan. A = composition
off (primaire éventuel, pas de secondaire), B = cette même composition avec
matière du panneau remplacée. Les vraies images de B sont donc aussi modifiées.
"""

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[3]
CAMPAIGN = ROOT / "build/chantier-nvidia/nvof-nia-motion-20261129"
MODEL = Path("/tmp/nia-decor/deux-locaux/nia7-local-gap/ref.tsv")
DECODE = ROOT / "build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/decode.log"
W, H = 1280, 720
Y0 = 520
SCALE = 2
ATLAS_X0, ATLAS_Y0 = -370, 542
ATLAS_W, ATLAS_H = 1450 * SCALE, 184 * SCALE
FPS = "48000/1001"
BT709 = np.array([.2126, .7152, .0722], np.float32)
PREVIEW_INDEX = (0, 26, 50, 98, 120, 164)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source(row):
    l, r, num, den = row["source_identity"]
    return l == r and num == 0


def decode(campaign, rows, selected=None):
    """Lit la preuve FFV1 ; SHA de chaque composition décodée, sans PPM."""
    clip = campaign / "comparison.mkv"
    if selected is not None:
        for idx in selected:
            # FFV1 g=1 ; seek légèrement avant, hash obligatoire.
            seek = max(0, (idx - .45) * 1001 / 48000)
            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                "-ss", f"{seek:.9f}", "-i", str(clip), "-frames:v", "1",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
            ])
            if len(raw) != W * H * 6 or sha(raw) != rows[idx]["joined_rgb_sha256"]:
                raise ValueError(f"seek vidéo non exact index {idx}")
            yield idx, np.frombuffer(raw, np.uint8).reshape(H, 2*W, 3)[:, :W].copy()
        return
    proc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", str(clip),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ], stdout=subprocess.PIPE)
    try:
        for idx, row in enumerate(rows):
            raw = proc.stdout.read(W * H * 6)
            if len(raw) != W * H * 6 or sha(raw) != row["joined_rgb_sha256"]:
                raise ValueError(f"composition source invalide index {idx}")
            yield idx, np.frombuffer(raw, np.uint8).reshape(H, 2*W, 3)[:, :W].copy()
        if proc.stdout.read(1):
            raise ValueError("composition supplémentaire")
        if proc.wait() != 0:
            raise RuntimeError("décodage FFV1")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


def geometry(rows, model_path, decode_log):
    """Historique des affines locales A, sans utiliser de synthèse ni atlas."""
    hist = {int(Decimal(m[2])*1000000): int(m[1]) for m in re.finditer(
        r"n:\s*(\d+)\s+pts:[^ ]+\s+pts_time:([0-9.]+)", decode_log.read_text())}
    records = np.genfromtxt(model_path, names=True, delimiter="\t")
    ref = {int(r["pair"]): r for r in records}
    src = [r for r in rows if source(r)]
    first, last = hist[src[0]["pts_us"]], hist[src[-1]["pts_us"]]
    if [hist[r["pts_us"]] for r in src] != list(range(first, last + 1)):
        raise ValueError("chronologie source historique incompatible")
    cumulative = [np.eye(3)]
    for n in range(first, last):
        r = ref[n]
        if r["cut"] or r["fade"] or not r["first"]:
            raise ValueError(f"historique interrompu f{n}")
        a,b,c,d,e,f = [r[f"a{k}"] for k in range(6)]
        L = np.array([[1+b/480, c/480], [e/480, 1+f/480]])
        t = (4/3)*(np.array([a,d]) - (L-np.eye(2)) @ [480,270])
        A = np.eye(3)
        A[:2, :2], A[:2, 2] = L, t
        cumulative.append(A @ cumulative[-1])
    cumulative = np.array(cumulative)
    duration = src[-1]["pts_us"]-src[0]["pts_us"]
    src_t = (np.array([r["pts_us"] for r in src])-src[0]["pts_us"])/duration
    velocity = np.einsum("t,tij->ij", src_t, cumulative-np.eye(3))/(src_t @ src_t)
    time = (np.array([r["pts_us"] for r in rows])-src[0]["pts_us"])/duration
    smooth = np.eye(3) + time[:,None,None]*velocity
    # Points physiques manuels : bas du rail et partie basse, 3 abscisses.
    points = np.array([[20,530,1035,20,530,1035], [550,550,550,719,719,719], [1]*6])
    delta = np.einsum("tij,jk->tik", cumulative-smooth[::2], points)[:,:2]
    stats = {
        "historical_source_range": [first,last],
        "model_sha256": sha(model_path.read_bytes()),
        "source_pts_us": [r["pts_us"] for r in src],
        "raw_source_transforms": cumulative.tolist(),
        "affine_velocity_per_second": (velocity/(duration/1e6)).tolist(),
        "residual_points_xy_max_px": abs(delta).max(axis=(0,2)).tolist(),
        "residual_points_xy_rms_px": np.sqrt(np.mean(delta*delta,axis=(0,2))).tolist(),
    }
    return cumulative, smooth, stats


def panel_domain(x,y):
    """Annotation manuelle dans le repère f37, pas un rectangle de sélection.

    Le rail BAS est à y~548 ; le montant du coin oblique (x~1043–1056)
    reste au témoin, comme le rail haut/les pointes. Les montants devant
    la maille et le rail bas font partie de l'atlas. Au bord de l'écran,
    seule la matière réellement observée est admissible.
    """
    return (y >= 548) & (x <= 1041 + .075*(y-548))


def actor_mask(im):
    """Matte guidée par annotation Nia ; pas une preuve sémantique générique.

    Rectangle de recherche seulement, graine fixe taille (630,470), couleurs
    de la peau/vêtements et absence de motif fin. Composante de la graine +
    remplissage intérieur + marge 3 px : ne jamais peindre un pixel exclu.
    """
    ax, ay, ax1 = 450, 320, 809
    a = im[ay:,ax:ax1].astype(np.float32)
    r,g,b = a.transpose(2,0,1)
    red = Image.fromarray(r.astype(np.uint8))
    spread = (np.asarray(red.filter(ImageFilter.MaxFilter(5))).astype(int) -
              np.asarray(red.filter(ImageFilter.MinFilter(5))).astype(int))
    seed = (((r-g-.55*(g-b))>4)&(r>28)) | ((r>160)&(spread<45))
    local = np.asarray(Image.fromarray(seed.astype(np.uint8)*255).filter(ImageFilter.BoxBlur(2)))>120
    p = Image.fromarray(local.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    seed_xy = (630-ax,470-ay)
    if p.getpixel(seed_xy) != 255:
        raise ValueError("graine manuelle acteur non observée")
    ImageDraw.floodfill(p, seed_xy, 128)
    p = Image.fromarray((np.asarray(p)==128).astype(np.uint8)*255)
    padded = Image.new("L",(p.width+2,p.height+2))
    padded.paste(p,(1,1))
    ImageDraw.floodfill(padded,(0,0),128)
    p = Image.fromarray((np.asarray(padded)[1:-1,1:-1]!=128).astype(np.uint8)*255)
    mask = np.zeros((H,W),bool)
    mask[ay:,ax:ax1] = np.asarray(p.filter(ImageFilter.MaxFilter(7)))>0
    return mask


def min_box(a,r):
    """Érosion séparable : coût linéaire en rayon, indépendante par canal."""
    h,w = a.shape[:2]
    p = np.pad(a,((0,0),(r,r),(0,0)),mode="edge")
    out = p[:,:w].copy()
    for i in range(1,2*r+1):
        np.minimum(out,p[:,i:i+w],out=out)
    p = np.pad(out,((r,r),(0,0),(0,0)),mode="edge")
    out = p[:h].copy()
    for i in range(1,2*r+1):
        np.minimum(out,p[i:i+h],out=out)
    return out


def dark_floor(im, actor):
    """Fond approximatif estimé aux trous sombres des vraies mailles.

    Ce n'est pas une plaque vraie du fond : les trous ne sont pas séparables
    de façon exacte depuis ces images composées. Les grands détails de fond
    derrière la maille ne sont pas reconstruits. Au milieu, interpolation
    des deux estimations source, pas de plan déplacé avec la matière.
    """
    r = im[Y0:].copy()
    r[actor[Y0:]] = 255
    floor = min_box(r,8)
    valid = floor.min(axis=2)<200
    # On ne laisse pas un acteur exclu (255) contaminer le fond par lissage.
    num = np.asarray(Image.fromarray(np.where(valid[...,None],floor,0)).filter(ImageFilter.BoxBlur(3)),np.float32)
    den = np.asarray(Image.fromarray(valid.astype(np.uint8)*255).filter(ImageFilter.BoxBlur(3)),np.float32)/255
    val = den>.05
    out = np.zeros_like(num)
    np.divide(num,den[...,None],out=out,where=val[...,None])
    return np.clip(out,0,255), val


def source_material(im, actor, floor):
    # alpha photométrique approchée : métal doré, Y de référence 205.
    # P prémultiplié par alpha ; la recomposition sur le même fond restitue
    # le pixel d'origine avant quantification à l'erreur d'écrêtage près.
    rgb = im[Y0:].astype(np.float32)
    y0, y = floor @ BT709, rgb @ BT709
    alpha = np.clip((y-y0)/np.maximum(205-y0,1),0,1)
    premul = np.clip(rgb-(1-alpha[...,None])*floor,0,255)
    return premul, alpha*255


def transform_f(a, size, mat, mode=Image.Resampling.BICUBIC):
    return np.asarray(Image.fromarray(a.astype(np.float32)).transform(
        size, Image.Transform.AFFINE, tuple(mat[:2].ravel()), resample=mode),np.float32)


def atlas_from_sources(campaign, rows, raw_t, sample_indices):
    """Atlas 2×, moyenne statique des échantillons réels recalés bicubiques."""
    sy,sx = np.mgrid[:ATLAS_H,:ATLAS_W]
    mx,my = ATLAS_X0+(sx+.5)/SCALE,ATLAS_Y0+(sy+.5)/SCALE
    panel = panel_domain(mx,my)
    count = np.zeros((ATLAS_H,ATLAS_W),np.uint8)
    sums = np.zeros((ATLAS_H,ATLAS_W,4),np.float32)
    atlas_to_material = np.array([[1/SCALE,0,ATLAS_X0],[0,1/SCALE,ATLAS_Y0],[0,0,1]])
    source_to_roi = np.array([[1,0,0],[0,1,-Y0],[0,0,1]])
    for idx, im in decode(campaign, rows, sample_indices):
        if not source(rows[idx]):
            raise ValueError("synthèse interdite dans atlas")
        actor = actor_mask(im)
        floor, valid_floor = dark_floor(im,actor)
        p,a = source_material(im,actor,floor)
        good = ~actor[Y0:] & valid_floor
        # Empreinte bicubique: ne pas lire de couleur d'acteur à proximité.
        safe = np.asarray(Image.fromarray(good.astype(np.uint8)*255).filter(ImageFilter.MinFilter(5)))>0
        T = source_to_roi @ raw_t[idx//2] @ atlas_to_material
        visible = transform_f(safe, (ATLAS_W,ATLAS_H),T,Image.Resampling.NEAREST)>.99
        visible &= panel
        for c, v in enumerate([p[:,:,0],p[:,:,1],p[:,:,2],a]):
            warped = transform_f(v,(ATLAS_W,ATLAS_H),T)
            sums[:,:,c] += np.where(visible,warped,0)
        count += visible
        print(f"atlas source {idx}: {int(visible.sum())} texels observés",flush=True)
    atlas = np.zeros_like(sums)
    np.divide(sums,count[...,None],out=atlas,where=count[...,None]>0)
    return np.clip(atlas,0,255),count


def screen_domain(T):
    yy,xx = np.mgrid[Y0:H,:W]
    inv = np.linalg.inv(T)
    x = inv[0,0]*(xx+.5)+inv[0,1]*(yy+.5)+inv[0,2]
    y = inv[1,0]*(xx+.5)+inv[1,1]*(yy+.5)+inv[1,2]
    return panel_domain(x,y)


def render(im,actor,floor,valid_floor,T,atlas,count):
    # Échantillonnage unique de l'atlas statique, pas d'alpha avec RIFE.
    # Normalisation de couverture pour le filtre ; le centre doit avoir
    # été observé. Aucun remplissage d'une région hors observation.
    screen_to_atlas = np.array([[SCALE,0,-SCALE*ATLAS_X0],[0,SCALE,-SCALE*ATLAS_Y0],[0,0,1]])
    roi_to_screen = np.array([[1,0,0],[0,1,Y0],[0,0,1]])
    R = screen_to_atlas @ np.linalg.inv(T) @ roi_to_screen
    size = (W,H-Y0)
    observed = count>0
    center = transform_f(observed,size,R,Image.Resampling.NEAREST)>.99
    weight = transform_f(observed,size,R,Image.Resampling.BILINEAR)
    values = np.stack([transform_f(atlas[:,:,c],size,R,Image.Resampling.BILINEAR) for c in range(4)],axis=-1)
    np.divide(values,weight[...,None],out=values,where=weight[...,None]>0)
    # alpha = transmission du matériau, pas un mélange entre deux phases.
    alpha = np.clip(values[:,:,3]/255,0,1)
    composed = np.rint(np.clip(values[:,:,:3]+(1-alpha[...,None])*floor,0,255)).astype(np.uint8)
    domain = screen_domain(T)
    visible = domain & ~actor[Y0:]
    patch = visible & center & (weight>0) & valid_floor
    result = im.copy()
    result[Y0:][patch] = composed[patch]
    if np.any(result[actor]!=im[actor]) or np.any(result[:Y0]!=im[:Y0]):
        raise AssertionError("matte acteur / hors panneau")
    return result, patch, {
        "visible_domain_pixels": int(visible.sum()),
        "patched_pixels": int(patch.sum()),
        "unobserved_pixels": int((visible & ~center).sum()),
        "unknown_floor_pixels": int((visible & ~valid_floor).sum()),
        "protected_actor_pixels": int(actor.sum()),
    }


def mix_floor(fa,va,fb,vb,t):
    den = (1-t)*va.astype(np.float32)+t*vb.astype(np.float32)
    a = (1-t)*np.where(va[...,None],fa,0)+t*np.where(vb[...,None],fb,0)
    np.divide(a,den[...,None],out=a,where=den[...,None]>0)
    return a,den>0


def preview(campaign,rows,raw_t,smooth,atlas,count,out):
    """Comparatif sur sources et synthèses (pour inspection avant vidéo)."""
    indices = [0,25,49,97,120,164]
    needed = sorted(set(indices)|{n+d for n in indices if n%2 for d in (-1,1)})
    frames = dict(decode(campaign,rows,needed))
    sheet = Image.new("RGB",(2*W, (H-Y0+19)*len(indices)))
    annotate = Image.new("RGB",(W, (H-Y0+19)*len(indices)))
    sdraw, adraw = ImageDraw.Draw(sheet), ImageDraw.Draw(annotate)
    for j,idx in enumerate(indices):
        im = frames[idx]
        actor = actor_mask(im)
        if idx%2:
            l,r = frames[idx-1],frames[idx+1]
            fa,va = dark_floor(l,actor_mask(l)); fb,vb = dark_floor(r,actor_mask(r))
            t = rows[idx]["source_identity"][2]/rows[idx]["source_identity"][3]
            f,v = mix_floor(fa,va,fb,vb,t)
        else:
            f,v = dark_floor(im,actor)
        result,mask,stats = render(im,actor,f,v,smooth[idx],atlas,count)
        y = j*(H-Y0+19)
        info = f"{idx} PTS {rows[idx]['pts_us']} — {stats['patched_pixels']}/{stats['visible_domain_pixels']} px"
        sdraw.text((4,y+2),f"A témoin | {info}",fill="white")
        sdraw.text((W+4,y+2),"B prototype atlas",fill="white")
        sheet.paste(Image.fromarray(im[Y0:]),(0,y+19))
        sheet.paste(Image.fromarray(result[Y0:]),(W,y+19))
        rgb = im[Y0:].copy()
        rgb[actor[Y0:]] = (.60*rgb[actor[Y0:]]+.40*np.array([255,0,255])).astype(np.uint8)
        rgb[mask] = (.80*rgb[mask]+.20*np.array([0,255,255])).astype(np.uint8)
        adraw.text((4,y+2),f"{info} — magenta protégé, cyan matière",fill="white")
        annotate.paste(Image.fromarray(rgb),(0,y+19))
        print(info,stats,flush=True)
    sheet.save(out/"preview.png")
    annotate.save(out/"matte-preview.png")


def encode(campaign,rows,smooth,atlas,count,out):
    """Un flux décodé ; attente d'un vrai endpoint, aucune PPM temporaire."""
    movie = out/"comparison-manual.mkv"
    proc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{W*2}x{H}",
        "-framerate", FPS, "-i", "-",
        "-vf", "setparams=range=full:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=gbr",
        "-c:v", "ffv1", "-level", "3",
        "-g", "1", "-threads", "2", "-pix_fmt", "bgr0",
        "-color_range", "pc", "-colorspace", "rgb",
        "-color_primaries", "bt709", "-color_trc", "iec61966-2-1",
        "-fps_mode", "passthrough", "-metadata",
        "title=Nia E07 — A témoin exact à gauche / B atlas manuel à droite", str(movie)
    ],stdin=subprocess.PIPE)
    rec = []
    prev_floor = prev_valid = pending = None

    def send(idx,im,actor,f,v):
        result,patch,stats = render(im,actor,f,v,smooth[idx],atlas,count)
        joined = np.concatenate([im,result],axis=1).tobytes()
        proc.stdin.write(joined)
        row = rows[idx]
        rec.append({"index":idx,"pts_us":row["pts_us"],"tick":row["tick"],
            "nominal_pts_us":row["nominal_pts_us"],"source_identity":row["source_identity"],
            "baseline_rgb_sha256":sha(im.tobytes()),"prototype_rgb_sha256":sha(result.tobytes()),
            "joined_rgb_sha256":sha(joined),"is_source":source(row),**stats})
        if idx%20==0:
            print("encodé",idx,stats,flush=True)

    try:
        for idx,im in decode(campaign,rows):
            if not source(rows[idx]):
                if pending is not None or prev_floor is None:
                    raise ValueError("cadence source/synthèse inattendue")
                pending = (idx,im,actor_mask(im))
                continue
            actor = actor_mask(im)
            f,v = dark_floor(im,actor)
            if pending is not None:
                pi,pu,pa = pending
                t = rows[pi]["source_identity"][2]/rows[pi]["source_identity"][3]
                pf,pv = mix_floor(prev_floor,prev_valid,f,v,t)
                send(pi,pu,pa,pf,pv)
                pending = None
            send(idx,im,actor,f,v)
            prev_floor,prev_valid = f,v
        if pending is not None:
            raise ValueError("synthèse pendante")
        proc.stdin.close()
        if proc.wait() or len(rec)!=len(rows):
            raise RuntimeError("encodage incomplet")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
    (out/"manual-frames.json").write_text(json.dumps(rec,indent=2))
    return movie,rec


def timestamps(path):
    probe = json.loads(subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0","-show_streams","-show_frames",
        "-show_entries","stream=codec_name,width,height,pix_fmt,color_space,color_range,color_transfer,color_primaries,avg_frame_rate,r_frame_rate,time_base:frame=best_effort_timestamp_time",
        "-of","json",str(path)]))
    return probe["streams"][0], [Decimal(f["best_effort_timestamp_time"]) for f in probe["frames"]]


def verify_movie(movie, rec, source_clip):
    """Relit intégralement le dérivé ; vérifie chaque tick et chaque moitié."""
    proc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", str(movie),
        "-pix_fmt","rgb24","-f","rawvideo","-"
    ], stdout=subprocess.PIPE)
    try:
        for r in rec:
            raw = proc.stdout.read(W*H*6)
            if len(raw)!=W*H*6 or sha(raw)!=r["joined_rgb_sha256"]:
                raise ValueError(f"dérivé non sans perte index {r['index']}")
            a = np.frombuffer(raw,np.uint8).reshape(H,W*2,3)
            if sha(a[:,:W].tobytes())!=r["baseline_rgb_sha256"]:
                raise ValueError("témoin altéré")
            if sha(a[:,W:].tobytes())!=r["prototype_rgb_sha256"]:
                raise ValueError("prototype altéré")
        if proc.stdout.read(1) or proc.wait():
            raise ValueError("chronologie dérivée incomplète")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
    stream,ticks = timestamps(movie)
    original,original_ticks = timestamps(source_clip)
    if len(ticks)!=len(rec) or any(abs(t-Decimal(i*1001)/48000)>Decimal(".001") for i,t in enumerate(ticks)):
        raise ValueError("horodatage conteneur non nominal")
    # DefaultDuration Matroska (ns) : ffprobe réduit éventuellement 48000/1001
    # à 7001/146. Comparer l'exact même flux témoin ET ses 167 timestamps.
    if ticks!=original_ticks or any(stream[k]!=original[k] for k in ("r_frame_rate","avg_frame_rate","time_base")):
        raise ValueError("cadence/horodatages différents du témoin FFV1")
    expected = {"codec_name":"ffv1","width":W*2,"height":H,"pix_fmt":"bgr0",
                "color_space":"gbr","color_range":"pc","color_primaries":"bt709",
                "color_transfer":"iec61966-2-1"}
    if any(stream.get(k)!=v for k,v in expected.items()):
        raise ValueError(f"format/couleur/cadence dérivé inattendu: {stream}")
    return {"frames":len(rec),"all_joined_sha256":True,"all_baseline_rgb_sha256":True,
            "all_prototype_rgb_sha256":True,"nominal_container_pts_verified":True,
            "all_container_timestamps_identical_to_original":True,
            "stream":stream,"file_sha256":file_sha(movie)}


def file_sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while data := f.read(1024*1024):
            h.update(data)
    return h.hexdigest()


def finish_report(out,report,rows,campaign):
    rec = json.loads((out/"manual-frames.json").read_text())
    if len(rec)!=len(rows) or any(any(a[k]!=b[k] for k in ("index","pts_us","tick","nominal_pts_us","source_identity"))
                                 for a,b in zip(rec,rows)):
        raise ValueError("sidecar non exact")
    report["verification"] = verify_movie(out/"comparison-manual.mkv",rec,campaign/"comparison.mkv")
    report["coverage"] = {
        "source_count":sum(r["is_source"] for r in rec),
        "synthetic_count":sum(not r["is_source"] for r in rec),
        "pixel_fraction_min":min(r["patched_pixels"]/r["visible_domain_pixels"] for r in rec),
        "pixel_fraction_mean":sum(r["patched_pixels"]/r["visible_domain_pixels"] for r in rec)/len(rec)}
    (out/"report.json").write_text(json.dumps(report,indent=2))


def compatibility_preview(out):
    """MP4 lossy étiqueté pour lecture facile ; le FFV1 demeure la preuve."""
    movie = out/"comparison-manual.mkv"
    dst = out/"comparison-manual-preview.mp4"
    report = json.loads((out/"report.json").read_text())
    if not report["verification"]["all_container_timestamps_identical_to_original"]:
        raise ValueError("FFV1 non vérifié")
    vf = ("drawtext=text='A - TEMOIN':x=16:y=16:fontsize=24:fontcolor=white:"
          "box=1:boxcolor=black@0.70:boxborderw=6,"
          "drawtext=text='B - ATLAS MANUEL':x=1296:y=16:fontsize=24:fontcolor=white:"
          "box=1:boxcolor=black@0.70:boxborderw=6,"
          "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p")
    subprocess.run(["ffmpeg","-v","error","-nostdin","-threads","1","-i",str(movie),
        "-vf",vf,"-filter_threads","1","-c:v","libx264","-preset","fast","-crf","15",
        "-threads","2","-pix_fmt","yuv420p","-color_range","tv","-colorspace","bt709",
        "-color_primaries","bt709","-color_trc","iec61966-2-1","-fps_mode","passthrough",
        "-enc_time_base","1:1000","-video_track_timescale","48000","-movflags","+faststart",str(dst)],check=True)
    _,original_ticks = timestamps(movie)
    stream,ticks = timestamps(dst)
    if ticks!=original_ticks or len(ticks)!=167 or stream["codec_name"]!="h264":
        raise ValueError("MP4: horodatages relatifs différents")
    if dst.stat().st_size>20*1024*1024:
        raise ValueError("MP4 >20MiB")
    report["compatibility_preview"] = {"scope":"lossy, labels en haut, pas oracle pixel",
        "all_relative_pts_identical_to_ffv1":True,"frames":len(ticks),
        "stream":stream,"size_bytes":dst.stat().st_size,"file_sha256":file_sha(dst)}
    (out/"report.json").write_text(json.dumps(report,indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",type=Path,default=CAMPAIGN)
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--decode-log",type=Path,default=DECODE)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--atlas-stride",type=int,default=3,help="une vraie source sur N")
    p.add_argument("--preview-only",action="store_true")
    p.add_argument("--reuse-atlas",action="store_true")
    p.add_argument("--verify-existing",action="store_true")
    p.add_argument("--mp4-preview",action="store_true")
    a = p.parse_args()
    if a.atlas_stride<1:
        raise ValueError("stride source")
    manifest = json.loads((a.campaign/"frames.json").read_text())
    proof = json.loads((a.campaign/"report.json").read_text())
    rows = manifest["frames"]
    if (not proof["qualified"] or not proof["timeline_qualified"] or
        len(rows)!=167 or rows[0]["pts_us"]!=1266557000 or rows[-1]["pts_us"]!=1270019000 or
        any(r["index"]!=i or r["tick"]!=i or source(r)!=(i%2==0) for i,r in enumerate(rows)) or
        any(r["rgb_diff"]["max_abs_code"]!=0 for r in rows if source(r))):
        raise ValueError("preuve source/timeline non qualifiée")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.verify_existing:
        report = json.loads((a.out/"report.json").read_text())
        finish_report(a.out,report,rows,a.campaign)
        print("FFV1 existant vérifié",report["coverage"],flush=True)
        if a.mp4_preview:
            compatibility_preview(a.out)
        return
    raw_t,smooth,geo = geometry(rows,a.model,a.decode_log)
    selected = sorted(set(range(0,len(rows),2*a.atlas_stride))|{len(rows)-1})
    if a.reuse_atlas:
        cached = np.load(a.out/"atlas.npz")
        if list(cached["sample_indices"])!=selected or str(cached["model_sha256"])!=geo["model_sha256"]:
            raise ValueError("atlas antérieur de provenance différente")
        atlas,count = cached["atlas"],cached["count"]
    else:
        atlas,count = atlas_from_sources(a.campaign,rows,raw_t,selected)
        np.savez_compressed(a.out/"atlas.npz",atlas=atlas,count=count,
                            sample_indices=selected,model_sha256=geo["model_sha256"])
    Image.fromarray(np.rint(atlas[:,:,:3]).astype(np.uint8)).save(a.out/"atlas-premul.png")
    Image.fromarray(np.rint(atlas[:,:,3]).astype(np.uint8)).save(a.out/"atlas-alpha.png")
    Image.fromarray(np.minimum(count.astype(np.uint16)*12,255).astype(np.uint8)).save(a.out/"atlas-observations.png")
    preview(a.campaign,rows,raw_t,smooth,atlas,count,a.out)
    report = {"scope":"composition seulement, prototype manuel non causal, pas runtime ni affichage",
        "input_manifest_sha256":sha((a.campaign/"frames.json").read_bytes()),
        "geometry":geo,"atlas_sample_indices":selected,
        "atlas_observed_texels":int((count>0).sum()),"atlas_observations_max":int(count.max()),
        "baseline":"A parallax OFF, témoin exact, primaire lui-même éventuellement actif",
        "material":"moyenne prémultipliée de sources recalées ; alpha et fond sombre approchés",
        "edited_sources":True,"original_media_pts_in_sidecar":True}
    if not a.preview_only:
        encode(a.campaign,rows,smooth,atlas,count,a.out)
        finish_report(a.out,report,rows,a.campaign)
    (a.out/"report.json").write_text(json.dumps(report,indent=2))
    if a.mp4_preview and not a.preview_only:
        compatibility_preview(a.out)
    print("prototype",a.out,report.get("coverage","preview seulement"),flush=True)


if __name__=="__main__":
    main()
