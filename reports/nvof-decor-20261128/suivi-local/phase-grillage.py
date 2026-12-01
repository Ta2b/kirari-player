"""Diagnostic déphasage sur captures source SPAN réelles et mêmes PTS intermédiaires."""
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('recomposition',HERE/'composition-span-grillage.py');rec=importlib.util.module_from_spec(spec);spec.loader.exec_module(rec)
ROOT=rec.ROOT;CAPS=rec.CAPS
SOURCES=CAPS.parent/'source-span-endpoints-20261128'
BT709=rec.BT709


def snap_rgb(path):return np.array(Image.open(path),float)


def map_display(x,y,model,t):
    c=model;lin=np.array([[1+c[1]/480,c[2]/480],[c[4]/480,1+c[5]/480]])
    off=np.array([c[0],c[3]])-(lin-np.eye(2))@np.array([480,270]);inv=np.linalg.inv(np.eye(2)+t*(lin-np.eye(2)))
    s=8/3;q=np.stack([(x.ravel()+.5)/s,(y.ravel()+.5)/s]);a=inv@(q-t*off[:,None]);b=lin@a+off[:,None]
    return (s*a-.5).reshape(2,*x.shape),(s*b-.5).reshape(2,*x.shape)


def phase(source,target):
    # Cherche le déplacement relatif, pas la phase absolue du monde : le motif est périodique.
    a=source@BT709;b=target@BT709;h,w=a.shape
    y,x=np.mgrid[12:h-12:2,12:w-12:2];ref=b[y,x]
    def score(dx,dy):
        pred=rec.bilinear(a,x+dx,y+dy);v=pred-pred.mean();r=ref-ref.mean()
        return float((v*r).mean()/max(np.sqrt(np.mean(v*v)*np.mean(r*r)),1e-6)),float(np.mean(abs(pred-ref)))
    candidates=[(*score(dx,dy),dx,dy) for dx in range(-10,11) for dy in range(-10,11)]
    best=max(candidates,key=lambda z:z[0]);cx,cy=best[2:]
    best=max([(*score(dx,dy),float(dx),float(dy)) for dx in np.arange(cx-1,cx+1.01,.1) for dy in np.arange(cy-1,cy+1.01,.1)],key=lambda z:z[0])
    return {'corr_at_zero':score(0,0)[0],'mae_at_zero':score(0,0)[1],'corr_best':best[0],'mae_best':best[1],'dx':best[2],'dy':best[3]}


def main():
    x0,x1,y0,y1=120,420,1140,1340
    off=snap_rgb(CAPS/'off-003.ppm')[y0:y1,x0:x1];on=snap_rgb(CAPS/'on-003.ppm')[y0:y1,x0:x1]
    a,b=[snap_rgb(SOURCES/name) for name in ['off-001.ppm','off-002.ppm']]
    sd={};h,w=off.shape[:2]
    for f,actual in [(37,a),(38,b)]:
        # CPU SPAN FP32 agrandi, projection 3:2 pour validation locale contre la vraie capture de source.
        cpu=np.load(ROOT/f'f{f}-span.npy')*255
        cpu=np.clip(rec.resize_float(cpu[1710-1408:2010-1408,180:630],w,h,Image.Resampling.LANCZOS),0,255)
        got=actual[y0:y1,x0:x1];dy=(cpu-got)@BT709
        sd[f'end{f}']={'Y_mae':float(abs(dy).mean()),'corr':float(np.corrcoef((cpu@BT709).ravel(),(got@BT709).ravel())[0,1]),'phase':phase(cpu,got)}
    rows=np.genfromtxt('/tmp/nia-decor/masque-fin/baseline/ref.tsv',names=True,delimiter='\t');model=[rows[37][f'm{k}'] for k in range(6)];t=5/7
    y,x=np.mgrid[y0:y1,x0:x1];qa,qb=map_display(x,y,model,t);wa,wb=rec.sample(a,qa),rec.sample(b,qb)
    g=(1-t)*wa+t*wb;d=abs((wa-wb)@BT709);alpha=np.clip(1-(d-4)/8,0,1)
    pred=np.clip(off+alpha[:,:,None]*(g-off),0,255)
    sd['display_guard']={'alpha':rec.alpha_stats(alpha),'phase_G_vs_OFF':phase(g,off),'phase_A_vs_B':phase(wa,wb),'phase_G_vs_ON':phase(g,on),
       'phase_source_A_vs_OFF':phase(a[y0:y1,x0:x1],off),'phase_source_B_vs_OFF':phase(b[y0:y1,x0:x1],off),
       'texture_G':rec.texture_stats(g),'texture_pred':rec.texture_stats(pred),'delta_corr':float(np.corrcoef(((pred-off)@BT709).ravel(),((on-off)@BT709).ravel())[0,1]),
       'delta_Y_mae':float(abs((pred-off)@BT709).mean())}
    sd['patches']=[]
    for row in range(2):
        for col in range(3):
            p=g[row*100:(row+1)*100,col*100:(col+1)*100];q=off[row*100:(row+1)*100,col*100:(col+1)*100]
            sd['patches'].append(dict(row=row,col=col,**phase(p,q)))
    print(json.dumps(sd,indent=2),flush=True);(ROOT/'phase.json').write_text(json.dumps(sd,indent=2)+'\n')
    montage=Image.new('RGB',(w*3,(h+20)*2));dr=ImageDraw.Draw(montage)
    for i,(label,pic) in enumerate([('SPAN A',wa),('SPAN B',wb),('G affine',g),('RIFE OFF',off),('vrai ON',on),('garde source affichée',pred)]):
        px,py=i%3*w,i//3*(h+20);montage.paste(Image.fromarray(np.clip(pic,0,255).astype(np.uint8)),(px,py+20));dr.text((px+4,py+3),label,fill='white')
    montage.save(ROOT/'phase-montage.png')


if __name__=='__main__':main()
