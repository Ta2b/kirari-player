"""Filtre spatial conservateur, sur les petits masques déjà sauvegardés (aucun rejeu)."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path('/tmp/nia-decor/deux-locaux')
W,H=960,540


def components(mask):
    seen=np.zeros(mask.shape,bool);out=[];rows,cols=mask.shape
    for y,x in zip(*np.where(mask)):
        if seen[y,x]:continue
        seen[y,x]=True;todo=[(y,x)];comp=[]
        while todo:
            r,c=todo.pop();comp.append((r,c))
            for j,i in [(r-1,c),(r+1,c),(r,c-1),(r,c+1)]:
                if 0<=j<rows and 0<=i<cols and mask[j,i] and not seen[j,i]:
                    seen[j,i]=True;todo.append((j,i))
        out.append(comp)
    return out


def main():
    ys,xs=np.mgrid[:34,:60];X=16*xs+8;Y=16*ys+8
    roi={'full':np.ones_like(X,bool),'fence':(X>=40)&(X<360)&(Y>=425)&(Y<500),
         'left':(X>=320)&(X<415)&(Y>=400)&(Y<510),'right':(X>=640)&(X<720)&(Y>=400)&(Y<510),
         'score':(X>=40)&(X<340)&(Y>=135)&(Y<295)}
    img=Image.new('1',(W,H));d=ImageDraw.Draw(img)
    for poly in [[(438,86),(493,86),(532,100),(546,130),(544,169),(513,166),(484,145),(462,161),(441,151),(433,121)],[(449,174),(492,177),(525,205),(525,240),(512,256),(490,275),(438,280),(437,218)],[(495,256),(515,256),(515,335),(498,403),(482,435),(464,432),(474,403),(490,349)],[(438,288),(484,278),(483,335),(465,395),(413,393),(425,353)],[(420,415),(465,435),(479,455),(481,530),(403,530),(407,470)]]:d.polygon(poly,fill=1)
    actor=np.array(img);summary={}
    for threshold in [0,4,8,16]:
        stats={k:[] for k in roi};pixels95=0;count=0
        for pair in range(14,120):
            mask=np.fromfile(ROOT/'nia7-local-gap'/'masks'/f'{pair:03}.mask',np.uint8).reshape(2,34,60)[0]
            selected=np.zeros(mask.shape,bool)
            for comp in components(mask):
                if len(comp)>=threshold:
                    for r,c in comp:selected[r,c]=True
            for name,r in roi.items():stats[name].append(float(selected[r].mean()*100))
            count+=int(selected.sum())
            if pair==95:
                a=np.repeat(np.repeat(selected,16,axis=0),16,axis=1)[:H,:W]
                pixels95=int((a&actor).sum())
        summary[str(threshold)]={**{k:float(np.median(v)) for k,v in stats.items()},'count_tiles':count,'actor95_pixels':pixels95}
    print(json.dumps(summary,indent=2))
    (ROOT/'composantes-plan.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()
