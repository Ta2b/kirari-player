"""Contrôles à flux oracle : une texture tenue, caméra seule, acteur rigide central ou horizontal.

Aucun résultat NVOF n'est simulé comme une mesure matérielle ; les déplacements sont connus.
"""
import sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1]).resolve()
h, w = 540, 960
y, x = np.mgrid[:h, :w]
def pattern(x, y):
    return 128 + 36*np.sin(x*.23+y*.17) + 25*np.sin(x*.053-y*.113) + 20*np.cos(x*.47+y*.37)
for name, box, speed in [('static', None, 0), ('pan', None, 3), ('fade', None, 0),
                         ('actor', (390, 50, 650, 520), 3),
                         ('horizontal_actor', (0, 420, 900, 530), 3)]:
    p = root/name
    p.mkdir(parents=True, exist_ok=True)
    for t in range(4):
        a = pattern(x-speed*t, y) if box is None else pattern(x,y)
        if box is not None:
            x0,y0,x1,y1 = box
            mask=(x>=x0+speed*t)&(x<x1+speed*t)&(y>=y0)&(y<y1)
            a[mask]=pattern(x[mask]-speed*t,y[mask])+15*np.sin(y[mask]*.31)
        if name == 'fade':
            a = a + 6*t
        np.uint8(np.clip(np.rint(a),0,255)).tofile(p/f'f{t}.y')
    for t in range(3):
        cy,cx=np.mgrid[:135,:240]
        px,py=cx*4+2,cy*4+2
        mask=np.ones((135,240),bool) if box is None else (px>=box[0]+speed*t)&(px<box[2]+speed*t)&(py>=box[1])&(py<box[3])
        flow=np.zeros((135,240,2),np.int16)
        flow[:,:,0][mask]=speed*32
        with open(p/f'f{t}.flux','wb') as f:
            flow.tofile(f)
            np.full((135,240),10,np.uint8).tofile(f)
    with open(p/'tasks.tsv','w') as f:
        for t in range(3):
            f.write(f'960\t540\t{p}/f{t}.y\t{p}/f{t+1}.y\t{p}/f{t}.flux\n')

# Zoom affine connu, avec translation : le primaire suffit, aucun plan local supplémentaire attendu.
p = root/'zoom'
p.mkdir(parents=True, exist_ok=True)
zoom = 1.002
for t in range(4):
    a = pattern(w*.5+(x-w*.5-3*t)/(zoom**t), h*.5+(y-h*.5)/(zoom**t))
    np.uint8(np.clip(np.rint(a),0,255)).tofile(p/f'f{t}.y')
for t in range(3):
    cy,cx=np.mgrid[:135,:240]
    px,py=cx*4+2,cy*4+2
    flow=np.empty((135,240,2),np.int16)
    flow[:,:,0]=np.rint(32*((zoom-1)*(px-w*.5)+3*(1+t*(1-zoom))))
    flow[:,:,1]=np.rint(32*(zoom-1)*(py-h*.5))
    with open(p/f'f{t}.flux','wb') as f:
        flow.tofile(f)
        np.full((135,240),10,np.uint8).tofile(f)
with open(p/'tasks.tsv','w') as f:
    for t in range(3):
        f.write(f'960\t540\t{p}/f{t}.y\t{p}/f{t+1}.y\t{p}/f{t}.flux\n')
