"""Enveloppe StableHLO du réseau SPAN émis par le frontal officiel, pour le banc de régions."""
from dataclasses import dataclass
import re

import numpy as np


def tensor(*dims, element="f16"):
    return "tensor<" + "x".join([*(str(d) for d in dims), element]) + ">"


def rgb(h, w):
    return tensor(1, 3, h, w)


@dataclass(frozen=True)
class Plan:
    height: int
    width: int
    tile_h: int
    tile_w: int
    core_h: int
    core_w: int
    starts: tuple
    halo: int
    dy: int
    dx: int
    capacity: int = 0

    @property
    def window(self):
        return min(self.height, self.core_h + 2*self.halo), min(self.width, self.core_w + 2*self.halo)

    @property
    def cost(self):
        h, w = self.window
        return len(self.starts)*h*w

    @property
    def grid(self):
        return -(-self.height//self.tile_h), -(-self.width//self.tile_w)

    @property
    def shapes(self):
        return [[1, 3, self.height, self.width], [1, 3, 2*self.height, 2*self.width],
                [1, 1, *self.grid], [1, 1, self.capacity or len(self.starts), 2]]

    @property
    def bindings(self):
        if not self.capacity:
            return self.shapes
        rows, cols = self.grid
        return [*self.shapes[:2], [1, 1, 1, rows*cols + 2*self.capacity + 1]]


def choose_plan(active, tile_h, tile_w, blocks, dy, dx):
    """Une spécialisation de fenêtre, réutilisée sur des origines fournies au GPU à l'exécution.

    Compare le rectangle englobant à des pavages de rectangles de taille fixe. Le dernier rectangle
    glisse vers l'intérieur au vrai bord. Le coût inclut halo et chevauchements de chaque appel.
    """
    h, w = active.shape
    rows, cols = np.where(active.any(axis=1))[0], np.where(active.any(axis=0))[0]
    if not len(rows) or active.all():
        raise ValueError("le plan capturé doit être une image partiellement reprise")
    y0, y1 = int(rows[0]), int(rows[-1]+1)
    x0, x1 = int(cols[0]), int(cols[-1]+1)
    halo = 2*(3*blocks + 2)
    candidates = []
    for ny in (1, 2, 3, 4, 6, 8):
        for nx in (1, 2, 3, 4, 6, 8):
            ch = 2 * -(-(y1-y0)//(2*ny))
            cw = 2 * -(-(x1-x0)//(2*nx))
            starts = []
            for row in range(y0, y1, ch):
                for col in range(x0, x1, cw):
                    if active[row:min(row+ch, y1), col:min(col+cw, x1)].any():
                        starts.append((min(row, h-ch), min(col, w-cw)))
            candidates.append(Plan(h, w, tile_h, tile_w, ch, cw, tuple(starts), halo, dy, dx))
    return min(candidates, key=lambda p: (p.cost, len(p.starts)))


def fixed_plan(core, height, width, tile_h, tile_w, blocks, dy, dx):
    """Six lignes par quatre colonnes de tuiles. Une taille et une capacité constantes par réseau."""
    rows, cols = core.shape
    rh, cw = min(6, rows), min(4, cols)
    ph, pw = min(rh*tile_h, height), min(cw*tile_w, width)
    pending = core.copy()
    starts = []
    capacity = 24
    while pending.any():
        y, x = np.argwhere(pending)[0]
        # Le rectangle contient cette tuile dans tous les cas. Ordre stable sur les ex aequo.
        candidates = ((row, col) for row in range(max(0, y-rh+1), min(y, rows-rh)+1)
                       for col in range(max(0, x-cw+1), min(x, cols-cw)+1))
        row, col = max(candidates, key=lambda v: int(pending[v[0]:v[0]+rh, v[1]:v[1]+cw].sum()))
        starts.append((min(row*tile_h, height-ph), min(col*tile_w, width-pw)))
        pending[row:row+rh, col:col+cw] = False
        if len(starts) > capacity:
            raise ValueError('repli dense : le plan dépasse la capacité de 24 fenêtres')
    p = Plan(height, width, tile_h, tile_w, ph, pw, tuple(starts), 2*(3*blocks+2), dy, dx, capacity)
    if not starts or p.cost > 0.7*width*height:
        raise ValueError('repli dense : plan vide ou coût des fenêtres au-delà de 70 % du dense')
    return p


def dynamic_slice(name, source, shape, sizes, starts):
    dims = ", ".join(map(str, sizes))
    types = ", ".join([shape, *[tensor(element="i32")]*len(starts)])
    return (f'    %{name} = "stablehlo.dynamic_slice"(%{source}, {", ".join("%"+v for v in starts)}) '
            f'{{slice_sizes = array<i64: {dims}>}} : ({types}) -> {tensor(*sizes)}')


def origin(axis, p):
    # Le runner accepte des entrées f16. Les origines sont des mots u16 exacts, lus par bitcast.
    limit = (p.height - p.window[0]) if axis == 'y' else (p.width - p.window[1])
    which = 'zero' if axis == 'y' else 'one'
    tile = dynamic_slice(axis+'word', 'positions', tensor(*p.shapes[3]), (1, 1, 1, 1), ('zero','zero','i',which))
    return f'''{tile}
    %{axis}scalar = stablehlo.reshape %{axis}word : (tensor<1x1x1x1xf16>) -> tensor<f16>
    %{axis}bits = stablehlo.bitcast_convert %{axis}scalar : (tensor<f16>) -> tensor<ui16>
    %{axis} = stablehlo.convert %{axis}bits : (tensor<ui16>) -> tensor<i32>
    %{axis}limit = stablehlo.constant dense<{limit}> : tensor<i32>
    %{axis}wanted = stablehlo.subtract %{axis}, %halo : tensor<i32>
    %{axis}start = stablehlo.clamp %zero, %{axis}wanted, %{axis}limit : tensor<i32>
    %{axis}offset = stablehlo.subtract %{axis}, %{axis}start : tensor<i32>
    %{axis}local = stablehlo.multiply %{axis}offset, %two : tensor<i32>
    %{axis}dest = stablehlo.multiply %{axis}, %two : tensor<i32>'''


def region_body(p):
    h, w = p.height, p.width
    ch, cw = 2*p.core_h, 2*p.core_w
    wh, ww = p.window
    rows, cols = p.grid
    th, tw = 2*p.tile_h, 2*p.tile_w
    mt = tensor(*p.shapes[2])
    broadcast = tensor(1, 1, rows, th, cols, tw)
    mask_pixels = tensor(1, 1, rows*th, cols*tw)
    mask_piece = tensor(1, 1, ch, cw)
    pred = tensor(1, 1, ch, cw, element="i1")
    rgb_pred = tensor(1, 3, ch, cw, element="i1")
    image, out = rgb(h,w), rgb(2*h,2*w)
    wh_type, enlarged, piece = rgb(wh,ww), rgb(2*wh,2*ww), rgb(ch,cw)
    dest = ('zero','zero','ydest','xdest')
    return f'''  func.func private @region(%image: {image}, %old: {out}, %mask: {mt}, %positions: {tensor(*p.shapes[3])}, %i: tensor<i32>) -> {out} {{
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %one = stablehlo.constant dense<1> : tensor<i32>
    %two = stablehlo.constant dense<2> : tensor<i32>
    %halo = stablehlo.constant dense<{p.halo}> : tensor<i32>
{origin('y',p)}
{origin('x',p)}
{dynamic_slice('crop','image',image,(1,3,wh,ww),('zero','zero','ystart','xstart'))}
    %net = func.call @span(%crop) : ({wh_type}) -> {enlarged}
{dynamic_slice('fresh','net',enlarged,(1,3,ch,cw),('zero','zero','ylocal','xlocal'))}
    %repeat = stablehlo.broadcast_in_dim %mask, dims = [0, 1, 2, 4] : ({mt}) -> {broadcast}
    %raster = stablehlo.reshape %repeat : ({broadcast}) -> {mask_pixels}
{dynamic_slice('core','raster',mask_pixels,(1,1,ch,cw),dest)}
    %off = stablehlo.constant dense<0.000000e+00> : {mask_piece}
    %on = stablehlo.compare NE, %core, %off, FLOAT : ({mask_piece}, {mask_piece}) -> {pred}
    %write = stablehlo.broadcast_in_dim %on, dims = [0, 1, 2, 3] : ({pred}) -> {rgb_pred}
{dynamic_slice('kept','old',out,(1,3,ch,cw),dest)}
    %pixels = stablehlo.select %write, %fresh, %kept : {rgb_pred}, {piece}
    %next = "stablehlo.dynamic_update_slice"(%old, %pixels, %zero, %zero, %ydest, %xdest) : ({out}, {piece}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {out}
    return %next : {out}
  }}'''


def wrap(module, p, dense):
    wh, ww = (p.height, p.width) if dense else p.window
    signature = re.compile(r'^  func\.func (?:public )?@main\(([^\n]*)\) -> ([^\s]+) \{', re.M)
    match = signature.search(module)
    if not match or rgb(wh, ww) not in match[1] or rgb(2*wh, 2*ww) != match[2] or '@span(' in module:
        raise ValueError("signature SPAN absente ou inattendue dans le StableHLO du SDK")
    args = [tensor(*s) for s in p.shapes]
    image, out, mask, points = args
    if p.capacity:
        metadata = tensor(*p.bindings[-1])
        control_args = f'%metadata: {metadata}'
    else:
        control_args = f'%mask: {mask}, %positions: {points}'
    body = [f'  func.func @main(%image: {image}, %previous: {out}, {control_args}) -> {out} {{']
    if dense:
        body.append(f'    %result = func.call @span(%image) : ({image}) -> {out}')
    else:
        if p.capacity:
            rows, cols = p.grid
            start = 0
            for name, length, result in [('mask', rows*cols, mask), ('positions', 2*p.capacity, points),
                                          ('countword', 1, 'tensor<f16>')]:
                part = tensor(1,1,1,length)
                body += [f'    %{name}flat = stablehlo.slice %metadata [0:1, 0:1, 0:1, {start}:{start+length}] : ({metadata}) -> {part}',
                         f'    %{name} = stablehlo.reshape %{name}flat : ({part}) -> {result}']
                start += length
            body += ['    %countbits = stablehlo.bitcast_convert %countword : (tensor<f16>) -> tensor<ui16>',
                     '    %count = stablehlo.convert %countbits : (tensor<ui16>) -> tensor<i32>']
        base = '%previous'
        if p.dy or p.dx:
            y, x = 2*p.dy, 2*p.dx
            body += ['    %black = stablehlo.constant dense<0.000000e+00> : tensor<f16>',
                     f'    %shift = stablehlo.pad %previous, %black, low = [0, 0, {y}, {x}], high = [0, 0, {-y}, {-x}], interior = [0, 0, 0, 0] : ({out}, tensor<f16>) -> {out}']
            base = '%shift'
        body.append('    %zero = stablehlo.constant dense<0> : tensor<i32>')
        sig = f'({image}, {out}, {mask}, {points}, tensor<i32>) -> {out}'
        if len(p.starts) == 1 and not p.capacity:
            body.append(f'    %result = func.call @region(%image, {base}, %mask, %positions, %zero) : {sig}')
        else:
            if not p.capacity:
                body.append(f'    %count = stablehlo.constant dense<{len(p.starts)}> : tensor<i32>')
            body.extend([f'    %end, %result = stablehlo.while(%i = %zero, %acc = {base}) : tensor<i32>, {out}',
                         '    cond {',
                         '      %more = stablehlo.compare LT, %i, %count : (tensor<i32>, tensor<i32>) -> tensor<i1>',
                         '      stablehlo.return %more : tensor<i1>', '    } do {',
                         f'      %next = func.call @region(%image, %acc, %mask, %positions, %i) : {sig}',
                         '      %one = stablehlo.constant dense<1> : tensor<i32>',
                         '      %step = stablehlo.add %i, %one : tensor<i32>',
                         f'      stablehlo.return %step, %next : tensor<i32>, {out}', '    }'])
    body += [f'    return %result : {out}', '  }']
    if not dense:
        body.append(region_body(p))
    body.append(f'  func.func private @span({match[1]}) -> {match[2]} {{')
    return module[:match.start()] + '\n'.join(body) + module[match.end():]
