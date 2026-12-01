"""Bords réels de C1, réécrits dans l'allocation finale du produit 3×3 plein cadre."""
import numpy as np


def windows(h, w, c):
    n, trim = h * w, 1024
    flat = f"tensor<{n}x{c}xf16>"
    end = f"tensor<{trim}x{c}xf16>"
    core = f"tensor<{n - 2 * trim}x{c}xf16>"
    assert trim >= w + 1 and n % 256 == trim % 256 == 0
    ops = [f"%prefix = stablehlo.slice %x [0:{trim}, 0:{c}] : ({flat}) -> {end}",
           f"%suffix = stablehlo.slice %x [{n - trim}:{n}, 0:{c}] : ({flat}) -> {end}"]
    names = []
    for i, d in enumerate(dy * w + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)):
        if d == 0:
            names.append("%x")
            continue
        name = f"%s{i}"
        names.append(name)
        ops.append(f"%core{i} = stablehlo.slice %x [{trim + d}:{n - trim + d}, 0:{c}] : ({flat}) -> {core}")
        ops.append(f"{name} = stablehlo.concatenate %prefix, %core{i}, %suffix, dim = 0 : ({end}, {core}, {end}) -> {flat}")
    return names, ops


def finish(h, w, c):
    n, trim = h * w, 1024
    p = np.arange(n, dtype="<i4")
    y, x = np.divmod(p, w)
    edge = p[(p < trim) | (p >= n - trim) | (x == 0) | (x == w - 1)]
    assert edge.size == 3122 and np.all(edge[1:] > edge[:-1])
    y, x = np.divmod(edge, w)
    neighbors = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            good = (y + dy >= 0) & (y + dy < h) & (x + dx >= 0) & (x + dx < w)
            neighbors.append(np.where(good, edge + dy * w + dx, -1))
    inputs = np.stack(neighbors, axis=1).astype("<i4", copy=False)
    m = edge.size
    flat = f"tensor<{n}x{c}xf16>"
    all_indices = f"tensor<{m}x9xi32>"
    mask = f"tensor<{m}x9xi1>"
    gathered = f"tensor<{m}x9x{c}xf16>"
    patch = f"tensor<{m}x{9*c}xf16>"
    result = f"tensor<{m}x{c}xf16>"
    output_indices = f"tensor<{m}xi32>"
    shape = f"tensor<1x{h}x{w}x{c}xf16>"
    return [
        f'%edge_in = stablehlo.constant dense<"0x{inputs.tobytes().hex()}"> : {all_indices}',
        f'%edge_out = stablehlo.constant dense<"0x{edge.tobytes().hex()}"> : {output_indices}',
        f'%samples = "stablehlo.gather"(%flat, %edge_in) <{{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, {c}>}}> : ({flat}, {all_indices}) -> {gathered}',
        f"%integer_zero = stablehlo.constant dense<0> : {all_indices}",
        f"%inside = stablehlo.compare GE, %edge_in, %integer_zero, SIGNED : ({all_indices}, {all_indices}) -> {mask}",
        f"%visible = stablehlo.broadcast_in_dim %inside, dims = [0, 1] : ({mask}) -> tensor<{m}x9x{c}xi1>",
        f"%outside = stablehlo.constant dense<0.0> : {gathered}",
        f"%cleared = stablehlo.select %visible, %samples, %outside : tensor<{m}x9x{c}xi1>, {gathered}",
        f"%edge_patch = stablehlo.reshape %cleared : ({gathered}) -> {patch}",
        f"%edge_dot = stablehlo.dot_general %edge_patch, %weight, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : ({patch}, tensor<{c}x{9*c}xf16>) -> {result}",
        f"%edge_bias = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<{c}xf16>) -> {result}",
        f"%edge_sum = stablehlo.add %edge_dot, %edge_bias : {result}",
        f"%edge_zero = stablehlo.constant dense<0.0> : {result}",
        f"%edge = stablehlo.maximum %edge_sum, %edge_zero : {result}",
        '%whole = "stablehlo.scatter"(%result, %edge_out, %edge) ({',
        '^bb0(%previous: tensor<f16>, %replacement: tensor<f16>):',
        '  "stablehlo.return"(%replacement) : (tensor<f16>) -> ()',
        f'}}) {{indices_are_sorted = true, unique_indices = true, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}} : ({flat}, {output_indices}, {result}) -> {flat}',
        f"%image = stablehlo.reshape %whole : ({flat}) -> {shape}",
        f"return %image : {shape}"]


def comparison(a, b, h, w, c):
    a = a.reshape(h, w, c)
    b = b.reshape(h, w, c)
    boundary = np.ones((h, w), bool)
    boundary[1:h - 1, 1:w - 1] = False
    groups = {}
    for tag in ("intérieur", "bords"):
        squared, peak, points, count = 0.0, 0.0, 0, 0
        for y in range(h):
            mask = boundary[y] if tag == "bords" else ~boundary[y]
            d = a[y, mask].astype(np.float32) - b[y, mask].astype(np.float32)
            if not np.isfinite(d).all():
                raise ValueError("sortie non finie")
            if d.size:
                squared += np.square(d, dtype=np.float64).sum()
                peak = max(peak, float(np.max(np.abs(d))))
            points += np.count_nonzero(mask)
            count += np.count_nonzero(d)
        groups[tag] = {"pixels": int(points), "maximum": peak, "rmse": float(np.sqrt(squared / (points * c))),
                       "composantes_différentes": int(count)}
    assert groups["intérieur"]["pixels"] == 515404 and groups["bords"]["pixels"] == 2996
    return groups
