#!/usr/bin/env python3
"""Tests du banc de qualité, sans modèle livré ni vidéo : python3 -I tools/bench/qualite/test_banc.py"""
import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp32  # noqa: E402
import mesures  # noqa: E402
import modeles  # noqa: E402
import rapport  # noqa: E402
import sources  # noqa: E402
import chroma444  # noqa: E402
import travail  # noqa: E402
import rife_instants  # noqa: E402
import rife_taille  # noqa: E402
import scintillement  # noqa: E402
import tuiles_controle  # noqa: E402
import tuiles_panoramique  # noqa: E402

F16 = TensorProto.FLOAT16


def save(nodes, inputs, outputs, initializers, folder, name):
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info(n, F16, s) for n, s in inputs],
                              [helper.make_tensor_value_info(n, F16, s) for n, s in outputs], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(folder, name)
    onnx.save(model, path)
    return path


def fake_rife(folder, planes=11):
    """Un « RIFE » FP16 qui rend (a + b) × gain : assez pour suivre l'entrée, la fenêtre et la précision."""
    def const(name, values):
        return numpy_helper.from_array(np.array(values, np.int64), name)

    gain = numpy_helper.from_array(np.array([1 / 3], np.float16).reshape(1, 1, 1, 1), "gain")
    nodes = [helper.make_node("Slice", ["input", "a0", "a1", "axis"], ["a"]),
             helper.make_node("Slice", ["input", "b0", "b1", "axis"], ["b"]),
             helper.make_node("Add", ["a", "b"], ["sum"]),
             helper.make_node("Mul", ["sum", "gain"], ["output"])]
    inits = [const("a0", [0]), const("a1", [3]), const("b0", [3]), const("b1", [6]), const("axis", [1]), gain]
    return save(nodes, [("input", [1, planes, "h", "w"])], [("output", [1, 3, "h", "w"])], inits, folder, "rife.onnx")


def fake_drba(folder):
    """Un « DistilDRBA » FP16 : la somme des images du centre des deux paires (plans 3 à 5 et 0 à 2)."""
    def const(name, values):
        return numpy_helper.from_array(np.array(values, np.int64), name)

    nodes = [helper.make_node("Slice", ["pair01", "b0", "b1", "axis"], ["x"]),
             helper.make_node("Slice", ["pair12", "a0", "a1", "axis"], ["y"]),
             helper.make_node("Add", ["x", "y"], ["s"]),
             helper.make_node("Mul", ["s", "half"], ["out"])]
    inits = [const("a0", [0]), const("a1", [3]), const("b0", [3]), const("b1", [6]), const("axis", [1]),
             numpy_helper.from_array(np.array([0.5], np.float16).reshape(1, 1, 1, 1), "half")]
    return save(nodes, [("pair01", [1, 7, "h", "w"]), ("pair12", [1, 7, "h", "w"])], [("out", [1, 3, "h", "w"])],
                inits, folder, "drba.onnx")


def picture(seed, h=1080, w=1920):
    return np.random.default_rng(seed).random((3, h, w), dtype=np.float32)


class Mesures(unittest.TestCase):
    def test_images_identiques(self):
        a = picture(1, 64, 64)
        m = mesures.compare(a, a)
        self.assertEqual(m["psnr"], 200.0)
        self.assertAlmostEqual(m["ssim"], 1.0)
        self.assertEqual(m["ecart_pire"], 0.0)
        self.assertEqual(m["itp_p999"], 0.0)

    def test_un_code_d_ecart(self):
        a = np.full((3, 64, 64), 0.5, np.float32)
        m = mesures.compare(a, a + 1 / 255)
        self.assertAlmostEqual(m["psnr"], 20 * np.log10(255), places=3)
        self.assertAlmostEqual(m["ecart_pire"], 1.0, places=4)
        self.assertAlmostEqual(m["ecart_moyen"], 1.0, places=4)
        self.assertGreater(m["itp_moyen"], 0.3)  # a mean grey code: below the visible threshold, but not zero
        self.assertLess(m["itp_moyen"], 3.0)

    def test_blanc_sdr_en_ictcp(self):
        i, ct, cp = mesures.ictcp(np.ones((3, 2, 2), np.float32))[:, 0, 0]
        self.assertAlmostEqual(i, 0.5807, places=3)  # PQ of 203 cd/m²
        self.assertAlmostEqual(ct, 0.0, places=3)
        self.assertAlmostEqual(cp, 0.0, places=3)


class Sources(unittest.TestCase):
    def test_le_fond_glisse_d_un_nombre_entier_de_pixels(self):
        win = sources.scene(picture(2), picture(3), (640, 384), (6, 2), (0, 0))
        self.assertEqual(len(win), sources.STEPS)
        # Outside the character (top left corner), frame k+1 is frame k shifted by (6, 2).
        np.testing.assert_array_equal(win[1][:, 0:40, 0:40], win[0][:, 2:42, 6:46])
        np.testing.assert_array_equal(win[2][:, 0:40, 0:40], win[1][:, 2:42, 6:46])

    def test_le_personnage_tient_la_pose_ou_glisse(self):
        back, fig = picture(4), picture(5)
        held = sources.scene(back, fig, (640, 384), (8, 0), (0, 0))
        np.testing.assert_array_equal(held[0][:, 180:200, 310:330], held[4][:, 180:200, 310:330])
        moved = sources.scene(back, fig, (640, 384), (0, 0), (-4, 0))
        np.testing.assert_array_equal(moved[1][:, 180:200, 300:320], moved[0][:, 180:200, 304:324])

    def test_mouvement_hors_de_l_image_refuse(self):
        with self.assertRaises(SystemExit):
            sources.scene(picture(6), picture(7), (1920, 1080), (2, 0), (0, 0))

    def test_reduction_et_bicubique(self):
        flat = np.full((3, 16, 16), 0.25, np.float32)
        np.testing.assert_allclose(sources.halve(flat), 0.25)
        np.testing.assert_allclose(sources.bicubic2(flat), 0.25, atol=1e-6)
        self.assertEqual(sources.bicubic2(flat).shape, (3, 32, 32))

    def test_fenetres_d_une_video(self):
        images = [picture(i, 16, 16) for i in range(8)]
        images[3] = images[2]  # a held drawing: windows 1 and 2 do not have three different frames
        names = [n for n, _ in sources.windows(images, 10, cut=2.0)]
        self.assertEqual(names, ["image-0", "image-3"])
        cut = sources.windows(images, 10, cut=0.0)[0][1]
        self.assertIs(cut[4], cut[2])  # cut before k+4: the edge is repeated


class Modeles(unittest.TestCase):
    def test_fenetre_comme_rife_window(self):
        out, (top, left) = modeles.pad(np.ones((3, 720, 1280), np.float32))
        self.assertEqual((out.shape, top, left), ((3, 768, 1280), 24, 0))
        self.assertEqual(float(out[:, :24].max()), 0.0)
        _, (top, left) = modeles.pad(np.ones((3, 90, 150), np.float32))
        self.assertEqual((top, left), (18, 20))  # (128 − 90) / 2 = 19 and (192 − 150) / 2 = 21, rounded to
                                                 # even

    def test_grille_du_v1(self):
        x = modeles.rife_input(np.zeros((3, 64, 128), np.float32), np.zeros((3, 64, 128), np.float32), 0.5, 11)
        self.assertEqual((x[0, 7, 0, 0], x[0, 7, 0, -1], x[0, 8, 0, 0], x[0, 8, -1, 0]), (-1.0, 1.0, -1.0, 1.0))
        self.assertAlmostEqual(float(x[0, 9, 0, 0]), 2 / 127)
        self.assertEqual(float(x[0, 6].min()), 0.5)

    def test_rife_recoit_k_et_k_plus_2(self):
        with tempfile.TemporaryDirectory() as d:
            net = modeles.Network(fake_rife(d))
            self.assertEqual((net.kind, net.planes), ("rife", 11))
            win = [np.full((3, 90, 150), v, np.float32) for v in (0.3, 0.9, 0.6, 0.9, 0.9)]
            out = net.middle(win)
            self.assertEqual(out.shape, (3, 90, 150))
            np.testing.assert_allclose(out, 0.3, atol=2e-3)  # (0,3 + 0,6) / 3

    def test_drba_recoit_k_plus_2_au_centre(self):
        with tempfile.TemporaryDirectory() as d:
            net = modeles.Network(fake_drba(d))
            self.assertEqual(net.kind, "drba")
            win = [np.full((3, 64, 64), v, np.float32) for v in (0.1, 0.9, 0.5, 0.9, 0.2)]
            np.testing.assert_allclose(net.middle(win), 0.5, atol=1e-3)

    def test_reference_fp32(self):
        with tempfile.TemporaryDirectory() as d:
            path = fake_rife(d)
            promoted = fp32.promote(onnx.load(path))
            self.assertTrue(fp32.has_fp16(onnx.load(path)))
            self.assertFalse(fp32.has_fp16(promoted))
            # The weight keeps the value of the shipped file: 1/3 rounded to half precision.
            gain = [numpy_helper.to_array(t) for t in promoted.graph.initializer if t.name == "gain"][0]
            self.assertEqual(gain.dtype, np.float32)
            self.assertEqual(float(gain.ravel()[0]), float(np.float16(1 / 3)))
            ref, shipped = modeles.Network(path, reference=True), modeles.Network(path)
            self.assertEqual((ref.dtype, shipped.dtype), (np.float32, np.float16))
            win = [picture(i, 64, 64) for i in range(5)]
            m = mesures.compare(ref.middle(win), shipped.middle(win))
            self.assertGreater(m["psnr"], 60.0)
            self.assertLess(m["psnr"], 200.0)  # FP16 rounds: the two outputs are not identical


class Seuils(unittest.TestCase):
    def report(self, psnr=60.0, codes=4.0, truth=40.0):
        return {"config": {"taille": "1280x720", "scenes": 8, "plans": 6, "source": "synthese"},
                "reseaux": [{"modele": "r.onnx", "fidelite_psnr_pire": psnr, "fidelite_ecart_pire": codes,
                             "verite_psnr": truth}]}

    def test_une_baisse_passe_le_seuil(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "seuils.json")
            rapport.write_gates(path, self.report())
            with open(path, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["reseaux"]["r.onnx"]["fidelite_psnr_pire_min"], 59.0)
            self.assertEqual(rapport.check_gates(path, self.report()), [])
            self.assertEqual(len(rapport.check_gates(path, self.report(psnr=58.5))), 1)
            self.assertEqual(len(rapport.check_gates(path, self.report(codes=6.0))), 1)
            self.assertEqual(len(rapport.check_gates(path, self.report(truth=39.5))), 1)

    def test_autre_configuration_est_un_echec_sauf_demande(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "seuils.json")
            rapport.write_gates(path, self.report())
            other = self.report(psnr=10.0)
            other["config"]["taille"] = "640x360"
            failures = rapport.check_gates(path, other)  # staying silent made the bench green without a
                                                         # verdict
            self.assertEqual(len(failures), 1)
            self.assertIn("seuils non appliqués", failures[0])
            self.assertEqual(rapport.check_gates(path, other, sans_seuils=True), [])


class Travail(unittest.TestCase):
    def test_reechantillonnage(self):
        flat = np.full((3, 54, 96), 0.25, np.float32)
        for size in ((64, 36), (96, 54), (144, 81), (192, 108)):
            out = travail.resize(flat, size, travail.hermite, 1)
            self.assertEqual(out.shape, (3, size[1], size[0]))
            self.assertLess(float(np.abs(out - 0.25).max()), 1e-6)  # a flat area stays a flat area, edges
                                                                    # included
        img = picture(3, 54, 96)
        self.assertIs(travail.resize(img, (96, 54), travail.hermite, 1), img)  # same size: nothing
        # A horizontal ramp halved stays the same ramp (half-pixel centres, no shift).
        ramp = np.broadcast_to(np.linspace(0.0, 1.0, 96, dtype=np.float32), (3, 54, 96)).copy()
        half = travail.resize(ramp, (48, 27), travail.hermite, 1)
        want = ramp.reshape(3, 27, 2, 48, 2).mean((2, 4))
        self.assertLess(float(np.abs(half - want)[:, :, 2:-2].max()), 1e-3)
        # Upwards, Lanczos gives back the starting image once brought down by averaging: no phase drift.
        up = travail.to_screen(ramp, (192, 108))
        back = up.reshape(3, 54, 2, 96, 2).mean((2, 4))
        self.assertLess(float(np.abs(back - ramp)[:, :, 4:-4].max()), 2e-3)

    def test_largeur_paire(self):
        self.assertEqual(travail.width_of(540), 960)
        self.assertEqual(travail.width_of(360), 640)
        self.assertEqual(travail.width_of(270), 480)


class Chroma444(unittest.TestCase):
    def test_aller_retour_des_couleurs(self):
        rgb = picture(3, 54, 96)
        back = chroma444.to_rgb(*chroma444.to_yuv10(rgb).astype(np.float32))
        self.assertLess(float(np.abs(back - rgb).max()), 2.0 / 876.0)  # rounding to 10 bits, no more

    def test_remontee_a_sa_place(self):
        # A chroma ramp read one column in two (left chroma) gives the ramp back; read at the vertical centre
        # (mean of two lines), it gives it back too.
        ramp = np.broadcast_to(np.arange(96, dtype=np.float64), (54, 96))
        wide = chroma444.up_axis(ramp[:, ::2], 1, 0.0)
        self.assertLess(float(np.abs(wide - ramp)[:, 6:-6].max()), 1e-6)
        rows = np.broadcast_to(np.arange(54, dtype=np.float64)[:, None], (54, 96))
        tall = chroma444.up_axis(rows.reshape(27, 2, 96).mean(1), 0, 0.5)
        self.assertLess(float(np.abs(tall - rows)[6:-6].max()), 1e-6)
        flat = np.full((27, 48), 512.0)
        self.assertLess(float(np.abs(chroma444.up_axis(flat, 0, 0.5) - 512.0).max()), 1e-9)  # bords compris


class RifeTaille(unittest.TestCase):
    def test_moyenne_de_surface(self):
        ramp = np.tile(np.arange(6, dtype=np.float32), (1, 3, 1))  # 1 × 3 × 6
        out = rife_taille.resize(ramp, 4, 2, rife_taille._area_axis)  # 6 → 4 columns: 1.5 pixels per output
        np.testing.assert_allclose(out[0, 0], [1 / 3, 5 / 3, 10 / 3, 14 / 3], atol=1e-6)
        np.testing.assert_allclose(out.sum(), ramp.mean() * 8, rtol=1e-6)  # the mean is kept

    def test_bilineaire_garde_une_image_unie(self):
        flat = np.full((4, 9, 16), 3.0, np.float32)
        np.testing.assert_allclose(rife_taille.resize(flat, 48, 27, rife_taille._linear_axis), 3.0, atol=1e-6)

    def test_warp(self):
        img = picture(3, 32, 48)
        zero = np.zeros((32, 48), np.float32)
        np.testing.assert_allclose(rife_taille.warp(img, zero, zero), img, atol=1e-6)
        moved = rife_taille.warp(img, zero + 2.0, zero - 1.0)  # reads 2 px to the right, 1 px higher
        np.testing.assert_allclose(moved[:, 1:, :-2], img[:, :-1, 2:], atol=1e-6)
        half = rife_taille.warp(img, zero + 0.5, zero)
        np.testing.assert_allclose(half[:, :, :-1], (img[:, :, :-1] + img[:, :, 1:]) / 2, atol=1e-6)


class RifeInstants(unittest.TestCase):
    def test_milieu_rendu_tel_quel(self):
        a, b = picture(3, 16, 24), picture(3, 16, 24)[:, ::-1, :].copy()
        flow = np.zeros((4, 16, 24), np.float32)
        mask = np.full((1, 16, 24), 0.3, np.float32)
        np.testing.assert_allclose(rife_instants.blend_at(a, b, flow, mask, 0.5), a * 0.3 + b * 0.7, atol=1e-5)

    def test_loi_de_melange_hors_du_milieu(self):
        a, b = np.zeros((3, 8, 8), np.float32), np.ones((3, 8, 8), np.float32)
        flow, mask = np.zeros((4, 8, 8), np.float32), np.full((1, 8, 8), 0.5, np.float32)
        # logit(m) = logit(0.5) + B ln((1 − t) / t): at t = 1/3, m = σ(2.591 ln 2), weight of a.
        m = 1 / (1 + np.exp(-rife_instants.BLEND_LAW_B * np.log(2)))
        np.testing.assert_allclose(rife_instants.blend_at(a, b, flow, mask, 1 / 3), 1 - m, atol=1e-5)

    def test_mouvement_prolonge_en_ligne_droite(self):
        # A uniform 6 px motion (a towards b) at the middle: at t = 1/3, a is read 2 px back.
        a = picture(3, 16, 32)
        flow = np.zeros((4, 16, 32), np.float32)
        flow[0], flow[2] = -3.0, 3.0
        mask = np.full((1, 16, 32), 1.0, np.float32)
        out = rife_instants.blend_at(a, a, flow, mask, 1 / 3)
        np.testing.assert_allclose(out[:, :, 4:], a[:, :, 2:-2], atol=1e-4)


class Scintillement(unittest.TestCase):
    def test_plans_coupes_fondus_et_porte(self):
        """Un panoramique de 3 px par image (12 images), une coupe, un dessin tenu qui finit en fondu (12 images).
        La sortie « calme » tremble moins que la « vive » : elle doit gagner chaque plan, la coupe fermer le premier
        et le fondu être exclu. Le flux est exact (0 ou 3 px, le meilleur des deux), lu par lots de 10 images. Puis :
        une sortie décalée d'une image est refusée, une plus courte signalée, et le fichier d'un faux nvof_dump (le
        format S10.5, aller puis retour) recale le panoramique au point près, la grille de 4 tombant sur ses blocs."""
        rng = np.random.default_rng(1)
        tex = [scintillement.box(rng.uniform(0, 255, (60, 160)).astype(np.float32), 2) for _ in range(2)]
        refs = [tex[0][5:45, 3 * n:3 * n + 64] for n in range(12)]
        refs += [tex[1][5:45, 40:104] * (1.0 - 0.02 * max(0, n - 8)) for n in range(12)]
        refs = [np.repeat(np.clip(r, 0, 255)[..., None], 3, 2).astype(np.uint8) for r in refs]

        def flux(imgs):
            out = []
            for a, b in zip(imgs, imgs[1:]):
                ya, yb = scintillement.luma(a), scintillement.luma(b)
                d = min((0, 3), key=lambda d: np.abs(ya[:, d:] - yb[:, :64 - d]).mean())
                fa = np.zeros((2, 40, 64), np.float32)
                fa[0] = d
                out.append(scintillement.Aligned(fa, None))
            return out

        def noisy(amp):
            return [scintillement.luma(r) + rng.uniform(-amp, amp, (40, 64)) for r in refs]

        outs = {"vive": noisy(4.0), "calme": noisy(1.0)}
        plans, count = scintillement.run(refs, outs, flux, chunk=10)
        self.assertEqual(count, {"ok": 19, "coupe": 1, "fondu": 3, "inegales": False})
        self.assertEqual([(p["debut"], p["fin"], p["paires"], p["exclues"]) for p in plans],
                         [(0, 11, 11, 0), (12, 23, 8, 3)])
        self.assertTrue(all(p["meilleure"] == "calme" for p in plans))
        self.assertEqual(scintillement.verdict(plans, "vive", "calme"), 1.0)
        self.assertEqual(scintillement.verdict(plans, "calme", "vive"), 0.0)
        self.assertIn("100%", scintillement.markdown(plans, ["vive", "calme"], count, 1.0))
        with self.assertRaises(SystemExit):
            scintillement.run(refs, {"vive": outs["vive"][1:], "calme": outs["calme"]}, flux, chunk=10)
        self.assertTrue(scintillement.run(refs, {"vive": outs["vive"][:-1], "calme": outs["calme"]}, flux,
                                          chunk=10)[1]["inegales"])

        with tempfile.TemporaryDirectory() as tmp:
            tool = os.path.join(tmp, "nvof_dump")
            with open(tool, "w", encoding="utf-8") as f:
                f.write(f"#!{sys.executable}\nimport sys\nimport numpy as np\nfor line in sys.stdin:\n"
                        "    w, h, a, b, o = line.rstrip('\\n').split('\\t')\n"
                        "    n = (int(w) + 3) // 4 * ((int(h) + 3) // 4)\n"
                        "    v = np.zeros((2, n, 2), np.int16)\n    v[0, :, 0], v[1, :, 0] = -3 * 32, 3 * 32\n"
                        "    v.tofile(o)\n    print('ok ' + o)\n")
            os.chmod(tool, 0o755)
            pairs = [make() for make in scintillement.flux_nvof(tool)(refs[:4])]
        for k, al in enumerate(pairs):
            ra, rb = al.pair(scintillement.luma(refs[k]), scintillement.luma(refs[k + 1]))
            self.assertLess(float(np.abs(ra - rb)[al.inside].max()), 1.0)
            self.assertGreater(float(al.inside.mean()), 0.9)
        f = np.array([[[0.0, 10.0, 20.0]]], np.float32)  # three blocks of 4 over 10 pixels: centres at 1.5
                                                         # and 5.5
        self.assertTrue(np.allclose(scintillement.scale(f, 10, 1, 4)[0, 0, [1, 2, 5, 6]], [0, 1.25, 8.75, 11.25]))


class TuilesPanoramique(unittest.TestCase):
    def test_camera_reelle_ou_fantome(self):
        """Une texture lisse qui glisse de 0,6 px par image : 0,6 lu à 0,03 près, direction cohérente, translation
        directe égale à la somme. La même texture tenue sous du bruit : rien ne bouge, direction incohérente."""
        rng = np.random.default_rng(2)
        tex = scintillement.box(rng.uniform(0, 255, (96, 128)), 3).astype(np.float64)
        rgb = np.repeat(tex[..., None], 3, 2)
        pan = [tuiles_panoramique.shift(rgb, 0.6 * k, 0.0, "lanczos3") for k in range(8)]
        cam = tuiles_panoramique.camera(pan)
        self.assertAlmostEqual(cam["mediane"][0], 0.6, delta=0.03)
        self.assertAlmostEqual(cam["mediane"][1], 0.0, delta=0.03)
        self.assertGreater(cam["coherence"], 0.95)
        self.assertAlmostEqual(cam["directe"][0], 4.2, delta=0.15)
        still = [rgb + rng.normal(0, 2.0, rgb.shape) for _ in range(8)]
        cam = tuiles_panoramique.camera(still)
        self.assertLess(cam["norme_mediane"], 0.05)

    def test_decalage_entier_exact_et_porte(self):
        """Un réseau qui double chaque pixel commute avec un décalage entier : les reprises décalées de 2δ y sont
        exactes, la reprise sans décalage non."""
        class Double:
            def upscale(self, img):
                return np.repeat(np.repeat(img, 2, axis=1), 2, axis=2)

        rng = np.random.default_rng(3)
        frame = np.repeat(scintillement.box(rng.uniform(0, 255, (160, 160)), 2)[..., None], 3, 2).astype(np.float64)
        rows = tuiles_panoramique.subpixel(Double(), frame, 128, (0.25, 1.0, 2.0))
        by = {(d, what.split(" (")[0]): worst for d, what, worst, _, _ in rows}
        for d in (1.0, 2.0):
            self.assertLess(by[(d, "sortie décalée de 2δ")], 1e-6)
            self.assertGreater(by[(d, "sortie reprise sans décalage")], 1.0)
        self.assertGreater(by[(0.25, "sortie reprise sans décalage")], 1.0)
        self.assertEqual(tuiles_panoramique.gate(frame, frame, 8), (0.0, 0.0, 0.0))


class TuilesControle(unittest.TestCase):
    def test_sortie_composee(self):
        """Un réseau qui double chaque pixel, quatre images de 128 × 64 (grille de 2 × 4 tuiles de 64 × 16) : une
        reprise d'une image identique, puis des tuiles qui couvrent le changement, sont exactes ; des tuiles qui
        le manquent laissent l'écart du changement, au pire bloc comme en moyenne."""
        class Double:
            def upscale(self, img):
                return np.repeat(np.repeat(img, 2, axis=1), 2, axis=2)

        rng = np.random.default_rng(4)
        base = rng.integers(40, 200, (64, 128), dtype=np.uint8)
        changed = base.copy()
        changed[4:12, 70:90] = 20  # in the first two rows of tiles, column 1
        with tempfile.TemporaryDirectory() as folder:
            for k, img in enumerate((base, base, changed, changed)):
                img.tofile(os.path.join(folder, f"{k}.y"))
            with open(os.path.join(folder, "taches.tsv"), "w", encoding="utf-8") as fh:
                fh.write("128\t64\t0.y\t1.y\t0.flux\t0.carte\n")

            def run(masks):
                for k, mask in enumerate(masks, start=1):
                    np.array(mask, np.uint8).tofile(os.path.join(folder, f"{k}.coeur"))
                args = types.SimpleNamespace(dossier=folder, masques=folder, diviseur=1, images=len(masks),
                                             detail=False)
                return tuiles_controle.control(args, Double())

            covered = run([[0] * 8, [1, 1, 1, 1, 0, 0, 0, 0], [0] * 8])
            self.assertEqual([r[1] for r in covered], ["R", "T", "R"])
            self.assertTrue(all(r[3] == 0.0 and r[4] == 0.0 for r in covered))
            missed = run([[0] * 8, [1, 0, 1, 0, 0, 0, 0, 0], [1] * 8])
            self.assertGreater(missed[1][3], 1.0)
            self.assertGreater(missed[1][4], 0.0)
            self.assertEqual(missed[2][1:], ("C", 8, 0.0, 0.0))

    def test_scintillement(self):
        """Le flux du PC (un vecteur de 1 pixel vers la droite) agrandi à la sortie en vaut 2. Sur dix images d'un
        décor qui glisse d'un pixel par image, avec un grain qui change à chaque image : une tuile figée ne tient
        pas la porte, la même suite la tient, une suite qui tremble de plus ne la tient pas."""
        class Double:
            def upscale(self, img):
                return np.repeat(np.repeat(img, 2, axis=1), 2, axis=2)

        rng = np.random.default_rng(7)
        decor = rng.integers(40, 200, (64, 160)).astype(np.float32)
        decor = (decor + np.roll(decor, 1, 1) + np.roll(decor, 1, 0) + np.roll(decor, (1, 1), (0, 1))) / 4
        with tempfile.TemporaryDirectory() as folder:
            vectors = np.zeros((16, 32, 2), np.int16)
            vectors[..., 0] = 32  # S10.5: 1 pixel
            for k in range(10):
                img = decor[:, k:k + 128] + rng.normal(0, 1.0, (64, 128))
                np.clip(np.rint(img), 0, 255).astype(np.uint8).tofile(os.path.join(folder, f"{k}.y"))
                np.concatenate([vectors.ravel(), np.zeros(16 * 32, np.int16)]).tofile(
                    os.path.join(folder, f"{k}.flux"))
                if k > 0:
                    np.array([1] * 7 + [0], np.uint8).tofile(os.path.join(folder, f"{k}.coeur"))
            with open(os.path.join(folder, "taches.tsv"), "w", encoding="utf-8") as fh:
                fh.write("128\t64\t0.y\t1.y\t0.flux\t0.carte\n")
            flow = tuiles_controle.pc_flow(folder, 0, (128, 64), (256, 128))
            self.assertEqual(flow.shape, (2, 128, 256))
            self.assertTrue(np.allclose(flow[0], 2.0) and np.allclose(flow[1], 0.0))
            args = types.SimpleNamespace(dossier=folder, masques=folder, diviseur=1, images=9, detail=False)
            keep = ([], [])
            tuiles_controle.control(args, Double(), keep)
            self.assertEqual(len(keep[0]), 10)
            # Tile 7, never recomputed, stays in place when the background slides: it shakes, the gate sees
            # it.
            text, held = tuiles_controle.flicker(args, *keep)
            self.assertIn("| 1 | 0–9 | 9 |", text)
            self.assertFalse(held)
            self.assertTrue(tuiles_controle.flicker(args, keep[0], keep[0])[1])
            shaky = [y + rng.normal(0, 3.0, y.shape).astype(np.float32) for y in keep[0]]
            self.assertFalse(tuiles_controle.flicker(args, keep[0], shaky)[1])


if __name__ == "__main__":
    unittest.main()
