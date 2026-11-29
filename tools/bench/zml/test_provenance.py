"""Le banc qualifie le programme réellement exécuté quand le cache mélange plusieurs variantes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from modeles import modules_sdk_actifs


class Provenance(unittest.TestCase):
    def test_les_deux_modules_de_temporalfix(self):
        model = Path("temporalfix_s2.onnx")
        noms = [model.stem + "-" + role for role in ("encoder", "window")]
        with TemporaryDirectory() as dossier:
            cache = Path(dossier)
            modules = [cache / f"{n}-0000000000000001.mlir" for n in noms]
            for f in modules:
                f.write_text("module @kirari_temporal {\n  %0 = stablehlo.add %arg0, %arg0 : tensor<f16>\n}")
            journal = "\n".join(f"[app] [info] moteur Temporal stabilization {f.name}" for f in modules)
            interop = [(n, "25", "25") for n in noms]
            self.assertEqual([path for path, _ in modules_sdk_actifs(journal, cache, model, interop)], modules)

    def test_source_region_mhlo(self):
        model = Path("span_balanced.onnx")
        with TemporaryDirectory() as dossier:
            cache = Path(dossier)
            module = cache / "span_balanced-0000000000000001.mlir"
            journal = "[app] [info] moteur agrandissement " + module.name
            interop = [(model.stem, "10", "10")]
            prefix = '// kirari-span-portable-v1 0123456789abcdef\n#loc = loc("porte")\n'
            for family in ("balanced_gate8", "performance_gate5"):
                module.write_text(prefix + f"module @kirari_span_{family} {{\n"
                                  '    %0 = "mhlo.fusion"() ({\n'
                                  '      %1 = stablehlo.add %arg0, %arg1 : tensor<f16>\n')
                self.assertEqual(modules_sdk_actifs(journal, cache, model, interop)[0][0], module)
            with module.open("a") as stream:
                stream.write('    %2 = "mhlo.custom_call"() <{call_target_name = "appel_externe"}>\n')
            with self.assertRaisesRegex(ValueError, "appel_externe"):
                modules_sdk_actifs(journal, cache, model, interop)

    def test_le_module_du_journal_decide(self):
        model = Path("rife_v4.25.onnx")
        reseau = "rife_v4.25-mouvement-t2-8b30b93ef8ab0b3c"
        interop = [(reseau, "98", "98")]
        prefix = "module @kirari_motion {\nfunc.func @main(%x: tensor<f16>) -> tensor<f16> {\n"
        suffix = "\n  return %0 : tensor<f16>\n}\n}\n"
        with TemporaryDirectory() as dossier:
            cache = Path(dossier)
            bon = cache / f"{reseau}-0000000000000001.mlir"
            ancien = cache / f"{reseau}-0000000000000002.mlir"
            bon.write_text(prefix + "  %0 = stablehlo.add %x, %x : tensor<f16>" + suffix)
            ancien.write_text(prefix + '  %0 = "stablehlo.custom_call"(%x) '
                              '<{call_target_name = "kirari.span64.vertical.v1"}> : (tensor<f16>) -> tensor<f16>' + suffix)
            journal = "[app] [info] moteur RIFE "
            modules = modules_sdk_actifs(journal + bon.name, cache, model, interop)
            self.assertEqual([path for path, _ in modules], [bon])
            with self.assertRaisesRegex(ValueError, "kirari.span64.vertical.v1"):
                modules_sdk_actifs(journal + ancien.name, cache, model, interop)
            with self.assertRaisesRegex(ValueError, "aucun module chargé"):
                modules_sdk_actifs("", cache, model, interop)


if __name__ == "__main__":
    unittest.main()
