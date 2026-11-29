"""Fabrication locale : le manifeste décrit les octets copiés, aucun fichier hors contrat."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest


TOOL = Path(__file__).with_name("make_prebuilt_bundle.py")
NAME = "kirari-prebuilt-v1-" + "a" * 64 + ".engine"
LOCAL = "aji-v3-" + "b" * 64 + ".engine"
TAG = "v1.2.3"
# Signature du manifeste déterministe avec la clé de test RFC 8032, vérifiée aussi par le lecteur.
SIGNATURE = (
    "73457a99bd9fc944e5ee86b0b62e36148bedf2f6c61218abd26bc1c83163ea49af"
    "61e8512c33f8de5a835574f63cb3890144ebac3c34c7875e70203c3e6d0d09\n"
)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.local = self.root / LOCAL
        self.local.write_bytes(b"engine")
        self.bundle = self.root / "prebuilt"

    def tool(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)

    def create(self, *plans):
        return self.tool("create", "--tag", TAG, "--out", self.bundle, *(plans or (f"{NAME}={self.local}",)))

    def stage(self, destination, tag=TAG):
        return self.tool("stage", "--tag", tag, "--source", self.bundle, "--out", destination)

    def test_create_and_stage(self):
        result = self.create()
        self.assertEqual(result.returncode, 0, result.stderr)
        record = tomllib.loads((self.bundle / "plans.toml").read_text(encoding="utf-8"))
        self.assertEqual(record, {"version": 1, "tag": TAG, "plan": [{
            "name": NAME, "size": 6, "sha256": hashlib.sha256(b"engine").hexdigest(),
        }]})
        self.assertFalse((self.bundle / "plans.toml.sig").exists())
        self.assertEqual((self.bundle / NAME).read_bytes(), b"engine")
        self.assertEqual(self.local.read_bytes(), b"engine")
        destination = self.root / "archive" / "prebuilt"
        destination.parent.mkdir()
        self.assertNotEqual(self.stage(destination).returncode, 0)  # non signé
        (self.bundle / "plans.toml.sig").write_text(SIGNATURE, encoding="ascii")
        (self.bundle / "hors-bundle.bin").write_bytes(b"ne pas livrer")
        self.assertNotEqual(self.stage(destination, "v1.2.4").returncode, 0)
        result = self.stage(destination)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(f.name for f in destination.iterdir()), sorted((NAME, "plans.toml", "plans.toml.sig")))
        self.assertEqual((destination / "plans.toml").read_bytes(), (self.bundle / "plans.toml").read_bytes())
        self.assertEqual((destination / NAME).read_bytes(), b"engine")

    def test_invalid_copy_and_existing_output(self):
        self.assertEqual(self.create().returncode, 0)
        self.assertNotEqual(self.create().returncode, 0)
        (self.bundle / "plans.toml.sig").write_text(SIGNATURE, encoding="ascii")
        (self.bundle / NAME).write_bytes(b"moteur")  # même taille, hachage différent
        destination = self.root / "archive"
        self.assertNotEqual(self.stage(destination).returncode, 0)
        self.assertFalse(destination.exists())

    def test_wrong_name_and_duplicate(self):
        self.assertNotEqual(self.create(f"../{NAME}={self.local}").returncode, 0)
        self.assertNotEqual(self.create(f"{NAME}={self.local}", f"{NAME}={self.local}").returncode, 0)
        self.assertFalse(self.bundle.exists())

    def test_symlink(self):
        real = self.root / "real.engine"
        self.local.rename(real)
        try:
            self.local.symlink_to(real)
        except OSError:
            self.skipTest("liens symboliques indisponibles")
        self.assertNotEqual(self.create().returncode, 0)
        self.assertFalse(self.bundle.exists())


if __name__ == "__main__":
    unittest.main()
