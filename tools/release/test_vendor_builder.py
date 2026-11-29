#!/usr/bin/env python3
"""Contrats de publication, sans réseau ni constructeur NVIDIA."""
import contextlib
import hashlib
import io
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
from unittest.mock import patch
import zipfile


HERE = Path(__file__).resolve().parent
URL = "https://example.invalid/large.zip"
LINUX_LOCK = '''[[vendor_file]]
id = "tensorrt"
platform = "linux"
url = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/libnvinfer-bin_11.3.0.99-1+cuda13.4_amd64.deb"
name = "trtexec"
data_offset = 0
packed_size = 805470
size = 2446792
method = "deb-trtexec"
sha256 = "d49f72d015be669c1ba584a3ed3bd02b245414f8b13073841c3d625daab56ac2"
archive_sha256 = "7e8ca0e614318edeeda5ac511f0084081fbfed566b5883c2eeaf83d60a41b05f"
'''
WINDOWS_LOCK = '''[[vendor_file]]
id = "tensorrt"
platform = "windows"
url = "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/11.3.0/zip/TensorRT-Enterprise-11.3.0.99-Windows-amd64-cuda-13.4-Release-external.zip"
name = "trtexec.exe"
data_offset = 1174183655
packed_size = 436628
size = 956528
method = "deflate"
sha256 = "d32899c4a9fcd254e626092a34ab83631222c1d7904bb61da6a1801feef62139"
'''


class Response:
    def __init__(self, status, headers, body=b""):
        self.status = status
        self.headers = headers
        self.body = io.BytesIO(body)
        self.reads = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        self.reads.append(size)
        return self.body.read(size)


class RangeTests(unittest.TestCase):
    def run_index(self, bad=None):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("pkg/trtexec.exe", b"vendor builder")
        data = stream.getvalue()
        requests = []

        def fetch(req, **kwargs):
            if req.get_method() == "HEAD":
                return Response(200, {"Content-Length": str(2_000_000_000 if bad else len(data))})
            first, last = map(int, req.headers["Range"].removeprefix("bytes=").split("-"))
            total = 2_000_000_000 if bad else len(data)
            headers = {"Content-Range": f"bytes {first}-{last}/{total}", "Content-Length": str(last-first+1)}
            status = 206
            if bad == "status":
                status = 200
            elif bad == "range":
                headers["Content-Range"] = f"bytes {first-1}-{last}/{total}"
            elif bad == "length":
                headers["Content-Length"] = "2000000000"
            response = Response(status, headers, data[first:last+1])
            requests.append(response)
            return response

        argv = [str(HERE / "vendor-index.py"), "--engine", "tensorrt", "--platform", "windows",
                "--url", URL, "--include", r"^trtexec\.exe$"]
        out = io.StringIO()
        with patch.object(sys, "argv", argv), patch("urllib.request.urlopen", side_effect=fetch), contextlib.redirect_stdout(out):
            if bad:
                with self.assertRaises((ValueError, OSError, SystemExit)):
                    runpy.run_path(argv[0], run_name="__main__")
            else:
                runpy.run_path(argv[0], run_name="__main__")
        return requests, out.getvalue()

    def test_range_exact(self):
        requests, out = self.run_index()
        self.assertIn('name = "trtexec.exe"', out)
        self.assertTrue(requests)
        self.assertTrue(all(0 <= n <= 8 * 1024 * 1024 + 1 for r in requests for n in r.reads))

    def test_reject_ignored_range_before_body(self):
        requests, _ = self.run_index("status")
        self.assertTrue(requests)
        self.assertFalse(any(r.reads for r in requests))

    def test_reject_wrong_content_range_before_body(self):
        requests, _ = self.run_index("range")
        self.assertFalse(any(r.reads for r in requests))

    def test_reject_wrong_length_before_body(self):
        requests, _ = self.run_index("length")
        self.assertFalse(any(r.reads for r in requests))


class ArchiveTests(unittest.TestCase):
    def check(self, members, lock):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            archive, vendor = directory / "engine.tar.gz", directory / "vendor.lock"
            with tarfile.open(archive, "w:gz") as tar:
                for member in members:
                    name, data = member if isinstance(member, tuple) else (member, b"fake")
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            if lock is not None:
                vendor.write_text(lock)
            return subprocess.run(["bash", str(HERE / "check-engine-archive.sh"), str(archive), str(vendor)],
                                  capture_output=True, text=True)

    def test_linux_module_only_with_exact_lock(self):
        result = self.check(["kirari_backend_tensorrt.so"], LINUX_LOCK)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_windows_module_only_with_exact_lock(self):
        result = self.check(["kirari_backend_tensorrt.dll"], WINDOWS_LOCK)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_refuses_vendor_builder(self):
        for module, builder, lock in [("kirari_backend_tensorrt.so", "trtexec", LINUX_LOCK),
                                      ("kirari_backend_tensorrt.dll", "trtexec.exe", WINDOWS_LOCK)]:
            with self.subTest(builder=builder):
                result = self.check([module, builder], lock)
                self.assertEqual(result.returncode, 1, result.stderr)

    def test_refuses_missing_builder_lock(self):
        for lock in [None, "version = 1\n", LINUX_LOCK.replace("packed_size = 805470", "packed_size = 5"),
                     LINUX_LOCK + LINUX_LOCK]:
            with self.subTest(lock=lock):
                result = self.check(["kirari_backend_tensorrt.so"], lock)
                self.assertEqual(result.returncode, 1, result.stderr)

    def test_accepts_optional_prebuilt_manifest(self):
        name = "kirari-prebuilt-v1-" + "a" * 64 + ".engine"
        plan = b"fixture plan"
        manifest = (f'version = 1\ntag = "v1.0.0"\n[[plan]]\nname = "{name}"\nsize = {len(plan)}\n'
                    f'sha256 = "{hashlib.sha256(plan).hexdigest()}"\n').encode()
        members = ["kirari_backend_tensorrt.so", ("prebuilt/plans.toml", manifest),
                   ("prebuilt/plans.toml.sig", b"a" * 128), (f"prebuilt/{name}", plan)]
        self.assertEqual(self.check(members, LINUX_LOCK).returncode, 0)
        self.assertEqual(self.check(members + ["prebuilt/trtexec"], LINUX_LOCK).returncode, 1)


class WatchTests(unittest.TestCase):
    def test_builder_checked_separately_from_library(self):
        watcher = runpy.run_path(str(HERE / "check-vendor.py"))
        for lock in (LINUX_LOCK, WINDOWS_LOCK):
            builder = tomllib.loads(lock)["vendor_file"][0]
            payload = b"a"
            library = dict(id="tensorrt", platform=builder["platform"], url="https://example.invalid/w.whl",
                           name="library", data_offset=7, packed_size=1, size=1, method="stored",
                           sha256=hashlib.sha256(payload).hexdigest())
            visits = []

            def read_range(url, first, last):
                visits.append((url, first, last))
                # La roue est saine, mais le constructeur épinglé est délibérément différent.
                return payload if url == library["url"] else b""

            problems = watcher["check_index"]("test", [library, builder], read_range, lambda _: 200)
            self.assertIn((library["url"], 7, 7), visits)
            self.assertIn((builder["url"], builder["data_offset"], builder["data_offset"] + builder["packed_size"] - 1), visits)
            self.assertEqual(len(problems), 1)
            self.assertIn(builder["name"], problems[0])


if __name__ == "__main__":
    unittest.main()
