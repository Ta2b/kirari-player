#!/usr/bin/env python3
"""Paquets public : aucune dépendance réseau ni construction du lecteur."""
from pathlib import Path
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

HERE = Path(__file__).resolve().parent
TRT_VERSION = next(line.split("=", 1)[1] for line in (HERE / "versions.env").read_text().splitlines()
                   if line.startswith("TENSORRT_LIBS_VERSION="))
PUBLIC = {
    "onnx/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
    "onnx/2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
    "onnx/2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
    "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
    "onnx/2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16-int8-dde763c8202cfeba.onnx", "onnx/2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16-int8-dde763c8202cfeba.toml",
    "onnx/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16-int8-72246eded3aab52f.onnx", "onnx/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16-int8-72246eded3aab52f.toml",
    "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16-int8-b308e93c3dda3c4f.onnx", "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16-int8-b308e93c3dda3c4f.toml",
    "onnx/2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16-int8-7b804d87320f37b7.onnx", "onnx/2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16-int8-7b804d87320f37b7.toml",
    "onnx/2x_ArtCNN_C4F32_rgb_fp16.onnx", "onnx/2x_ArtCNN_C4F16_rgb_fp16.onnx",
    "rife/rife_v4.25.onnx", "rife/rife_v4.22_lite.onnx",
    "rife/distil_drba_v2_lite.onnx", "rife/distil_drba_v2_lite_s05.onnx",
    "rife/gmfss_fortuna_union_pair.onnx", "rife/gmfss_fortuna_union_fusion.onnx", "temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx",
    "temporalfix/temporalfix_s2_v1_op18_fp16.onnx", "temporalfix/temporalfix_s3_v1_op18_fp16.onnx",
    "onnx/ArtCNN-LICENSE.txt", "rife/GMFSS-Fortuna-MIT.txt", "rife/GMFlow-Apache-2.0.txt",
    "rife/IFNet-RIFE-MIT.txt", "rife/ORIGINES.txt", "rife/vs-gmfss-fortuna-MIT.txt",
    "temporalfix/LICENSE.txt", "LICENCES.txt",
}


class ProductionTests(unittest.TestCase):
    def check(self, kind, path, platform="linux"):
        return subprocess.run([sys.executable, str(HERE / "check-production-package.py"), kind, str(path), platform],
                              capture_output=True, text=True)

    def stage(self, root, platform):
        ext = "so" if platform == "linux" else "dll"
        (root / f"kirari_backend_vulkan.{ext}").write_bytes(b"module")
        if platform == "windows":
            (root / "spdlog.dll").write_bytes(b"vcpkg")
        for name in PUBLIC:
            path = root / "models" / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"fixture")

    def test_production_stage_and_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            for platform, top in [("linux", "kirari-linux-x64"), ("windows", "kirari")]:
                with self.subTest(platform=platform):
                    root = Path(tmp) / top
                    root.mkdir()
                    self.stage(root, platform)
                    result = self.check("--stage", root, platform)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    if platform == "linux":
                        archive = root.with_suffix(".tar.gz")
                        with tarfile.open(archive, "w:gz") as dest:
                            dest.add(root, arcname=top)
                    else:
                        archive = root.with_suffix(".zip")
                        with zipfile.ZipFile(archive, "w") as dest:
                            for path in root.rglob("*"):
                                if path.is_file():
                                    dest.write(path, path.relative_to(root.parent).as_posix())
                    result = self.check("--archive", archive, platform)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_refuses_extra_and_missing_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.stage(root, "linux")
            for extra in ["models/rife/rife_v4.26.onnx", "models/rife/rife_v4.25_lite.onnx",
                          "kirari_backend_zml.so", "lib/kirari_backend_triton.so", "kirari_backend_slang.so",
                          "lib/obsolete.onnx", "trtexec", "lib/libzml_cuda.so", "lib/libonnxruntime.so",
                          "lib/libcuda.so.1", "lib/libcublas.so.13", "lib/libnvJitLink.so.13", "lib/libnvidia-ml.so.1"]:
                path = root / extra
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(b"unused")
                result = self.check("--stage", root)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(path.name, result.stderr)
                path.unlink()
            (root / "models" / "temporalfix/temporalfix_s3_v1_op18_fp16.onnx").unlink()
            result = self.check("--stage", root)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("temporalfix_s3", result.stderr)

    def test_windows_zip_refuses_extra_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "kirari"
            root.mkdir()
            self.stage(root, "windows")
            archive = Path(tmp) / "extra.zip"
            with zipfile.ZipFile(archive, "w") as dest:
                for path in root.rglob("*"):
                    if path.is_file():
                        dest.write(path, path.relative_to(root.parent).as_posix())
                dest.writestr("kirari/kirari_backend_slang.dll", b"unused")
            result = self.check("--archive", archive, "windows")
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("kirari_backend_slang.dll", result.stderr)
            for name in ("nvcuda.dll", "nvml.dll", "cublas64_13.dll", "nvJitLink_130_0.dll"):
                with zipfile.ZipFile(archive, "w") as dest:
                    for path in root.rglob("*"):
                        if path.is_file():
                            dest.write(path, path.relative_to(root.parent).as_posix())
                    dest.writestr("kirari/" + name, b"unused")
                result = self.check("--archive", archive, "windows")
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(name, result.stderr)

    def test_windows_shared_spdlog_requires_regular_file_at_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "kirari"
            root.mkdir()
            self.stage(root, "windows")
            (root / "spdlog.dll").unlink()
            (root / "lib").mkdir()
            (root / "lib/spdlog.dll").write_bytes(b"wrong location")
            result = self.check("--stage", root, "windows")
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("spdlog.dll", result.stderr)
            (root / "spdlog.dll").mkdir()
            result = self.check("--stage", root, "windows")
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("spdlog.dll", result.stderr)
            archive = root.with_suffix(".zip")
            with zipfile.ZipFile(archive, "w") as dest:
                for path in root.rglob("*"):
                    if path.is_file():
                        dest.write(path, path.relative_to(root.parent).as_posix())
                dest.writestr("kirari/spdlog.dll/", b"")
            result = self.check("--archive", archive, "windows")
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("spdlog.dll", result.stderr)

    def test_appimage_inventory_only_checks_extracted_payload_without_starting_player(self):
        if os.name != "posix":
            self.skipTest("fixture AppImage locale")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            root = work / "kirari-linux-x64"
            root.mkdir()
            self.stage(root, "linux")
            player = root / "kirari"
            player.write_text("#!/bin/bash\nexit 99\n")
            player.chmod(0o755)
            archive = work / "reader.tar.gz"
            with tarfile.open(archive, "w:gz") as dest:
                dest.add(root, arcname=root.name)
            appimage = work / "reader.AppImage"
            appimage.write_text('#!/bin/bash\n[ "$1" = --appimage-extract ] || exit 99\n'
                                'mkdir -p squashfs-root/usr/lib\ncp -a "$FIXTURE_STAGE" squashfs-root/usr/lib/kirari\n')
            appimage.chmod(0o755)
            argv = ["bash", str(HERE / "smoke-linux.sh"), str(archive), str(appimage), "--inventory-only"]
            env = dict(os.environ, FIXTURE_STAGE=str(root))
            result = subprocess.run(argv, capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            (root / "models/rife/rife_v4.26.onnx").write_bytes(b"unused")
            result = subprocess.run(argv, capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("rife_v4.26.onnx", result.stderr)

    def test_vendor_index_refuses_unlisted_onnx_even_from_vendor_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "engines.lock"
            reference = (HERE / "nvidia-vendor/tensorrt-linux-x64.lock").read_text()
            path.write_text('version = 1\n[[engine]]\nid = "tensorrt"\nplatform = "linux"\n'
                            'url = "https://github.com/o/r/releases/download/v1/m.tar.gz"\n' +
                            f'version = "{TRT_VERSION}"\n' + reference +
                            '\n[[vendor_file]]\nid = "tensorrt"\nplatform = "linux"\n'
                            'url = "https://pypi.nvidia.com/unused.whl"\nname = "rife_v4.26.onnx"\n')
            result = subprocess.run([sys.executable, str(HERE / "check-vendor.py"), "--release-lock", "o/r", str(path)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("inventaire NVIDIA", result.stderr)

    def test_index_refuses_nonproduction_engine_ids_and_platforms(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "engines.lock"
            engine = ('[[engine]]\nid = "{}"\nplatform = "{}"\nurl = "https://github.com/o/r/releases/download/v1/m.tar.gz"\n'
                      + f'version = "{TRT_VERSION}"\n')
            valid = 'version = 1\n' + engine.format("tensorrt", "linux") + (HERE / "nvidia-vendor/tensorrt-linux-x64.lock").read_text()
            for entry in (engine.format("vulkan", "linux"), engine.format("triton", "linux"), engine.format("tensorrt", "macos"),
                          '[[vendor_file]]\nid = "vulkan"\nplatform = "linux"\nurl = "https://pypi.nvidia.com/unused.whl"\nname = "bad"\n',
                          '[[vendor_file]]\nid = "triton"\nplatform = "linux"\nurl = "https://pypi.nvidia.com/unused.whl"\nname = "bad"\n'):
                with self.subTest(entry=entry):
                    path.write_text(valid + "\n" + entry)
                    result = subprocess.run([sys.executable, str(HERE / "check-vendor.py"), "--release-lock", "o/r", str(path)],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stderr)

    def test_fetch_production_keeps_research_pins_out_of_package(self):
        if os.name != "posix":
            self.skipTest("fixture bash locale")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            bin_dir = work / "bin"
            bin_dir.mkdir()
            scripts = {
                "curl": '#!/bin/bash\nwhile [ "$#" -gt 0 ]; do if [ "$1" = -o ]; then printf x > "$2"; exit; fi; shift; done\nexit 1\n',
                "sha256sum": '#!/bin/bash\nwhile read -r line; do :; done\nexit 0\n',
                "7z": '#!/bin/bash\nfor arg in "$@"; do case "$arg" in -o*) dir=${arg#-o};; esac; name=$arg; done\nprintf x > "$dir/$name"\n',
            }
            for name, script in scripts.items():
                path = bin_dir / name
                path.write_text(script)
                path.chmod(0o755)
            env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
            destination = work / "production"
            result = subprocess.run(["bash", str(HERE / "fetch-models.sh"), "--production", str(destination), str(work / "cache")],
                                    capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()}, PUBLIC)
            notices = (destination / "LICENCES.txt").read_text()
            self.assertIn("Copyright (c) 2021 hzwer", notices)
            self.assertIn("Copyright (c) 2025 neko", notices)
            self.assertIn("THE SOFTWARE IS PROVIDED", notices)
            research = work / "research"
            result = subprocess.run(["bash", str(HERE / "fetch-models.sh"), str(research), str(work / "cache")],
                                    capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((research / "rife/rife_v4.26.onnx").exists())
            self.assertTrue((research / "rife/rife_v4.25_lite.onnx").exists())


if __name__ == "__main__":
    unittest.main()
