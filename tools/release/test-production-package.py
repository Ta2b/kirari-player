#!/usr/bin/env python3
"""Public package: no network dependency and no build of the player."""
from pathlib import Path
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

HERE = Path(__file__).resolve().parent
PUBLIC = {
    "onnx/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
    "onnx/2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
    "onnx/2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
    "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
    "onnx/2x_ArtCNN_C4F32_rgb_fp16.onnx", "onnx/2x_ArtCNN_C4F16_rgb_fp16.onnx",
    "rife/rife_v4.25.onnx", "rife/rife_v4.22_lite.onnx",
    "rife/distil_drba_v2_lite.onnx",
    "rife/gmfss_fortuna_union_pair.onnx", "rife/gmfss_fortuna_union_fusion.onnx",
    "rife/gmfss_animerun_pair.onnx", "rife/gmfss_animerun_fusion.onnx",
    "rife/gmfss_neuflow_pair.onnx", "rife/gmfss_neuflow_fusion.onnx",
    "temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx",
    "temporalfix/temporalfix_s2_v1_op18_fp16.onnx", "temporalfix/temporalfix_s3_v1_op18_fp16.onnx",
    "onnx/ArtCNN-LICENSE.txt", "rife/GMFSS-Fortuna-MIT.txt", "rife/GMFlow-Apache-2.0.txt",
    "rife/IFNet-RIFE-MIT.txt", "rife/NeuFlow_v2-Apache-2.0.txt", "rife/ORIGINES.txt", "rife/vs-gmfss-fortuna-MIT.txt",
    "temporalfix/LICENSE.txt", "LICENCES.txt",
}


class ProductionTests(unittest.TestCase):
    def check(self, kind, path, platform="linux"):
        return subprocess.run([sys.executable, str(HERE / "check-production-package.py"), kind, str(path), platform],
                              capture_output=True, text=True)

    def stage(self, root, platform):
        ext = "so" if platform == "linux" else "dll"
        (root / f"kirari_backend_vulkan.{ext}").write_bytes(b"module")
        (root / f"kirari_backend_cuda.{ext}").write_bytes(b"module CUDA")
        if platform == "windows":
            (root / "spdlog.dll").write_bytes(b"vcpkg")
        for name in PUBLIC:
            path = root / "models" / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"fixture")
        player = ["kirari" if platform == "linux" else "kirari.exe", "kirari-package.txt", "LICENSE",
                  "THIRD_PARTY_NOTICES.md", "luts/Anime.cube"]
        if platform == "linux":
            player += ["fonts/NotoSansCJKjp-Regular.otf"]
            player += [f"licenses/{name}/LICENSE" for name in ("ffmpeg", "libplacebo", "libass", "sdl3")]
            player += ["licenses/theme-icons.txt"]
        else:
            player += [f"licenses/{name}.txt" for name in ("ffmpeg", "libplacebo", "libass", "sdl3", "theme-icons")]
        for name in player:
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"fixture")
        library = self.avcodec(root, platform)
        library.parent.mkdir(exist_ok=True)
        library.write_bytes(b"\0hevc_vulkan\0hevc_nvenc\0av1_nvenc\0h264_nvenc\0")
        self.relist(root)

    @staticmethod
    def avcodec(root, platform):
        return root / ("lib/libavcodec.so.63" if platform == "linux" else "avcodec-63.dll")

    @staticmethod
    def relist(root):
        """kirari-files.txt as package-linux.sh and package-windows.ps1 write it."""
        names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                       if (p.is_file() or p.is_symlink()) and p.name != "kirari-files.txt")
        (root / "kirari-files.txt").write_text("".join(name + "\n" for name in names))

    @staticmethod
    def pack(root, platform):
        if platform == "linux":
            archive = root.with_suffix(".tar.gz")
            with tarfile.open(archive, "w:gz") as dest:
                dest.add(root, arcname=root.name)
        else:
            archive = root.with_suffix(".zip")
            with zipfile.ZipFile(archive, "w") as dest:
                for path in root.rglob("*"):
                    if path.is_file():
                        dest.write(path, path.relative_to(root.parent).as_posix())
        return archive

    def test_production_stage_and_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            for platform, top in [("linux", "kirari-linux-x64"), ("windows", "kirari")]:
                with self.subTest(platform=platform):
                    root = Path(tmp) / top
                    root.mkdir()
                    self.stage(root, platform)
                    result = self.check("--stage", root, platform)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    result = self.check("--archive", self.pack(root, platform), platform)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def mac_app(self, root):
        """Kirari.app as package-macos.sh lays it out."""
        texts = ("ffmpeg/COPYING.LGPLv2.1", "libplacebo/LICENSE", "libass/COPYING", "sdl3/LICENSE.txt", "theme-icons.txt",
                 "mesa/MIT", "vulkan-loader/LICENSE.txt", "LICENSE", "THIRD_PARTY_NOTICES.md")
        names = ["MacOS/kirari", "PlugIns/kirari_backend_vulkan.so", "Info.plist", "_CodeSignature/CodeResources",
                 "Resources/luts/Anime.cube", "Resources/vulkan/icd.d/kosmickrisp_icd.json",
                 "Frameworks/libvulkan.1.dylib", "Frameworks/libvulkan_kosmickrisp.dylib"]
        names += [f"Resources/licenses/{name}" for name in texts] + [f"Resources/models/{name}" for name in PUBLIC]
        for name in names:
            path = root / "Contents" / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"fixture")
        (root / "Contents/Frameworks/libavcodec.63.24.100.dylib").write_bytes(
            b"\0hevc_videotoolbox\0h264_videotoolbox\0libsvtav1\0")

    def test_mac_app(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Kirari.app"
            self.mac_app(root)

            def both():
                return [self.check("--stage", root, "macos"), self.check("--archive", self.pack(root, "macos"), "macos")]
            for result in both():
                self.assertEqual(result.returncode, 0, result.stderr)
            for missing in ("MacOS/kirari", "Frameworks/libvulkan_kosmickrisp.dylib", "Resources/licenses/ffmpeg/COPYING.LGPLv2.1",
                            "Resources/licenses/mesa/MIT", "Resources/models/rife/rife_v4.25.onnx",
                            "PlugIns/kirari_backend_vulkan.so", "Frameworks/libavcodec.63.24.100.dylib"):
                path = root / "Contents" / missing
                content = path.read_bytes()
                path.unlink()
                for result in both():
                    with self.subTest(missing=missing):
                        self.assertEqual(result.returncode, 1, result.stdout)
                        self.assertIn("licenses/" if "licenses" in missing else path.name.split(".")[0], result.stderr)
                path.write_bytes(content)
            for extra in ("PlugIns/kirari_backend_cuda.so", "Resources/models/rife/obsolete.onnx", "Extra/file",
                          "MacOS/._kirari", "Frameworks/libcuda.dylib"):
                path = root / "Contents" / extra
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"unused")
                for result in both():
                    with self.subTest(extra=extra):
                        self.assertEqual(result.returncode, 1, result.stdout)
                path.unlink()
                if extra.startswith("Extra"):
                    path.parent.rmdir()
            (root / "Contents/Frameworks/libavcodec.63.24.100.dylib").write_bytes(b"\0hevc_videotoolbox\0h264_videotoolbox\0")
            for result in both():
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("libavcodec built without libsvtav1", result.stderr)

    def test_refuses_an_ffmpeg_without_nvenc(self):
        with tempfile.TemporaryDirectory() as tmp:
            for platform, top in [("linux", "kirari-linux-x64"), ("windows", "kirari")]:
                with self.subTest(platform=platform):
                    root = Path(tmp) / top
                    root.mkdir()
                    self.stage(root, platform)
                    self.avcodec(root, platform).write_bytes(b"\0hevc_vulkan\0--disable-nvenc\0h264_nvenc\0")
                    for kind, path in [("--stage", root), ("--archive", self.pack(root, platform))]:
                        result = self.check(kind, path, platform)
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertIn("libavcodec built without hevc_nvenc, av1_nvenc", result.stderr)
                    self.avcodec(root, platform).rename(self.avcodec(root, platform).with_name("renamed.bin"))
                    self.relist(root)
                    result = self.check("--stage", root, platform)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("libavcodec missing", result.stderr)

    def test_refuses_extra_and_missing_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.stage(root, "linux")
            for extra in ["models/rife/obsolete.onnx",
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

    def test_requires_player_files_and_an_exact_file_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            for platform in ("linux", "windows"):
                root = Path(tmp) / platform
                root.mkdir()
                self.stage(root, platform)
                self.assertEqual(self.check("--stage", root, platform).returncode, 0)
                needed = ["luts/Anime.cube", "kirari-package.txt", "LICENSE"]
                needed += ["lib/libavcodec.so.63", "fonts/NotoSansCJKjp-Regular.otf"] if platform == "linux" else ["kirari.exe"]
                # The LGPL text of FFmpeg, beside its libraries.
                needed += ["licenses/ffmpeg/LICENSE"] if platform == "linux" else ["licenses/ffmpeg.txt"]
                for name in needed:
                    with self.subTest(platform=platform, missing=name):
                        content = (root / name).read_bytes()
                        (root / name).unlink()
                        self.relist(root)
                        result = self.check("--stage", root, platform)
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertIn(name.split("/")[0], result.stderr)
                        (root / name).write_bytes(content)
                        self.relist(root)
                (root / "kirari-files.txt").unlink()
                result = self.check("--stage", root, platform)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("kirari-files.txt", result.stderr)
                self.relist(root)
                (root / "luts/Extra.cube").write_bytes(b"not listed")
                result = self.check("--stage", root, platform)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("luts/Extra.cube", result.stderr)

    def test_refuses_every_nvidia_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.stage(root, "linux")
            for name in ("libcudnn.so.9", "libcupti.so.13", "libnppc.so.13", "libnvToolsExt.so.1", "libnvvm.so.4",
                         "libnccl.so.2", "libnvdisasm.so.13", "libnvcuvid.so.1", "nvEncodeAPI64.dll", "nvofapi64.dll",
                         "nvapi64.dll"):
                with self.subTest(name=name):
                    path = root / "lib" / name
                    path.write_bytes(b"nvidia")
                    self.relist(root)
                    result = self.check("--stage", root)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(name, result.stderr)
                    path.unlink()
                    self.relist(root)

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

    def test_quick_release_checks_payload_libraries_and_help(self):
        if os.name != "posix":
            self.skipTest("fixture AppImage locale")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            root = work / "kirari-linux-x64"
            root.mkdir()
            self.stage(root, "linux")
            player = root / "kirari"
            # Answers --help only: the quick release starts it, never plays a clip.
            player.write_text('#!/bin/bash\n[ "$1" = --help ] || exit 99\n')
            player.chmod(0o755)
            archive = work / "reader.tar.gz"
            with tarfile.open(archive, "w:gz") as dest:
                dest.add(root, arcname=root.name)
            appimage = work / "reader.AppImage"
            appimage.write_text('#!/bin/bash\n[ "$1" = --appimage-extract ] || exit 99\n'
                                'mkdir -p squashfs-root/usr/lib\ncp -a "$FIXTURE_STAGE" squashfs-root/usr/lib/kirari\n'
                                'cp "$FIXTURE_APPRUN" squashfs-root/AppRun\n')
            appimage.chmod(0o755)
            argv = ["bash", str(HERE / "smoke-linux.sh"), str(archive), str(appimage), "--inventory-only"]
            launcher = work / "AppRun"
            launcher.write_text('#!/bin/bash\nexec "$(dirname "$0")/usr/lib/kirari/kirari" "$@"\n')
            launcher.chmod(0o755)
            env = dict(os.environ, FIXTURE_STAGE=str(root), FIXTURE_APPRUN=str(launcher))
            result = subprocess.run(argv, capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            # A launcher that names a path which is not in the AppImage: nothing opens on a double click.
            launcher.write_text('#!/bin/bash\nexec "$(dirname "$0")/usr/bin/kirari" "$@"\n')
            result = subprocess.run(argv, capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn("AppRun", result.stderr)
            launcher.write_text('#!/bin/bash\nexec "$(dirname "$0")/usr/lib/kirari/kirari" "$@"\n')
            (root / "models/rife/obsolete.onnx").write_bytes(b"unused")
            result = subprocess.run(argv, capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("obsolete.onnx", result.stderr)

    def test_a_snapshot_without_the_clip_is_refused(self):
        bands = [(255, 0, 0), (0, 255, 0), (255, 255, 0), (0, 0, 255), (255, 0, 255), (0, 255, 255)]
        width, height = 192, 108

        def shot(path, color):
            path.write_bytes(b"P6\n%d %d\n255\n" % (width, height) +
                             b"".join(bytes(color(x, y)) for y in range(height) for x in range(width)))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shot.ppm"
            argv = [sys.executable, "-I", str(HERE / "check-test-pattern.py"), str(path)]
            # testsrc2 with a third of each band under its moving shapes.
            shot(path, lambda x, y: (128, 128, 128) if y < height // 3 else bands[x * 6 // width])
            result = subprocess.run([*argv, "640x360"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            # A square clip leaves black bars on the sides.
            side = (width - height) // 2
            shot(path, lambda x, y: bands[(x - side) * 6 // height] if side <= x < side + height else (0, 0, 0))
            result = subprocess.run([*argv, "64x64"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            # The preparation screen, a black video, colours swapped.
            for wrong in (lambda x, y: (0, 160, 255) if y == 100 else (0, 0, 0),
                          lambda x, y: (0, 0, 0),
                          lambda x, y: bands[x * 6 // width][::-1]):
                shot(path, wrong)
                result = subprocess.run([*argv, "640x360"], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("test pattern", result.stderr)

    def test_cuda_module_required_unless_said(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.stage(root, "linux")
            (root / "kirari_backend_cuda.so").unlink()
            self.relist(root)
            result = self.check("--stage", root)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("kirari_backend_cuda.so", result.stderr)
            result = subprocess.run([sys.executable, str(HERE / "check-production-package.py"), "--stage", str(root),
                                     "linux", "--without-cuda"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_fetch_with_and_without_production_gives_the_manifest(self):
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
            plain = work / "plain"
            result = subprocess.run(["bash", str(HERE / "fetch-models.sh"), str(plain), str(work / "cache")],
                                    capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({p.relative_to(plain).as_posix() for p in plain.rglob("*") if p.is_file()}, PUBLIC)


if __name__ == "__main__":
    unittest.main()
