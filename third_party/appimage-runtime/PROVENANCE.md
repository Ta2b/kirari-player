# Licences of the AppImage runtime

- What: the licence texts of the executable at the head of `kirari-linux-x86_64.AppImage`
  (`APPIMAGE_RUNTIME_URL` and its SHA-256 in `tools/release/versions.env`) and of the libraries it links
  statically. `tools/release/appimage.sh` ships them in `licenses/appimage-runtime/`. Listed in
  `THIRD_PARTY_NOTICES.md`.
- Source: https://github.com/AppImage/type2-runtime at commit `fedfad5`, which the runtime prints with
  `--appimage-version`. Its build scripts there build libfuse 3.15.0 and squashfuse 0.5.2 from their releases and
  take the others from Alpine 3.21: zstd 1.5.6 and zlib 1.3.2, which the executable names, musl 1.2.5 and
  mimalloc 2.1.7, the versions of that branch.
- With another runtime, read its build scripts again and replace the texts that changed.
- No text is modified; `libfuse.txt` and `libfuse-LGPL2.txt` are its `LICENSE` and `LGPL2.txt`.
- SHA-256:
  - `libfuse-LGPL2.txt`: `dc626520dcd53a22f727af3ee42c770e56c97a64fe3adb063799d8ab032fe551`
  - `libfuse.txt`: `b8832d9caaa075bbbd2aef24efa09f8b7ab66a832812d88c602da0c7b4397fad`
  - `mimalloc.txt`: `19c99805e7a44a34b297a75d1edea9985e300066dfc024d5c99d4236d4573b5d`
  - `musl.txt`: `f9bc4423732350eb0b3f7ed7e91d530298476f8fec0c6c427a1c04ade22655af`
  - `squashfuse.txt`: `9e909cc8a8ba27b1a649c964cf9eda37de911f3138c2b64e6d2f01703904ac13`
  - `type2-runtime.txt`: `aa154fc9070614bbe7921f89db11efd1dba7a1f3a41685958110e2230f9c0ca1`
  - `zlib.txt`: `e32ff4e00d9d94930537635291da39e7e612703334bf6fde8c7f1686fe8a45a2`
  - `zstd.txt`: `7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8`
