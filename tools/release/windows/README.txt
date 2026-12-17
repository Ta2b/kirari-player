Kirari Player for Windows x64
=============================

Launch
  Double-click kirari.exe, or use "Open with" on a video. The first launch shows the first-launch assistant
  (preferences and starting settings). Vulkan is used for any graphics card; NVIDIA RTX cards use the CUDA module
  shipped in the archive (kirari_backend_cuda.dll), which only needs the driver: no NVIDIA file is in this archive.

Windows asks for confirmation, or refuses to run kirari.exe
  The files of this version are not code-signed yet. Depending on Windows settings:
  - SmartScreen ("Windows protected your PC"): "More info", then "Run anyway".
  - Right-click the downloaded zip, Properties, "Unblock", before extracting it: the extracted files then no longer
    carry the download mark.
  - Smart App Control (Windows Security, App & browser control) set to "On": it blocks any unsigned executable
    without reputation, and cannot be bypassed file by file. It can be set to "Evaluation" or "Off" (recent Windows
    updates allow turning it back on later without reinstalling).
  The archives can be checked without running them: tools/release/verify-download.sh in the repository, outside this
  archive (Ed25519 signature of the release manifest, then the archive's SHA-256), or the release's
  SHA256SUMS-windows.txt.

Uninstall
  Zip: delete the folder, after "kirari.exe --unregister" (removes "Open with" and the default player).
  Installer: "Installed apps", or the uninstaller in the installation folder.
  The player's data stays apart: %APPDATA%\kirari (settings) and %LOCALAPPDATA%\kirari (logs, derived models,
  caches; several GB possible).
