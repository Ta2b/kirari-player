# Verifying a release

Every release carries a signed manifest, `manifest.toml`, and its signature, `manifest.toml.sig`; the prereleases
(`-rc.N`) up to 0.13.2-rc.15 have none and cannot be checked this way. The manifest gives the SHA-256 and the size of each
archive, so a valid signature vouches for the archives too. The player's
updater trusts a manifest only if it carries a valid Ed25519 signature for the public key compiled into the player
(`KIRARI_UPDATE_PUBKEY` in `src/app/CMakeLists.txt`):

```
c09703350d91e8a6ebdb815bf27ec8b662e301c954aed52568da164258d45088
```

## Checking a download

Download `manifest.toml`, `manifest.toml.sig` and the archive from the same release page, then run:

```bash
tools/release/verify-download.sh manifest.toml manifest.toml.sig kirari-linux-x64.tar.gz
```

The script checks the manifest's Ed25519 signature against the public key above (or the backup key
`KIRARI_UPDATE_PUBKEY_BACKUP`, which the player trusts too and which signs a manifest that revokes the active key),
refuses a manifest whose signing key is in its own `revoked_keys`, warns past its `expires` date, then checks the
archive's SHA-256 and size. A revoked key is listed in `tools/release/revoked-keys.txt`, which every later manifest
carries. It only needs `openssl` and `sha256sum` (or `shasum`), and it can be copied on its own.
On Windows, run it from Git Bash (Git for Windows ships `bash` and `openssl`).

## Windows

The Windows installer and executables are not code-signed yet: SmartScreen warns on first launch. The signed
manifest above still covers `kirari-windows-x64.zip` and `kirari-windows-x64-setup.exe`.

## macOS

The Mac files are a beta, signed without an Apple developer account: macOS refuses the first opening, which
**System Settings > Privacy & Security > Open Anyway** allows. The signed manifest covers
`kirari-macos-arm64-beta.dmg` and `kirari-macos-arm64-beta.zip`.

## Installing updates

Nothing is downloaded or installed without the user seeing it. At launch, the player checks for a new version
in the background (General > Application: at every launch by default, daily or weekly), so the first image never
waits for the network; after an attempt without an answer (no network), the next one waits an hour. A restart of
the player does not check again. A version found this way is announced during playback; at the next launch, in
*Ask before installing*, the default, it is offered on a screen: Install now, Skip this version, Remind me later
(the next day), and a What's new link. In *Install automatically*, it is installed without the question, with the
same screen and its progress bar; without network, the video starts all the same, and the version is installed at a
launch after a check that got an answer. *Never* checks nothing. "Install now" in General > Application downloads
it, then "Restart to install" installs it; a download made during a video is unpacked once the video ends, or by
"Restart to install", behind the same progress bar.

*Versions offered* chooses the channel. *Stable*, the default, reads the manifest of GitHub's latest release, always a
final one. *Test* reads the one of the release `test-channel`, which holds nothing else: each publication, prerelease
or final, puts its own there (`tools/release/test-channel.sh`), so a player on this channel gets the prereleases, then
the final version that ends them. Back on *Stable*, a prerelease found or downloaded is forgotten, and the installed
one stays until a newer final version. Both manifests are signed by the same key, and signed again before they expire
(`watch.yml`).

The signed manifest names one file per kind of copy, with its SHA-256 and size: `linux-appimage`, `linux-x64` (the
archive), `windows-x64` (the zip, which also updates a copy installed by the setup) and `windows-setup` (the
installer), `macos-arm64` (the zip) and `macos-dmg`, these last three for a download checked by hand. The player downloads the one
that matches its copy, checks it against the manifest and prepares it, then restarts: on that restart only, the
closing puts it in place (the AppImage is renamed over the old one, the archive's files over the installed ones, and
files the new `kirari-files.txt` no longer lists are set aside), and the new version opens on the same video. The
new player must then answer `--version`; otherwise, or if two of its launches end before a video plays, the
previous files come back and that version is skipped until a newer one. Only a copy marked by its archive
(`kirari-package.txt`), in a folder the user can write, updates itself; a distribution package, a Mac app or a build tree gets no
screen, only a notice during playback.
