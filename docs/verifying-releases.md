# Verifying a release

Every release carries a signed manifest, `manifest.toml`, and its signature, `manifest.toml.sig`. The manifest
gives the SHA-256 and the size of each archive, so a valid signature vouches for the archives too. The player's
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
archive's SHA-256 and size. It only needs `openssl` and `sha256sum` (or `shasum`), and it can be copied on its own.
On Windows, run it from Git Bash (Git for Windows ships `bash` and `openssl`).

## Windows

The Windows installer and executables are not code-signed yet: SmartScreen warns on first launch. The signed
manifest above still covers `kirari-windows-x64.zip` and `kirari-windows-x64-setup.exe`.

## Installing updates

Nothing is downloaded or installed without the user seeing it. At launch, the player checks for a new version
(General > Application: at every launch by default, daily or weekly). The manifest and its signature come in one
request (about 0.5 s); the check's screen, with Skip, only appears if the check lasts more than 1.5 s, and the check
gives up after 5 s, so an episode opened by a double click is not held back. A restart of the player does not check
again. In *Ask before installing*, the default, a newer version is offered on a screen: Install now, Skip this version,
Remind me later (the next day), and a What's new link. In *Install automatically*, it is installed without the
question, with the same screen and its progress bar. *Never* checks nothing. During the session, a version found
later is only announced; "Install now" in General > Application downloads it, then "Restart to install" installs it.

The signed manifest names one file per kind of copy, with its SHA-256 and size: `linux-appimage`, `linux-x64` (the
archive) and `windows-x64` (the zip, which also updates a copy installed by the setup). The player downloads the one
that matches its copy, checks it against the manifest and prepares it, then restarts: on that restart only, the
closing puts it in place (the AppImage is renamed over the old one, the archive's files over the installed ones, and
files the new `kirari-files.txt` no longer lists are set aside), and the new version opens on the same video. The
new player must then answer `--version`; otherwise, or if two of its launches end before a video plays, the
previous files come back and that version is skipped until a newer one. Only a copy marked by its archive
(`kirari-package.txt`), in a folder the user can write, updates itself; a distribution package or a build tree gets no
screen, only a notice during playback.
