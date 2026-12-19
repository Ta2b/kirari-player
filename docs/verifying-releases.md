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

The script checks the manifest's Ed25519 signature against the public key above, then the archive's SHA-256 and
size. It only needs `openssl` and `sha256sum` (or `shasum`), and it can be copied on its own.

## Windows

The Windows installer and executables are not code-signed yet: SmartScreen warns on first launch. The signed
manifest above still covers `kirari-windows-x64.zip` and `kirari-windows-x64-setup.exe`.

## Automatic installation

In *Install automatically* (General > Application, the default), the player installs new versions itself. The
signed manifest names one file per kind of copy, with its SHA-256 and size: `linux-appimage`, `linux-x64` (the
archive) and `windows-x64` (the zip, which also updates a copy installed by the setup). The player downloads the one
that matches its copy, checks it against the manifest, prepares it once no video plays, and puts it in place when it
closes: the AppImage is renamed over the old one, the archive's files over the installed ones, and files the new
`kirari-files.txt` no longer lists are set aside. The new player must then answer `--version`; otherwise, or if it
does not close cleanly within two launches, the previous files come back and that version is skipped until a newer
one. Only a copy marked by its archive (`kirari-package.txt`), in a folder the user can write, updates itself; a
distribution package or a build tree only announces the new version.
