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
