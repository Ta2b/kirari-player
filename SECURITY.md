# Security

## Reporting a vulnerability

Through [GitHub's private reporting](https://github.com/Ta2b/kirari-player/security/advisories/new), never in a
public issue. English or French are both fine. Describe the version (General menu, Application page), the system,
and how to reproduce.

We aim to answer within 7 days, and to provide a fix or a workaround within 30 days for a confirmed vulnerability,
then to publish the advisory with the fix.

## What matters most

- the automatic update: signed manifest (Ed25519), download, installation, rollback;
- reading untrusted files: containers and streams (FFmpeg), subtitles (libass, SRT), `.cube` LUTs, ONNX models,
  settings files;
- libraries loaded at run time (engines, drivers).

## Supported versions

Only the latest published version receives fixes.
