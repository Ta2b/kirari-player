# wayland-protocols, two protocol descriptions

- Source: https://gitlab.freedesktop.org/wayland/wayland-protocols: `stable/presentation-time/presentation-time.xml`
  from release 1.38, `staging/xdg-activation/xdg-activation-v1.xml` from release 1.45.
- License: MIT, the text in each file. Listed in `THIRD_PARTY_NOTICES.md`.
- Use: wayland-scanner generates the client code at build time (`--present=wayland`, the window raised for a file
  received from another launch). No file is modified.
- SHA-256:
  - `presentation-time.xml`: `dffac93bcb2bb1d8c385e72b8a8c2c0d4d79a336866322f3ba886dce2b27b1e2`
  - `xdg-activation-v1.xml`: `d8418be2d5738d50aff788bef1c7574f33f26659aa045447ff2ef9b78c58fe01`
