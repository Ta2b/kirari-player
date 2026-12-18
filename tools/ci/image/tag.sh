#!/usr/bin/env bash
# The CI image's tag: the first 12 characters of the fingerprint of its inputs. ci.yml and ci-image.yml name
# it; check-ci-image.sh checks that they follow these files.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cat tools/ci/image/Dockerfile tools/release/versions.env tools/ci/requirements/meson.txt tools/ci/requirements/cmake.txt |
  sha256sum | cut -c1-12
