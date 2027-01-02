# The image of ci.yml's Linux jobs (core, player, fuzz): the Ubuntu packages of tools/release/versions.env, the
# compilers and meson, installed once instead of one "apt-get install" per job. Measured on run 46720185361: the
# "System packages" step took 37 min on clang-tidy and 6 on asan-ubsan, the wait coming from Ubuntu's mirror
# (apt-get install, not update). The image is pulled from ghcr.io in about a minute.
#
# Built by .github/workflows/ci-image.yml, tagged by the fingerprint of its inputs (this file, versions.env,
# requirements/meson.txt and cmake.txt): ci.yml names this tag, and a changed input requires a new image then the
# new tag in ci.yml (tools/ci/image/tag.sh computes it).
# The built dependencies (tools/deps/linux-from-source.sh) stay in actions/cache's cache: their variants (tsan,
# asan, core) make several prefixes of them.
FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive
COPY tools/release/versions.env tools/ci/requirements/meson.txt tools/ci/requirements/cmake.txt /kirari/
# What the runner image provides (gcc-13, git, curl, sudo, pip, a CMake) then the workflow's lists.
RUN . /kirari/versions.env && apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      ca-certificates curl gpg \
 && mkdir -p /etc/apt/keyrings \
 && curl -fsSL https://packages.lunarg.com/lunarg-signing-key-pub.asc > /etc/apt/keyrings/lunarg.asc \
 && echo "deb [signed-by=/etc/apt/keyrings/lunarg.asc] https://packages.lunarg.com/vulkan noble main" > /etc/apt/sources.list.d/lunarg-vulkan-noble.list \
 && apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      git file xz-utils zstd unzip sudo make jq python-is-python3 \
      gcc g++ gcc-13 g++-13 python3 python3-pip python3-venv ccache \
      $APT_BUILD $APT_PLAYER $APT_TESTS clang-20 clang-tidy-20 clang-format-20 libclang-rt-20-dev \
 && rm -rf /var/lib/apt/lists/*
ENV PIP_BREAK_SYSTEM_PACKAGES=1
# Everything by hashes: a package replaced on PyPI stops the image build.
RUN pip install -q --require-hashes -r /kirari/meson.txt -r /kirari/cmake.txt \
 && cmake --version && meson --version && clang-20 --version && g++-13 --version
# The repository is checked out by actions/checkout under another owner than root, which runs the steps: without
# this git refuses the repository ("dubious ownership") and the rules that read git ls-files fail.
RUN git config --system --add safe.directory '*'
# PowerShell, for the trials of the Windows publishing scripts (rules.yml), from Microsoft's repository. The
# package that sets up this repository and its key is checked by its hash (packages-microsoft-prod 1.2-ubuntu24.04):
# apt then checks PowerShell with this key. A wrong hash means a package changed at Microsoft: review it, then
# take its new hash.
RUN curl -fsSL -o /tmp/ms.deb https://packages.microsoft.com/config/ubuntu/24.04/packages-microsoft-prod.deb \
 && echo "c13f01ac7c3001b51a9281d40dde666db5e037e05512840c319832f7852bfec4  /tmp/ms.deb" | sha256sum -c - \
 && dpkg -i /tmp/ms.deb && rm /tmp/ms.deb && apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends powershell && rm -rf /var/lib/apt/lists/* && pwsh -v
