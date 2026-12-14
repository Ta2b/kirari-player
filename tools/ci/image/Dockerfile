# L'image des tâches Linux de ci.yml (cœur, lecteur, fuzz) : les paquets Ubuntu de tools/release/versions.env, les
# compilateurs et meson, posés une fois au lieu d'un « apt-get install » par tâche. Mesure du 1er décembre 2026,
# lancement 46720185361 : l'étape « Paquets système » prenait 37 min sur clang-tidy et 6 sur asan-ubsan, l'attente
# venant du miroir d'Ubuntu (apt-get install, pas update). L'image se tire de ghcr.io en une minute environ.
#
# Construite par .github/workflows/ci-image.yml, étiquetée par l'empreinte de ses entrées (ce fichier,
# versions.env, requirements/meson.txt et cmake.txt) : ci.yml nomme cette étiquette, et un changement d'entrée demande une
# nouvelle image puis la nouvelle étiquette dans ci.yml (tools/ci/image/tag.sh la calcule).
# Les dépendances construites (tools/deps/linux-from-source.sh) restent dans le cache d'actions/cache : leurs
# variantes (tsan, asan, cœur) en font plusieurs préfixes.
FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive
COPY tools/release/versions.env tools/ci/requirements/meson.txt tools/ci/requirements/cmake.txt /kirari/
# Ce que l'image du runner fournit (gcc-13, git, curl, sudo, pip, CMake 3.31) puis les listes du workflow.
RUN . /kirari/versions.env && apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      ca-certificates curl gpg git file xz-utils zstd unzip sudo make jq python-is-python3 \
      gcc g++ gcc-13 g++-13 python3 python3-pip python3-venv ccache \
      $APT_BUILD $APT_PLAYER $APT_TESTS clang-20 clang-tidy-20 clang-format-20 libclang-rt-20-dev \
 && rm -rf /var/lib/apt/lists/*
ENV PIP_BREAK_SYSTEM_PACKAGES=1
# Tout par empreintes : un paquet remplacé sur PyPI arrête la construction de l'image.
RUN pip install -q --require-hashes -r /kirari/meson.txt -r /kirari/cmake.txt \
 && cmake --version && meson --version && clang-20 --version && g++-13 --version
# Le dépôt est extrait par actions/checkout sous un autre propriétaire que root, qui lance les étapes : sans cela git
# refuse le dépôt (« dubious ownership ») et les règles qui lisent git ls-files échouent.
RUN git config --system --add safe.directory '*'
# PowerShell, pour les essais des scripts de publication de Windows (rules.yml), par le dépôt de Microsoft. Le
# paquet qui pose ce dépôt et sa clé est vérifié par son empreinte (packages-microsoft-prod 1.2-ubuntu24.04) :
# apt vérifie ensuite PowerShell par cette clé. Une empreinte fausse veut dire un paquet changé chez Microsoft :
# le relire, puis reprendre son empreinte.
RUN curl -fsSL -o /tmp/ms.deb https://packages.microsoft.com/config/ubuntu/24.04/packages-microsoft-prod.deb \
 && echo "c13f01ac7c3001b51a9281d40dde666db5e037e05512840c319832f7852bfec4  /tmp/ms.deb" | sha256sum -c - \
 && dpkg -i /tmp/ms.deb && rm /tmp/ms.deb && apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends powershell && rm -rf /var/lib/apt/lists/* && pwsh -v
