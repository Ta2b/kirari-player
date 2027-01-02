#!/usr/bin/env bash
# Ubuntu packages of a CI job: "apt-get update" then "apt-get install", each timed in the log.
#
#   tools/ci/apt-install.sh [apt-get install options] <package>…
#
# The repositories the runner image adds (Microsoft, Azure CLI, etc.) serve no job: they are removed before
# the index update, which then only waits for Ubuntu. The "System packages" step once went from under a minute
# to 4, 12 then 35 minutes; the two separate times say which of the two is waiting. KIRARI_APT_ARCHIVES (a
# folder): the .deb files are kept there, so that actions/cache restores them on the next run; the wait came
# from the download (run 46803487430: 18 min without a byte in the log, 4 s of unpacking).
set -euo pipefail

sudo find /etc/apt/sources.list.d -type f ! -name 'ubuntu.sources' -print -delete
# Official LunarG Vulkan SDK repository for Ubuntu 24.04 (Noble): newer shaderc/glslc (2025.2+),
# glslang-tools (15.x), spirv-tools, and libvulkan-dev (1.4.x) than Ubuntu's frozen 2023.8 packages.
sudo mkdir -p /etc/apt/keyrings
curl -fsSL https://packages.lunarg.com/lunarg-signing-key-pub.asc | sudo tee /etc/apt/keyrings/lunarg.asc >/dev/null
echo "deb [signed-by=/etc/apt/keyrings/lunarg.asc] https://packages.lunarg.com/vulkan noble main" | sudo tee /etc/apt/sources.list.d/lunarg-vulkan-noble.list >/dev/null
retries=(-o Acquire::Retries=3 -o Acquire::http::Timeout=30)
if [[ -n "${KIRARI_APT_ARCHIVES:-}" ]]; then
  mkdir -p "$KIRARI_APT_ARCHIVES/partial"
  retries+=(-o "Dir::Cache::Archives=$KIRARI_APT_ARCHIVES")
fi
start=$SECONDS
sudo apt-get "${retries[@]}" update -qq
echo "apt-get update: $((SECONDS - start)) s"
start=$SECONDS
sudo apt-get "${retries[@]}" install -y -qq "$@"
echo "apt-get install: $((SECONDS - start)) s"
