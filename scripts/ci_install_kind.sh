#!/usr/bin/env bash
set -euo pipefail
[[ "${RUNNER_OS:-}" == Linux && "$(uname -m)" == x86_64 ]]
directory="$(mktemp -d)"
curl --fail --silent --show-error --location --max-time 90 \
  https://github.com/kubernetes-sigs/kind/releases/download/v0.31.0/kind-linux-amd64 \
  -o "$directory/kind"
printf '%s  %s\n' eb244cbafcc157dff60cf68693c14c9a75c4e6e6fedaf9cd71c58117cb93e3fa "$directory/kind" | sha256sum --check
chmod +x "$directory/kind"
printf '%s\n' "$directory" >> "$GITHUB_PATH"
"$directory/kind" version
