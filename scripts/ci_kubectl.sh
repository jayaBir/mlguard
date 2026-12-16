#!/usr/bin/env bash
set -euo pipefail

case "${RUNNER_OS:-Linux}" in
  Linux) platform=linux; executable=kubectl ;;
  Windows) platform=windows; executable=kubectl.exe ;;
  *) echo "Unsupported kubectl runner" >&2; exit 1 ;;
esac
directory="$(mktemp -d)"
url="https://dl.k8s.io/release/v1.34.1/bin/$platform/amd64"
curl --fail --silent --show-error --location --max-time 90 "$url/$executable" -o "$directory/$executable"
checksum="$(curl --fail --silent --show-error --location --max-time 30 "$url/$executable.sha256" | tr -d '\r\n')"
[[ "$checksum" =~ ^[0-9a-f]{64}$ ]]
printf '%s  %s\n' "$checksum" "$directory/$executable" | sha256sum --check
chmod +x "$directory/$executable"
if [[ "$platform" == windows ]]; then
  cygpath -w "$directory" >> "$GITHUB_PATH"
else
  printf '%s\n' "$directory" >> "$GITHUB_PATH"
fi
"$directory/$executable" version --client
