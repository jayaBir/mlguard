#!/usr/bin/env bash
set -euo pipefail

[[ "$GITHUB_REF" == refs/heads/main && "$GITHUB_EVENT_NAME" == workflow_dispatch ]]
[[ "${GITHUB_REPOSITORY,,}" == jayabir/mlguard && "$GITHUB_SHA" =~ ^[0-9a-f]{40}$ ]]
[[ "$(git rev-parse HEAD)" == "$GITHUB_SHA" ]]
[[ "$DELIVERED_IMAGE" =~ ^ghcr\.io/jayabir/mlguard@sha256:[0-9a-f]{64}$ ]]
[[ "$DELIVERED_CONFIGURATION_ID" =~ ^sha256:[0-9a-f]{64}$ ]]

export DOCKER_CONFIG
DOCKER_CONFIG="$(mktemp -d)"
trap 'docker logout ghcr.io >/dev/null 2>&1 || true; rm -f -- "$DOCKER_CONFIG/config.json"; rmdir "$DOCKER_CONFIG" 2>/dev/null || true' EXIT
printf '%s' "$STAGING_REGISTRY_TOKEN" | docker login ghcr.io --username "$GITHUB_ACTOR" --password-stdin
docker pull "$DELIVERED_IMAGE"
docker logout ghcr.io

mkdir -p .mlguard/ci
jq -n --arg image "$DELIVERED_IMAGE" --arg revision "$GITHUB_SHA" --arg id "$DELIVERED_CONFIGURATION_ID" \
  '{image: $image, revision: $revision, configuration_id: $id}' > .mlguard/ci/registry-input.json
python scripts/ci_kind.py --image "$DELIVERED_IMAGE" --revision "$GITHUB_SHA" \
  --delivery-evidence .mlguard/ci/registry-input.json --report .mlguard/ci/staging.json
