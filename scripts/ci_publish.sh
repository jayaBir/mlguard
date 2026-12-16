#!/usr/bin/env bash
set -euo pipefail

[[ "$GITHUB_REF" == refs/heads/main && "$GITHUB_EVENT_NAME" == workflow_dispatch ]]
[[ "${GITHUB_REPOSITORY,,}" == jayabir/mlguard && "$GITHUB_SHA" =~ ^[0-9a-f]{40}$ ]]
image="mlguard-ci:sha-$GITHUB_SHA"
repository="ghcr.io/${GITHUB_REPOSITORY,,}"
tag="$repository:sha-$GITHUB_SHA"
evidence=.mlguard/ci
tested_id="$(jq -er 'select(.phase == "complete") | .image.id' "$evidence/smoke.json")"
[[ "$(docker image inspect --format '{{.Id}}' "$image")" == "$tested_id" ]]

export DOCKER_CONFIG
DOCKER_CONFIG="$(mktemp -d)"
trap 'docker logout ghcr.io >/dev/null 2>&1 || true; rm -f -- "$DOCKER_CONFIG/config.json"; rmdir "$DOCKER_CONFIG" 2>/dev/null || true' EXIT
printf '%s' "$GHCR_TOKEN" | docker login ghcr.io --username "$GITHUB_ACTOR" --password-stdin
unset GHCR_TOKEN
docker tag "$image" "$tag"
push_output="$(docker push "$tag")"
printf '%s\n' "$push_output"
digest="$(sed -nE 's/.* digest: (sha256:[0-9a-f]{64}) size:.*/\1/p' <<< "$push_output")"
[[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]
remote_digest="$(docker buildx imagetools inspect --format '{{json .Manifest}}' "$tag" | jq -er .digest)"
[[ "$remote_digest" == "$digest" ]]
immutable="$repository@$digest"
docker pull "$immutable"
python scripts/ci_smoke.py --image-only --image "$immutable" --revision "$GITHUB_SHA" --report "$evidence/pulled-image.json"
jq -es '.[0].image == .[1].image' "$evidence/smoke.json" "$evidence/pulled-image.json"
jq -n --arg image "$immutable" --arg tag "$tag" --arg revision "$GITHUB_SHA" --arg id "$tested_id" \
  '{image: $image, tag: $tag, revision: $revision, configuration_id: $id}' > "$evidence/registry.json"
printf 'image=%s\nconfiguration_id=%s\n' "$immutable" "$tested_id" >> "$GITHUB_OUTPUT"
