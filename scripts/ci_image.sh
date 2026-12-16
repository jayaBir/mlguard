#!/usr/bin/env bash
set -euo pipefail

[[ "$GITHUB_SHA" =~ ^[0-9a-f]{40}$ ]]
[[ "$(git rev-parse HEAD)" == "$GITHUB_SHA" ]]
image="mlguard-ci:sha-$GITHUB_SHA"
python -m pip install -e '.[serving,serving-test]' -c constraints-serving.txt
python scripts/build_images.py --revision "$GITHUB_SHA" --image "$image"
python scripts/ci_smoke.py --image "$image" --revision "$GITHUB_SHA" --report .mlguard/ci/smoke.json
