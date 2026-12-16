#!/usr/bin/env bash
set -euo pipefail

terraform_image='hashicorp/terraform@sha256:6bbb82d575aa7bd4f0a2c6e3a0838ab9590426c08a71d7a2783643f01004d356'
prometheus_image='prom/prometheus:v3.13.5@sha256:aafa9d694e6a883c02db516d9f6e5b84e14195f49a2a6456a4cca815edda72b9'
terraform() {
  docker run --rm --mount "type=bind,src=$PWD/infra/terraform,dst=/infra,readonly" \
    -e TF_DATA_DIR=/tmp/mlguard-tf -e TF_IN_AUTOMATION=1 "$terraform_image" "$@"
}
terraform version
terraform fmt -check -recursive /infra
# Init and validate share the same disposable container and provider installation.
docker run --rm --mount "type=bind,src=$PWD/infra/terraform,dst=/infra,readonly" \
  -e TF_DATA_DIR=/tmp/mlguard-tf -e TF_IN_AUTOMATION=1 -w /infra/environments/local \
  --entrypoint /bin/sh "$terraform_image" -ec '
    terraform init -backend=false -input=false -lockfile=readonly -no-color
    terraform validate -no-color
  '
git ls-files --error-unmatch infra/terraform/environments/local/.terraform.lock.hcl
git diff --exit-code HEAD -- infra/terraform/environments/local/.terraform.lock.hcl

python scripts/ci_manifests.py
python -m pytest -q -ra tests/test_monitoring_config.py

promtool() {
  docker run --rm --network none --entrypoint /bin/promtool -w /rules \
    --mount "type=bind,src=$PWD/monitoring/prometheus,dst=/rules,readonly" \
    "$prometheus_image" "$@"
}
promtool check config prometheus.yml kubernetes.yml
promtool check rules recording_rules.yml alert_rules.yml
promtool test rules rules_test.yml
