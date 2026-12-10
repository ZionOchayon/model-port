#!/usr/bin/env bash
# Canary failure drill: a version that passed the gate fails half its live requests during the canary; it must be
# rolled back and rejected while the champion keeps serving.
# Usage: bench/drills/canary_failure.sh [MODEL]   (needs make up, make ui and a served champion;
# checked by verify.py --checks V-10)
set -euo pipefail
MODEL=${1:-covertype-classifier}
SRC=examples/models/covertype-classifier
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
status() { uv run modelport --json status "$MODEL" | python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

before=$(status 'd["aliases"]["champion"]')
[[ $before != None ]] || { echo "drill: $MODEL has no champion"; exit 1; }
# the new version is the champion's own model files (same predictions), so it passes the gate at the example's
# own limits; auto_deploy is off because the drill starts the faulty canary itself
sed -e "s/^serving:$/serving:\n  auto_deploy: false/" "$SRC/model.yaml" > "$work/model.yaml"
grep -q "^  auto_deploy: false$" "$work/model.yaml"
version=$(uv run python scripts/ops.py clone-champion "$MODEL" --spec "$work/model.yaml")
uv run python scripts/ops.py trigger evaluate_and_promote "evaluate__${MODEL}__v${version}" --wait --timeout 1800 \
  --conf "{\"model\": \"$MODEL\", \"version\": \"$version\"}"
gate=$(status 'd["newest"]["gate"]["result"]')
[[ $gate == passed ]] || { echo "drill: v$version did not pass the gate ($gate)"; exit 1; }

run_id="drill__${MODEL}__v${version}"
uv run python scripts/ops.py trigger deploy_candidate "$run_id" --wait --timeout 1800 \
  --conf "{\"model\": \"$MODEL\", \"version\": \"$version\", \"observation_minutes\": 3, \"fault_error_rate\": 0.5}"

mkdir -p .data
printf '{"model": "%s", "version": "%s", "champion_before": "%s", "run_id": "%s"}\n' \
  "$MODEL" "$version" "$before" "$run_id" > .data/drill-canary-failure.json
cat .data/drill-canary-failure.json
uv run modelport status "$MODEL"
