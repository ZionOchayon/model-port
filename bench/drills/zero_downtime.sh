#!/usr/bin/env bash
# Zero-downtime drill: promote a new version through deploy_candidate while constant load runs; no request may fail.
# Usage: bench/drills/zero_downtime.sh [MODEL]   (needs make up, make ui and a served champion;
# checked by verify.py --checks V-11)
set -euo pipefail
MODEL=${1:-fashion-classifier}
SRC=examples/models/image-classifier
RPS=5
DURATION=420 # a deploy with a 2-minute window took about 3.5 minutes on the CI runner
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
status() { uv run modelport --json status "$MODEL" | python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

before=$(status 'd["aliases"]["champion"]')
[[ $before != None ]] || { echo "drill: $MODEL has no champion"; exit 1; }
# the new version is the champion's own model files (same predictions), so it passes the gate at the example's
# own limits; auto_deploy is off because the drill starts its deploy under load
sed -e "s/^serving:$/serving:\n  auto_deploy: false/" "$SRC/model.fashion.yaml" > "$work/model.yaml"
grep -q "^  auto_deploy: false$" "$work/model.yaml"
version=$(uv run python scripts/ops.py clone-champion "$MODEL" --spec "$work/model.yaml")
uv run python scripts/ops.py trigger evaluate_and_promote "evaluate__${MODEL}__v${version}" --wait --timeout 1800 \
  --conf "{\"model\": \"$MODEL\", \"version\": \"$version\"}"
gate=$(status 'd["newest"]["gate"]["result"]')
[[ $gate == passed ]] || { echo "drill: v$version did not pass the gate ($gate)"; exit 1; }

load="$work/load.json"
uv run python -m modelport_platform.tools.loadgen --model "$MODEL" --rows "$SRC/example/input.parquet" \
  --rps "$RPS" --duration "$DURATION" --out "$load" > /dev/null &
loadgen=$!
sleep 10 # the load is running before the canary starts
uv run python scripts/ops.py trigger deploy_candidate "drill__${MODEL}__v${version}" \
  --conf "{\"model\": \"$MODEL\", \"version\": \"$version\", \"observation_minutes\": 2}" --wait --timeout 1200
during=false
kill -0 "$loadgen" 2> /dev/null && during=true
after=$(status 'd["aliases"]["champion"]')
wait "$loadgen" || true # V-11 judges the failures from the result file

mkdir -p .data
python3 - "$load" "$before" "$after" "$during" > .data/drill-zero-downtime.json << 'EOF'
import json, sys
result = json.load(open(sys.argv[1]))
result.update(champion_before=sys.argv[2], champion_after=sys.argv[3], promoted_during_load=sys.argv[4] == "true")
print(json.dumps(result))
EOF
cat .data/drill-zero-downtime.json
