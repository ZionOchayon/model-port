#!/usr/bin/env bash
# `make demo`: onboard both example models from their default model.yaml, run one batch day, then send
# drifted traffic until ModelDriftCritical fires. Needs `make up`; `make verify` checks what it leaves behind.
# The full profile (16 GB for Docker) runs it as written; Grafana exists on the full profile only.
# DEMO_MODEL=image-classifier or covertype-classifier onboards only that model and sends it the drift: one
# model at a time fits a machine too small for both.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
IMG=examples/models/image-classifier # EuroSAT
TAB=examples/models/covertype-classifier
DAY=$(date -u +%F)
start=$(date +%s)
case ${DEMO_MODEL:-} in
  "") folders=("$IMG" "$TAB") ;;
  image-classifier) folders=("$IMG") ;;
  covertype-classifier) folders=("$TAB") ;;
  *) echo "demo: DEMO_MODEL must be image-classifier or covertype-classifier" >&2; exit 2 ;;
esac
drift_model=${DEMO_MODEL:-image-classifier}
perturbation=invert
[[ $drift_model == covertype-classifier ]] && perturbation=shift_feature # first numeric input + 3 std
step() { echo "demo: [$(($(date +%s) - start)) s] $*"; }
mp() { uv run modelport "$@"; }
ops() { uv run python scripts/ops.py "$@"; }

bash scripts/ui.sh < /dev/null # stdin not a terminal: the forwards stay in the background
set -a && . .modelport/credentials.env && set +a
mkdir -p .data

step "datasets: eurosat, covertype, fashion-mnist"
for dataset in eurosat covertype fashion-mnist; do
  uv run python examples/datasets/prepare.py --dataset "$dataset" --upload
  ops wait-dataset "$dataset" 1 --timeout 900
done

for folder in "${folders[@]}"; do
  model=$(sed -n 's/^name: *//p' "$folder/model.yaml")
  step "submit $model (training, then the gate)"
  mp submit "$folder" --wait --timeout 3600
  ops wait-alias "$model" champion --timeout 2400
  ops wait-dag-run deploy_candidate "deploy__${model}__v1" --timeout 1800
done
bash scripts/ui.sh < /dev/null # the Serve Service exists only once a model is served

step "batch day $DAY"
uv run python examples/datasets/prepare.py --batch-input --dataset eurosat --day "$DAY" --rows 2000 --upload
uv run python examples/datasets/prepare.py --batch-input --dataset covertype --day "$DAY" --rows 2000 --upload
ops trigger batch_inference "demo_batch_$DAY" --conf "{\"day\": \"$DAY\"}" --wait --timeout 1800

step "drifted traffic for $drift_model (5 minutes); ModelDriftCritical fires soon after"
date +%s > .data/v16-start # make verify (V-16) waits for the alert from here
conf="{\"model\": \"$drift_model\", \"perturbation\": \"$perturbation\", \"duration_minutes\": 5}"
ops trigger simulate_drift "demo_simulate_$(date -u +%Y%m%dT%H%M%S)" --conf "$conf" --wait --timeout 1800

step "done in $((($(date +%s) - start) / 60)) min"
for folder in "${folders[@]}"; do mp status "$(sed -n 's/^name: *//p' "$folder/model.yaml")"; done
if kubectl --context kind-modelport get svc -n monitoring grafana > /dev/null 2>&1; then
  for uid in platform models serving pipelines; do echo "demo: Grafana http://localhost:3000/d/modelport-$uid"; done
fi
echo "demo: next, make verify"
