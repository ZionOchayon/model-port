# modelport

[![CI](https://github.com/ZionOchayon/model-port/actions/workflows/ci.yml/badge.svg)](https://github.com/ZionOchayon/model-port/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**A data scientist puts a model into production with one command, on a local Kubernetes cluster.**

modelport is an open-source ML platform on kind: distributed training on Ray, dataset versioning with quality checks, an evaluation gate, online serving with a canary and zero-downtime promotion, daily batch inference, and drift detection with dashboards and alerts, all driven by `modelport submit`. See [Scope](#scope-of-v03).

## Key findings

<!-- findings:start -->
- **One command per model, 48 minutes for the whole demo** on a GitHub runner (4 vCPU, 16 GiB), smoke profile: both models trained, gated, sent through a 10-minute canary and promoted, one batch day scored and drift detected; `make verify` passed 8 of 8 checks.
- **Gate:** the EuroSAT ResNet-18 (from scratch, 10 epochs) reached macro F1 0.73 against a minimum of 0.60; the Covertype XGBoost model 0.64 against 0.50. Weakest classes: Highway (0.38) and Aspen (0.29).
- **Serving:** 7,500 requests over the run (canary checks and the drift test), 0 failed; median latency 75 ms for one image and 17 ms for one tabular row (Ray Serve, inside the cluster).
- **Drift:** 5 minutes of 'invert' images moved stat_brightness to PSI 0.31 (critical at 0.25); ModelDriftCritical was firing 62 s after the traffic ended.
<!-- findings:end -->

Details and charts: [Results](#results).

## Quickstart

You need Docker with 16 GB of memory for the engine and [uv](https://docs.astral.sh/uv/). kind, kubectl and Helm come with the dev toolbox (or install them with `scripts/install-tools.sh` on Linux).

Tested on Ubuntu 24.04 (CI, every push) and on Windows 11 with Docker Desktop through the toolbox (smoke profile). macOS: untested.

```bash
# 1. bring the platform up (once; the first run builds the images)
docker network create kind
docker compose run --rm toolbox make up
docker compose run --rm --service-ports toolbox make ui      # keep this running: it forwards the UIs

# 2. load a dataset (in a second terminal)
uv sync --all-packages
uv run python examples/datasets/prepare.py --dataset covertype --rows 20000 --upload

# 3. check, submit and follow a model
uv run modelport validate examples/models/covertype-classifier
uv run modelport submit examples/models/covertype-classifier --wait
uv run modelport status covertype-classifier

# 4. once its canary has passed (about 10 minutes for a first version), ask it for predictions
uv run modelport predict covertype-classifier examples/models/covertype-classifier/example/input.parquet
```

A model is three things in a folder:

1. **A `BaseModel` subclass** with `load`, `preprocess`, `predict` and `train_loop` ([SDK guide](docs/components/sdk.md)).
2. **A `model.yaml`** with its name, labels, input columns, training settings and gate thresholds ([reference](docs/components/model-yaml.md)).
3. **`example/input.parquet`**: a few input rows `modelport validate` runs `predict` on.

`modelport submit` does the rest. Nothing in the folder mentions Kubernetes, Ray clusters or Airflow.

## What happens after `submit`

```text
modelport submit DIR
  └─ validate, package code.zip, log it to MLflow
     └─ Airflow train_model
          └─ RayJob on its own Ray cluster: Ray Train on N workers, a checkpoint per epoch, resume on failure
               └─ register an MLflow version: weights, signature, lineage tags, drift baseline
                    └─ Airflow evaluate_and_promote (shared Ray cluster)
                         ├─ passed → state candidate, alias candidate
                         │    └─ Airflow deploy_candidate: canary beside the champion on Ray Serve
                         │         ├─ passed → zero-downtime swap, alias champion (old one: previous)
                         │         └─ failed → rolled back, state rejected, every reason recorded
                         └─ failed → state rejected, every reason recorded
every day: Airflow batch_inference → each champion scores s3://batch-input/<dataset>/<day>/ on the shared cluster
every day: Airflow drift_check → PSI of each champion's logged traffic against its training baseline → alerts
new file in s3://incoming/<dataset>/
  └─ Airflow ingest_dataset: quality checks → dataset v<N+1> or quarantine
       └─ retrain_on_dataset → train_model for every subscribed model
```

| Alias | Points at |
| --- | --- |
| `candidate` | The newest version that passed the gate. |
| `champion` | The version that serves traffic and scores batch input. |
| `previous` | The champion before the current one, for rollback. |

Details: [ingest](docs/components/ingest.md), [training](docs/components/training.md), [gate](docs/components/gate.md), [serving](docs/components/serving.md), [canary and rollback](docs/components/canary.md), [batch](docs/components/batch.md), [drift](docs/components/drift.md), [monitoring](docs/components/monitoring.md), [alerts](docs/components/alerts.md).

## Commands

| `modelport` | What it does |
| --- | --- |
| `modelport validate DIR` | Check a model folder locally, with no cluster. |
| `modelport submit DIR` | Validate, package and train; `--wait` blocks until the gate decides. |
| `modelport status NAME` | Aliases, the newest version's state and gate report, Airflow runs, links. |
| `modelport predict NAME FILE` | Send rows from a JSON, CSV or Parquet file, or one image, to the champion. |
| `modelport promote NAME VERSION` | Make a version that passed the gate the champion, with zero downtime. |
| `modelport rollback NAME` | Make the previous champion the champion again. |

All options and exit codes: [CLI reference](docs/components/cli.md).

| `make` | What it does |
| --- | --- |
| `make up` | Create the kind cluster and install everything (`PROFILE=full` or `smoke`). |
| `make down` | Delete the cluster and local state. |
| `make ui` | Port-forward Airflow, MLflow, MinIO, the Ray dashboard, Serve, Prometheus and (full profile) Grafana and Alertmanager, and print the URLs and logins. |
| `make images` | Build the three modelport images and load them into kind. |
| `make test` | Unit, contract and local integration tests (no cluster). |
| `make lint` | `ruff check` and `ruff format --check`. |
| `make typecheck` | `mypy --strict`. |
| `make help` | List the targets. |
| `make verify` | After `make demo`: check what it left behind from the artifacts (MLflow, RayJob state, S3, Prometheus, Grafana on full). The CI flow checks more with `scripts/verify.py --checks`. |
| `make demo` | Onboard both example models from their default `model.yaml`, run one batch day, then send drifted traffic until `ModelDriftCritical` fires. Needs the full profile (16 GB for Docker). |
| `make bench` | Measure the Ray patterns and run the failure drills for the results table (`REPS=5`). |
| `make metrics-check` | Every Prometheus target up, every metric source with data. |
| `make rules-test` | Unit tests for the alert rules. |

## Architecture

```text
kind cluster "modelport"
├─ platform    Airflow 3.4 (scheduler, API server, DAG processor, triggerer) · MLflow 3.18 · PostgreSQL 18 · MinIO (S3)
├─ ray         KubeRay operator · one RayJob cluster per training run · RayCluster modelport-shared · RayService modelport-serve
└─ monitoring  Prometheus (kube-prometheus-stack; Grafana and Alertmanager on the full profile)
```

- **Airflow orchestrates, Ray computes.** Airflow is the only writer of aliases; Ray does the work.
- **Three Ray patterns** (below): a RayJob per training run, jobs on the shared cluster for evaluation and batch, and a RayService for online serving.
- **MLflow is the registry and the source of truth** for versions, lineage tags, aliases and gate reports; MinIO holds datasets, checkpoints and artifacts.

```text
sdk/        the modelport CLI and the BaseModel SDK a data scientist uses
platform/   Airflow DAGs and the training, gate, serving, batch and drift code they run on Ray
deploy/     kind config, Helm values, manifests, images and monitoring rules and dashboards
examples/   two example models and the script that downloads the public datasets
bench/      make bench and the failure drills
scripts/    make targets: up, down, verify, demo, checks
docs/       component guides, ADRs, runbook and bench results
```

How it is installed, key by key: [infrastructure](docs/components/infrastructure.md). Architecture decisions: [docs/adr/](docs/adr/README.md). When something goes wrong: [runbook](docs/runbook.md).

## Ray patterns

| Pattern | Used for | Why |
| --- | --- | --- |
| RayJob with its own cluster | Training | Minutes of work on several workers: isolated, sized per model, resumed from a checkpoint, deleted when done. |
| Jobs on the shared `modelport-shared` cluster | Evaluation, batch inference | Short jobs: no cluster to create, workers scale from zero and back. |
| RayService `modelport-serve` | Online serving | Long-running apps per model version, each with its own runtime environment, changed without downtime. |

The [Results](#results) table measures the first two on the same job. A shared cluster with a worker already up is the cheap case: no cluster to create and about a quarter of the CPU-seconds. From zero workers, the shared cluster and a RayJob spend about the same 20-30 s getting a worker ready, but a RayJob counts it as startup and the shared cluster as duration. That is why evaluation and batch share one cluster while training gets its own.

## Scope of v0.3

Working: ingest with quality checks and quarantine, dataset versions, retraining on new data, distributed training with checkpoints and resume, registration with lineage and a drift baseline, the evaluation gate, serving on Ray Serve with a canary judged on live errors and latency, zero-downtime promotion and rollback, daily batch inference with reruns that never duplicate, and `validate`, `submit`, `status`, `predict`, `promote` and `rollback`. On top of that: drift detection in two layers (daily PSI per feature, and the live prediction distribution), Prometheus metrics from every component, four Grafana dashboards, seven alerts with a runbook section each, optional Slack notifications, and `make demo`.

CI brings the whole platform up on kind and runs this flow end to end, including a deliberately broken model that must be rejected, a training worker killed mid-run, two models served side by side, a promotion under load, a canary that must be rolled back, a batch day run twice, a metrics check and drifted traffic that must fire `ModelDriftCritical`. The full profile (Grafana, Alertmanager, `make demo`) needs 16 GB for Docker and is not run in CI.

## Results

RayJob per job against the shared cluster, measured by `make bench` ([method](docs/components/bench.md)):

<!-- bench:start -->
| Pattern | n | Startup s | Duration s | CPU-seconds |
| --- | --- | --- | --- | --- |
| RayJob (cluster per job) | 5 | 27.6 (27.6-28.6) | 11.8 (11.8-15.0) | 51.2 (48.7-53.4) |
| Shared cluster, workers from zero | 5 | 1.0 (1.0-3.0) | 27.3 (22.2-29.3) | 48.8 (43.8-57.7) |
| Shared cluster, worker already up | 5 | 1.0 (1.0-1.0) | 8.1 (8.1-9.1) | 11.7 (4.0-22.8) |

Median (min-max) of n runs per pattern. Host: runner: 4 vCPU, 15 GiB. Raw data: [bench-20261128T082637Z.csv](docs/results/raw/bench-20261128T082637Z.csv).
<!-- bench:end -->

Failure drills, run once per bench in the same workflow ([outcomes](docs/results/drills.md)): a training worker killed after its first checkpoint resumes instead of restarting; a promotion under constant load fails no request; a canary that fails half its requests is rolled back while the champion keeps serving.

### Demo run

<!-- demo:start -->
One `make demo` run (GitHub Actions run 48971206855, 2026-12-12). Numbers: [demo.md](docs/results/demo.md).

![Timeline of one make demo run: ingest, training, gate, canary, batch and drift](docs/results/demo-timeline.svg)
![Training loss per epoch for both example models](docs/results/demo-training.svg)
![F1 per class at the evaluation gate for both models, with macro F1 and the gate minimum](docs/results/demo-gate.svg)
![PSI per feature after drifted traffic, against the warning and critical thresholds](docs/results/demo-drift.svg)
<!-- demo:end -->

## Monitoring

Prometheus scrapes Ray, KubeRay, Serve, Airflow, MLflow, MinIO and Kubernetes; DAGs push gate, canary, alias and drift results to a Pushgateway. On the full profile, Grafana has four dashboards in the folder `modelport`:

| Dashboard | Shows |
| --- | --- |
| Platform overview | Firing alerts, Ray clusters and RayJobs, CPU and memory per Ray cluster and namespace, pods not ready, restarts, OOM kills. |
| Serving | Requests, 5xx ratio and latency per model against its threshold, the canary traffic split, replicas and app status. |
| Models | Active versions, promotion history, last gate and canary result, PSI per feature, live confidence and class shares against the baseline. |
| Pipelines | DAG runs and durations, task durations, scheduler delay, the Ray patterns' startup, duration and CPU-seconds. |

Alerts: `ModelDriftWarning`, `ModelDriftCritical` (batch and live), `ServeErrorRate`, `ServeLatencyP95`, `CanaryFailed`, `DagFailed` and `RayJobStuck`. Drift thresholds and latency limits come from each model's `model.yaml`. Details: [monitoring](docs/components/monitoring.md), [drift](docs/components/drift.md), [alerts](docs/components/alerts.md), [runbook](docs/runbook.md#alerts).

## Limits

modelport is a development environment, not a production platform:

- One tenant, no SSO, no high availability; one kind node.
- Development credentials only: generated once by `make up`, stored in Kubernetes Secrets and `.modelport/credentials.env`.
- MinIO is built from its last community release, whose repository is archived (ADR-0003).
- CPU only; no GPU in CI.

How it would move to Amazon EKS and scale, phase by phase (a plan, not yet run): [path to production](docs/path-to-production.md).

## Status

- Released: v0.1 (ingest, training, gate) and v0.2 (serving, canary, promotion and rollback, batch). See [CHANGELOG](CHANGELOG.md).
- Done, not yet released: v0.3 (metrics, dashboards, drift detection, alerts, `make demo`), run end to end in CI.
- Next: a full measurement run on the full profile, and the v0.3 release with its results.

## Versions

Every pinned version (Kubernetes, Ray, KubeRay, Airflow, MLflow, PostgreSQL, Python packages) is in [`versions.env`](versions.env) and the lock files.

## Related project

[ray-slurm-vs-kuberay](https://github.com/ZionOchayon/ray-slurm-vs-kuberay) runs one PyTorch training job on Ray under Slurm and under KubeRay. modelport reuses its kind and KubeRay lessons; the two share no code.

## License and data credits

Apache-2.0 (see [LICENSE](LICENSE)). The example datasets are Fashion-MNIST (MIT), EuroSAT (MIT) and Covertype (CC BY 4.0); credits in [NOTICE](NOTICE) and [examples/datasets/README.md](examples/datasets/README.md). MinIO (AGPL-3.0) runs unmodified as a separate service and is not distributed.
