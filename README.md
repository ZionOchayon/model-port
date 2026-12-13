# modelport

[![CI](https://github.com/ZionOchayon/model-port/actions/workflows/ci.yml/badge.svg)](https://github.com/ZionOchayon/model-port/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**A data scientist puts a model into production with one command, on a local Kubernetes cluster.**

modelport is an open-source ML platform on kind, built on Ray, Airflow and MLflow. You write a model; `modelport submit` trains it, gates it, serves it behind a canary, scores batch data with it every day and watches it for drift.

```mermaid
flowchart LR
    DS(["Model folder"]) -->|modelport submit| T["Train<br/>Ray Train on its own RayJob"]
    T --> G{"Evaluation<br/>gate"}
    G -->|passed| C["Canary<br/>beside the champion"]
    G -->|failed| X1["Rejected,<br/>reasons recorded"]
    C -->|healthy| CH(["Champion<br/>serves traffic"])
    C -->|errors or latency| X2["Rolled back"]
    CH --> B["Daily batch scoring"]
    CH --> D{"Daily drift check"}
    D -->|PSI over threshold| A["Alert"]
    N["New data in S3"] -->|quality checks| T
```

## Key findings

<!-- findings:start -->
- **One command per model, 48 minutes for the whole demo** on a GitHub runner (4 vCPU, 16 GiB), smoke profile: both models trained, gated, sent through a 10-minute canary and promoted, one batch day scored and drift detected; `make verify` passed 8 of 8 checks.
- **Gate:** the EuroSAT ResNet-18 (from scratch, 10 epochs) reached macro F1 0.73 against a minimum of 0.60; the Covertype XGBoost model 0.64 against 0.50. Weakest classes: Highway (0.38) and Aspen (0.29).
- **Serving:** 7,500 requests over the run (canary checks and the drift test), 0 failed; median latency 75 ms for one image and 17 ms for one tabular row (Ray Serve, inside the cluster).
- **Drift:** 5 minutes of 'invert' images moved stat_brightness to PSI 0.31 (critical at 0.25); ModelDriftCritical was firing 62 s after the traffic ended.
<!-- findings:end -->

Charts and raw numbers: [Results](#results).

## Quickstart

You need Docker and [uv](https://docs.astral.sh/uv/). The full profile needs 16 GB and 8 CPUs for Docker; `PROFILE=smoke` needs 12 GB and 4 CPUs (no Grafana or Alertmanager). kind, kubectl and Helm come with the dev toolbox. Tested on Ubuntu 24.04 (CI, every push) and Windows 11 with Docker Desktop (smoke profile); macOS untested.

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

A model is a folder with three things in it, and none of them mentions Kubernetes, Ray or Airflow:

```text
covertype-classifier/
├─ model.py                # a BaseModel subclass: load, preprocess, predict, train_loop
├─ model.yaml              # name, labels, input columns, training settings, gate thresholds
└─ example/input.parquet   # a few rows that `modelport validate` runs predict on
```

Guides: [SDK](docs/components/sdk.md), [`model.yaml` reference](docs/components/model-yaml.md).

## What happens after `submit`

```mermaid
flowchart TD
    S["modelport submit DIR<br/>validate, package code.zip, log it to MLflow"] --> TM
    subgraph TM["Airflow: train_model"]
        RJ["RayJob on its own Ray cluster<br/>N workers, a checkpoint per epoch, resume on failure"]
        RJ --> REG["New MLflow version<br/>weights, signature, lineage tags, drift baseline"]
    end
    TM --> EP{"Airflow: evaluate_and_promote<br/>on the shared Ray cluster"}
    EP -->|passed| CAND["alias candidate"]
    EP -->|failed| REJ["state rejected<br/>every reason recorded"]
    CAND --> DC{"Airflow: deploy_candidate<br/>canary beside the champion on Ray Serve"}
    DC -->|passed| CHAMP["zero-downtime swap<br/>alias champion, the old one becomes previous"]
    DC -->|failed| RB["rolled back, state rejected"]
```

The platform also runs on its own, without anyone calling it:

```mermaid
flowchart LR
    IN["New file in<br/>s3://incoming/DATASET/"] --> ING{"ingest_dataset<br/>quality checks"}
    ING -->|passed| V["Dataset version N+1"] --> RT["retrain_on_dataset"] --> TR["train_model for every<br/>model subscribed to it"]
    ING -->|failed| Q["Quarantine with a report"]
    DAY(["Every day"]) --> BI["batch_inference<br/>each champion scores the day's input"]
    DAY --> DR["drift_check<br/>PSI against the training baseline"] --> AL["Alerts in Prometheus"]
```

Each model version moves between three aliases in MLflow; only Airflow moves them:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> candidate: passes the gate
    candidate --> champion: canary passes, or modelport promote
    candidate --> rejected: canary fails
    champion --> previous: a newer champion
    previous --> champion: modelport rollback
```

Details: [ingest](docs/components/ingest.md), [training](docs/components/training.md), [gate](docs/components/gate.md), [serving](docs/components/serving.md), [canary and rollback](docs/components/canary.md), [batch](docs/components/batch.md), [drift](docs/components/drift.md), [monitoring](docs/components/monitoring.md), [alerts](docs/components/alerts.md).

## Architecture

```mermaid
flowchart LR
    CLI["modelport CLI<br/>on your machine"]
    subgraph kind["kind cluster modelport"]
        subgraph platform["platform"]
            AF["Airflow 3.4<br/>orchestrates"]
            ML["MLflow 3.18<br/>registry, lineage, aliases"]
            PG[("PostgreSQL 18")]
            S3[("MinIO S3<br/>datasets, checkpoints, artifacts")]
        end
        subgraph ray["ray"]
            KR["KubeRay operator"]
            RJ["RayJob<br/>one per training run"]
            SH["Shared RayCluster<br/>evaluation, batch"]
            SV["RayService<br/>online serving"]
        end
        subgraph monitoring["monitoring"]
            PR["Prometheus<br/>and Pushgateway"]
            GR["Grafana, Alertmanager<br/>full profile"]
        end
    end
    CLI -->|submit, status| AF
    CLI -->|predict| SV
    AF -->|creates| RJ
    AF -->|submits jobs| SH
    AF -->|deploys versions| SV
    KR -.->|manages| RJ & SH & SV
    RJ & SH --> ML
    RJ & SH & SV --> S3
    ML & AF --> PG
    PR -.->|scrapes| AF & KR & SV
    PR --> GR
```

- **Airflow orchestrates, Ray computes.** Airflow is the only writer of aliases; Ray does the work.
- **MLflow is the source of truth** for versions, lineage tags, aliases and gate reports; MinIO holds the bytes.
- **Three Ray patterns**, each where it fits:

| Pattern | Used for | Why |
| --- | --- | --- |
| RayJob with its own cluster | Training | Minutes of work on several workers: isolated, sized per model, resumed from a checkpoint, deleted when done. |
| Jobs on the shared `modelport-shared` cluster | Evaluation, batch | Short jobs: no cluster to create; workers scale from zero and back. |
| RayService `modelport-serve` | Online serving | One app per model version with its own runtime environment, changed without downtime. |

A RayJob pays about 28 s to start its cluster; a shared cluster with a worker already up starts a job in about 1 s ([Results](#results)). That is why short jobs share a cluster and training gets its own.

```text
sdk/        the modelport CLI and the BaseModel SDK a data scientist uses
platform/   Airflow DAGs and the training, gate, serving, batch and drift code they run on Ray
deploy/     kind config, Helm values, manifests, images, monitoring rules and dashboards
examples/   two example models and the script that downloads the public datasets
bench/      make bench and the failure drills
scripts/    make targets: up, down, verify, demo, checks
docs/       component guides, ADRs, runbook and results
```

Installation key by key: [infrastructure](docs/components/infrastructure.md). Decisions: [docs/adr/](docs/adr/README.md). When something goes wrong: [runbook](docs/runbook.md).

## What's included

| Area | What you get |
| --- | --- |
| Data | Uploads checked against a contract; bad files quarantined with a report; versioned datasets; retraining when new data lands. |
| Training | Ray Train on its own RayJob; a checkpoint per epoch; resume after a worker dies; lineage and a drift baseline in MLflow. |
| Gate | A minimum score and a per-class drop limit against the champion; every reason for a rejection recorded. |
| Serving | Ray Serve; a canary judged on live errors and latency; zero-downtime promotion; rollback in one command. |
| Batch | Every champion scores each day's input; a rerun never duplicates rows. |
| Monitoring | Prometheus metrics from every component, four Grafana dashboards, seven alerts each with a runbook section, optional Slack. |
| Drift | PSI per feature every day, plus the live prediction distribution. |

CI brings the whole platform up on kind on every push and runs it end to end, failures included: a broken model that must be rejected, a training worker killed mid-run, a promotion under load, a canary that must roll back, a batch day run twice and drifted traffic that must fire `ModelDriftCritical`.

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
| `make up` | Create the cluster and install everything (`PROFILE=full` or `smoke`). |
| `make ui` | Forward the UIs and print their URLs and logins. |
| `make demo` | Onboard both example models, run a batch day, then send drifted traffic (`DEMO_MODEL=` for one model). |
| `make verify` | After `make demo`: check what it left behind in MLflow, S3, Ray and Prometheus. |
| `make down` | Delete the cluster and local state. |
| `make images` | Build the three modelport images and load them into kind. |
| `make test` | Unit, contract and local integration tests (no cluster). |
| `make lint` | `ruff check` and `ruff format --check`. |
| `make typecheck` | `mypy --strict`. |
| `make bench` | Measure the Ray patterns and run the failure drills (`REPS=5`). |
| `make metrics-check` | Every Prometheus target up, every metric source with data. |
| `make rules-test` | Unit tests for the alert rules. |
| `make help` | List the targets. |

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

Failure drills ([outcomes](docs/results/drills.md)): a training worker killed after its first checkpoint resumes instead of restarting; a promotion under constant load fails no request; a canary that fails half its requests is rolled back while the champion keeps serving.

### Demo run

<!-- demo:start -->
One `make demo` run (GitHub Actions run 48971206855, 2026-12-12). Numbers: [demo.md](docs/results/demo.md).

![Timeline of one make demo run: ingest, training, gate, canary, batch and drift](docs/results/demo-timeline.svg)
![Training loss per epoch for both example models](docs/results/demo-training.svg)
![F1 per class at the evaluation gate for both models, with macro F1 and the gate minimum](docs/results/demo-gate.svg)
![PSI per feature after drifted traffic, against the warning and critical thresholds](docs/results/demo-drift.svg)
<!-- demo:end -->

## Monitoring

Prometheus scrapes Ray, KubeRay, Serve, Airflow, MLflow, MinIO and Kubernetes; the DAGs push gate, canary, alias and drift results to a Pushgateway. On the full profile, Grafana has four dashboards in the folder `modelport`:

| Dashboard | Shows |
| --- | --- |
| Platform overview | Firing alerts, Ray clusters and RayJobs, CPU and memory, pods not ready, restarts, OOM kills. |
| Serving | Requests, 5xx ratio and latency per model, the canary traffic split, replicas. |
| Models | Active versions, promotion history, last gate and canary result, PSI per feature. |
| Pipelines | DAG runs and durations, scheduler delay, the Ray patterns' startup and CPU-seconds. |

Alerts: `ModelDriftWarning`, `ModelDriftCritical`, `ServeErrorRate`, `ServeLatencyP95`, `CanaryFailed`, `DagFailed`, `RayJobStuck`; thresholds come from each model's `model.yaml` ([alerts](docs/components/alerts.md), [runbook](docs/runbook.md#alerts)).

## Limits

modelport is a development environment, not a production platform:

- One tenant, no SSO, no high availability; one kind node.
- Development credentials only, generated by `make up` into Kubernetes Secrets and `.modelport/credentials.env`.
- MinIO is built from its last community release, whose repository is archived (ADR-0003).
- CPU only; no GPU in CI.

How it would move to Amazon EKS, phase by phase (a plan, not yet run): [path to production](docs/path-to-production.md).

## Status

- Released: v0.1 (ingest, training, gate) and v0.2 (serving, canary, promotion and rollback, batch). See [CHANGELOG](CHANGELOG.md).
- Done, not yet released: v0.3 (metrics, dashboards, drift detection, alerts, `make demo`), run end to end in CI.
- Next: a run on the full profile (8 CPUs) for the Grafana dashboards, and the v0.3 release.

## Versions

Every pinned version (Kubernetes, Ray, KubeRay, Airflow, MLflow, PostgreSQL, Python packages) is in [`versions.env`](versions.env) and the lock files.

## Related project

[ray-slurm-vs-kuberay](https://github.com/ZionOchayon/ray-slurm-vs-kuberay) runs one PyTorch training job on Ray under Slurm and under KubeRay. modelport reuses its kind and KubeRay lessons; the two share no code.

## License and data credits

Apache-2.0 (see [LICENSE](LICENSE)). The example datasets are Fashion-MNIST (MIT), EuroSAT (MIT) and Covertype (CC BY 4.0); credits in [NOTICE](NOTICE) and [examples/datasets/README.md](examples/datasets/README.md). MinIO (AGPL-3.0) runs unmodified as a separate service and is not distributed.
