# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-13

### Added

- `scripts/collect_results.py`: saves what a finished demo left behind (Prometheus series, alerts,
  Airflow run and task times, MLflow runs, metric histories and gate reports, Ray objects, and with
  `--screenshots` the Grafana dashboards) into `./results`. The manual `smoke-shell` workflow takes a
  `profile` input (smoke or full) and uploads `./results`.
- Results of a full `make demo` run (GitHub runner, smoke profile): `scripts/demo_charts.py extract` keeps
  the numbers in `docs/results/demo/`, and drawing them writes four charts (timeline, training loss, F1 per
  class at the gate, drift PSI), `docs/results/demo.md` and the README's Key findings and Demo run blocks;
  a unit test fails when they no longer match the data.
- `DEMO_MODEL=image-classifier` (or `covertype-classifier`) `make demo` onboards one model and sends it
  the drift (`shift_feature` for the tabular model), for a machine too small to hold both at once.
- `docs/path-to-production.md`: a phased plan, not yet run, for moving modelport to Amazon EKS and
  scaling it. It covers what carries over, then ECR, storage and S3 credentials, then managed state, then
  compute scaling and multiple teams, each phase with the check that would prove it.
- Documentation for v0.3: component guides for drift (the two layers, PSI, thresholds, `drift_check`,
  `simulate_drift`), monitoring (sources, the metric catalogue, the dashboards panel by panel,
  `make metrics-check`) and alerts (each rule, its threshold source and runbook link); the README gains
  Monitoring and Related project sections and the v0.3 scope.
- `make demo`: uploads the three datasets, onboards both example models from their default
  `model.yaml`, runs one batch day, then runs `simulate_drift` and prints the Grafana dashboards. `make
  verify` now checks what the demo leaves behind (`verify.py --demo`: V-01, V-02, V-04, V-05, V-06, V-07a,
  V-14, V-16, and V-15 on the full profile); the CI flow keeps its own, longer list.

- Checks V-15 (full profile: the four dashboards are in Grafana and most panels have data) and V-16
  (`ModelDriftCritical` fires within 20 minutes of `simulate_drift`, and is in Alertmanager on the full
  profile; `verify.py --wait-alert-until-minutes`). The CI end-to-end flow now runs the v0.3 stage, and
  `make ui` also forwards Grafana (`localhost:3000`) and Alertmanager (`localhost:9093`) when they run.
- `make metrics-check` (check V-14): every Prometheus target is up, every required scrape pool has
  a target, and Ray, KubeRay, Serve, the models, Airflow, drift, the lifecycle pushes and Kubernetes all
  have data. The CI end-to-end flow runs it after a deliberately failing DAG run.
- Airflow DAG `simulate_drift` (manual): sends a champion deliberately drifted requests (`brightness`,
  `noise` or `invert` for an image model, `shift_feature` for a tabular one) for a few minutes, then runs
  `drift_check` over the last hour, so the drift alerts fire on demand.
- Four Grafana dashboards in the folder `modelport` (full profile): Platform overview, Serving, Models
  (versions, gate and canary results, PSI, live confidence and class shares against the baseline) and
  Pipelines (DAG runs, task durations, the Ray patterns' timings).
- Slack notifications: with `SLACK_WEBHOOK_URL` set, `make up` stores it in a Secret and routes every
  alert to Slack; without it, alerts stay in Alertmanager. CI checks both configs with `amtool`, from
  `scripts/extract_rules.py --alertmanager`.
- Alert rules: `ModelDriftWarning`, `ModelDriftCritical` (daily PSI, or the live prediction
  distribution for 15 minutes), `ServeErrorRate`, `ServeLatencyP95`, `CanaryFailed`, `DagFailed` and
  `RayJobStuck`, each with a runbook section; `make rules-test` runs their promtool unit tests, and
  `scripts/extract_rules.py` refuses an alert whose runbook anchor does not exist.
- Prometheus recording rules (`deploy/monitoring/prometheus-rules.yaml`): each champion's live confidence
  mean, prediction rate and class shares next to its baseline, and each Serve app's error ratio and p95
  latency; `scripts/extract_rules.py` and a `promtool check rules` step in CI.
- Airflow DAG `drift_check` (daily, or for given `models`, `window_hours` and `end`): the PSI of each
  champion's logged traffic against its training baseline, per feature, pushed with the model's thresholds
  and sample count; too few rows push the count and no PSI. Drift never retrains a model.
  `scripts/ops.py wait-metric` waits for a PromQL query to return a value.
- A Pushgateway in `monitoring` (`make up`), so job timings, gate and canary results and aliases reach
  Prometheus, and ServiceMonitors for MLflow, Airflow's statsd-exporter and MinIO.

### Changed

- Code, docs and CI describe each behaviour in words instead of internal requirement IDs; CI fails on a
  commit email that is not a GitHub noreply address or on such an ID. The README gains a repository
  layout, the tested environments, a Status section, and "Known gaps" is now "Limits".
- The gate times the champion in the new version's own evaluation job, call for call, when both use the
  same `runtime.pip`, so cluster load cannot favour either one; `gate/report.json` gains
  `champion_latency_ms_median`.
- The canary and zero-downtime drills register the champion's own model files as their new version
  (`scripts/ops.py clone-champion`) instead of training one, so the gate passes at the model's own limits
  and training noise can no longer stop a drill.
- The EuroSAT image classifier (`examples/models/image-classifier/model.yaml`) trains for 10 epochs
  instead of 5; the gate's bar is unchanged.

### Fixed

- `modelport submit --wait` (and every other wait on an Airflow run) no longer ends on one failed poll:
  it keeps polling through HTTP errors and lost connections, for up to 5 minutes in a row, so a
  restarting PostgreSQL or port-forward cannot end an hour-long wait.
- `make demo` on the full profile could not train its second model: with the first one served, the
  training job's pods stayed Pending (Insufficient memory). On the full profile the Ray heads now request
  1 GiB and the RayService runs one Serve worker requesting 1.5 GiB, as on smoke; limits are unchanged.
- The image classifier recomputes its BatchNorm statistics for the final weights before saving them, so
  eval mode (the gate and serving) no longer sees mis-scaled activations: a well-trained EuroSAT model
  had scored F1 0.355 in eval mode against 0.745 with recomputed statistics.
- `make ui` prints the Grafana login again on the full profile (a broken line continuation hid it).
- No request fails when a canary starts: the candidate app starts at weight 0 and gets its share only
  once Serve reports it running (`deploy_candidate` tasks `open_canary`, `wait_canary_weight`); a
  candidate that fails in between is rolled back, not left serving.
- Prometheus scrapes MLflow again: it now uses the Service name, which MLflow's `--allowed-hosts` accepts,
  instead of the pod IP (HTTP 403).
- `DagFailed` fires on a DAG's first failure too (the exporter creates the series at 1, which
  `increase()` alone cannot see), and the Pipelines dashboard counts first runs and shows Airflow
  durations in seconds.
- A dataset version that the latest submission already trained on no longer starts a duplicate retrain.
- Check V-07b reads the canary's reasons for a version that passed the gate and failed its canary, and
  checks V-04 and V-05 read the version the submission trained, not a drill's clone.

## [0.2.0] - 2026-11-28

### Added

- Documentation for v0.2: component guides for serving, the canary and rollback, batch inference and the
  bench; the CLI reference for `predict`, `promote` and `rollback`; the kube-prometheus-stack values key by
  key; runbook entries for canaries, serving apps, promotions, `predict` and batch days; and a README
  section on the three Ray patterns with the measured results.
- `make bench REPS=5` and the manual `bench` workflow: the same batch job run as a RayJob with its
  own cluster and on the shared cluster (workers from zero, and with a worker already up), with startup,
  duration and CPU-seconds per run in `docs/results/raw/`, the median and range in `docs/results/table.md`
  and the README, and the three failure drills' outcomes in `docs/results/drills.md` (check V-13).
  `make ui` also forwards Prometheus (`localhost:9090`).
- Airflow DAG `batch_inference` (daily, or for a given `day` and `models`): scores the day's input under
  `s3://batch-input/<dataset>/<day>/` with each model's champion on the shared Ray cluster, the version
  locked when the run starts, into `s3://predictions/<model>/<day>/` with a `_SUCCESS.json` marker. A
  rerun (`force_rerun: true`) replaces the day's predictions and never duplicates them (check V-12).
- Canary failure drill `bench/drills/canary_failure.sh` and check V-10: a version that passed the gate
  fails half its live requests during its canary, and is rolled back and rejected for its error rate
  while the champion keeps serving.
- Zero-downtime drill `bench/drills/zero_downtime.sh` and check V-11: a new version is canaried and promoted
  while constant load runs, and no request may fail. The load generator runs from a workstation with
  `python -m modelport_platform.tools.loadgen --model NAME --rows FILE` and exits 1 on any failed request.
- `modelport predict NAME FILE [--rows N]`: sends rows from a JSON, CSV, Parquet or image file to the
  model's champion and prints each prediction with the version and variant that answered. Two models are
  served side by side, each in its own runtime environment (check V-09).
- `modelport promote NAME VERSION` and `modelport rollback NAME` (with `--wait`, `--yes`): the Airflow DAG
  `serve_sync` stages the target beside the champion, moves the traffic, then the aliases, with the same
  zero-downtime swap as a canary; refused during a canary, for a version that did not pass the gate, or
  without a previous version.
- Airflow DAG `deploy_candidate`: a version that passed the gate is served beside the champion with a share
  of traffic (all of it for a model's first version), judged on live errors and latency, then promoted
  with zero downtime or rolled back and rejected with its reasons. A load generator sends the canary's
  traffic from validation rows, and a Serve client covers the HTTP contract.
- Canary judge: the candidate's live error rate and p95 latency, read from Prometheus over the observation
  window, against its limits and the champion's; every failed rule is reported.
- Prometheus on every profile (kube-prometheus-stack; Grafana and Alertmanager on the full profile only),
  scraping every Ray head and worker and the KubeRay operator.
- The RayService `modelport-serve` built from registry state: Airflow renders what every model should serve
  (its champion, plus a candidate during a canary) and applies it; a sensor waits until every app runs and
  fails fast when one cannot deploy.
- Serve routing and configuration: a router per model at `/<model>/predict` that splits traffic between
  champion and candidate by weight with no fallback, and the RayService `serveConfigV2` rendered from the
  desired state of every model, each version with its own runtime environment.
- Serving building blocks: the HTTP contract shared by Serve and the CLI (`PredictRequest`, `PredictResponse`,
  input files as JSON, CSV, Parquet or one image), and a Ray Serve application per model version that
  refuses to start when the version fails its signature self-test, answers bad input with 422, exports
  model metrics and logs sampled requests to `s3://inference-logs/` for drift.

### Fixed

- Smoke profile: a model's retraining no longer waits forever for memory while a model is served. The
  memory requests of Ray heads (1 GiB) and the Serve worker (1.5 GiB) are lower; their limits are unchanged.
- No request fails when a canary starts: until Serve has built the candidate app, the router sends its
  share to the champion. Errors from a running candidate still return 500 so the canary can reject it.

## [0.1.0] - 2026-11-27

### Added

- Documentation for v0.1: README quickstart, scope and known gaps; component guides for the SDK, CLI,
  `model.yaml`, ingest, training, the gate and the infrastructure (every Helm key and manifest); a runbook;
  and `scripts/check_docs.py`, which CI runs to keep every command, field, DAG, key and target documented.
- Worker-failure drill (`bench/drills/kill_worker.sh`): a Ray Train worker is killed after the first
  checkpoint, and `verify.py` V-05d checks that training resumed instead of restarting.
- Repository skeleton: uv workspace with the `modelport` SDK and `modelport-platform` packages,
  pinned `versions.env`, `Makefile`, license and dataset credits.
- Development toolbox: `docker compose run --rm toolbox make <target>` runs every target with the
  pinned tools and only Docker on the host (ADR-0019).
- Static CI (lint, types, tests, Helm lint, version consistency) and `scripts/check_versions.py`.
- kind cluster `modelport` with namespaces `platform`, `ray`, `monitoring`.
- Ray image (`deploy/images/ray`, hash-locked), KubeRay operator 1.7.3 and a smoke RayJob.
- `scripts/secrets.sh` (all Secrets, generated once) and PostgreSQL 18 with the `airflow` and `mlflow` databases.
- Airflow image (hash-locked from the 3.4.0 constraints) and chart values: Airflow 3.4.0 on chart 1.22.0 with
  LocalExecutor and SimpleAuthManager.
- MinIO built from source, and a Job that creates the eight S3 buckets idempotently.
- MLflow 3.18 tracking and registry server (PostgreSQL backend, artifacts in MinIO).
- `make up` / `make down` (full and smoke profiles) with a readiness wait, and a weekly CI check that
  `make up` finishes within 15 minutes when the images are present.
- SDK foundations: the error hierarchy with CLI exit codes, every name and path in `modelport.naming`,
  client settings and structured logging.
- `modelport validate DIR`: twelve ordered checks with a fix for each failure, no cluster needed; global
  `--json`, `--debug` and `--version`.
- Kubernetes adapter for KubeRay objects (idempotent create, KubeRay status mapping), the training
  RayJob builder, and the RBAC that lets Airflow manage Ray resources.
- Airflow DAGs `ingest_dataset` (deferrable S3 sensor, version or quarantine) and `retrain_on_dataset`
  (retrain subscribed models on a new dataset version); `make ui`; CI DAG tests.
- Ingest: quality checks against a dataset contract, immutable dataset versions (manifest written last)
  and quarantine with a report.
- CI end-to-end job on the smoke profile (`scripts/e2e.sh v0.1`): ingest with a corrupt file, train,
  gate, a deliberately broken model that must be rejected, and a retrain on a new dataset version.
- `scripts/verify.py`: checks a running stack from its artifacts (MLflow, S3, Airflow, KubeRay), and
  `scripts/ops.py` operations for CI and demos (wait for runs and aliases, trigger DAGs, snapshot predictions).
- `modelport status NAME`: aliases, the newest version's state and gate report next to the champion's,
  the Airflow runs of the latest submission, and links to MLflow, Ray and Airflow.
- Airflow DAG `evaluate_and_promote`: the new version and the champion are evaluated on the same
  validation set, the gate decides, and the version becomes `candidate` or `rejected` with reasons;
  `train_model` starts it after registration. Lifecycle and job-timing pushes to a Pushgateway.
- Shared RayCluster `modelport-shared` (workers scale from zero) for short jobs, idempotent job
  submission to it, and the evaluation job that scores a version and times its inference.
- `modelport submit DIR [--spec FILE] [--dataset-version N] [--wait]`: validate, package and start training
  through the Airflow REST API; resubmitting the same code reuses the existing run.
- Evaluation gate rules: an absolute bar for a model's first version; otherwise the primary metric,
  every class's score and latency are checked against the champion, and every failed reason is reported.
- Airflow DAG `train_model`: one RayJob per submission on its own Ray cluster, waited on with a
  rescheduling sensor, then a check that the version was registered.
- Model registration after training: an MLflow version with signature, lineage tags and a drift
  baseline; Population Stability Index for continuous and categorical features.
- Training on Ray Train: the RayJob entrypoint, Torch (DDP over gloo) and XGBoost strategies,
  dataset splits read with Ray Data, and resume from the last checkpoint when a RayJob is rerun.
- Platform settings from the environment, the platform ports, and the S3 (MinIO) adapter; a test keeps the
  pure core free of I/O libraries.
- `examples/datasets/prepare.py`: downloads Fashion-MNIST, EuroSAT or Covertype, converts them to the
  ingest layout and uploads training files, corrupt files or batch input.
- Example model 2: a Covertype tree-cover classifier (XGBoost on Ray Train), with its own dependencies.
- Example model 1: an image classifier (ResNet-18, PyTorch DDP) with EuroSAT and Fashion-MNIST spec files.
- Training helpers for `train_loop`: `modelport.report()` (per-epoch metrics and checkpoint, rank 0 only)
  and `modelport.latest_artifacts()` (resume).
- MLflow pyfunc adapter: a trained model is logged once (code, weights, spec, signature) and loaded the
  same way by serving, batch and evaluation.
- MLflow registry adapter: versions, the three aliases, tags, submission runs and artifacts, with
  retries on network failures.
- Model version lifecycle: states, legal transitions and the ordered alias changes for gate, canary,
  promotion and rollback.
- Deterministic code packaging (`code.zip` with a content hash that is the same on every OS).
- `BaseModel` and `Predictions` (the contract a model implements), loading a model class from its
  folder, and input/output checks against the signature; the MLflow signature built from `model.yaml`.
- `model.yaml` spec (`ModelSpec`) with field-path error messages and its exported JSON Schema.
- Local Ray Train integration test: TorchTrainer with DDP (gloo), a checkpoint per epoch and resume; XGBoostTrainer
  with a checkpoint per boosting round and resume.

[Unreleased]: https://github.com/ZionOchayon/model-port/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/ZionOchayon/model-port/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ZionOchayon/model-port/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ZionOchayon/model-port/releases/tag/v0.1.0
