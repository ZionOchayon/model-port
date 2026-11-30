# Monitoring

`make up` installs kube-prometheus-stack in the `monitoring` namespace. One Prometheus scrapes every part of the platform, and the platform's own jobs push what has no long-running process to scrape. On the full profile, four Grafana dashboards and Alertmanager come with it (FR-14, FR-15).

| Profile | Prometheus | Grafana, Alertmanager | Retention     |
| ------- | ---------- | --------------------- | ------------- |
| `full`  | yes        | yes                   | 2 days, 1 GB  |
| `smoke` | yes        | no (CI)               | 1 day, 512 MB |

`make ui` forwards Prometheus to `localhost:9090`, and on the full profile Grafana to `localhost:3000` (user `admin`, password printed by `make ui`) and Alertmanager to `localhost:9093`.

## Sources

| Source                                                        | How Prometheus gets it                                                                                         | Scrape pool                                                             |
| ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Ray heads and workers (all clusters: training, shared, Serve) | PodMonitors on the Ray metrics port                                                                            | `podMonitor/monitoring/ray-head/0`, `ray-workers/0`                     |
| KubeRay operator                                              | its ServiceMonitor (chart)                                                                                     | `serviceMonitor/ray/kuberay-operator/0`                                 |
| Airflow                                                       | statsd → the chart's statsd-exporter; ServiceMonitor                                                           | `serviceMonitor/monitoring/airflow-statsd/0`                            |
| MLflow                                                        | `mlflow server --expose-prometheus`; ServiceMonitor on the Service name (MLflow's host check refuses a pod IP) | `serviceMonitor/monitoring/mlflow/0`                                    |
| MinIO                                                         | `/minio/v2/metrics/cluster`; ServiceMonitor                                                                    | `serviceMonitor/monitoring/minio/0`                                     |
| modelport jobs                                                | pushed to the Pushgateway (below)                                                                              | `serviceMonitor/monitoring/pushgateway/0`                               |
| Kubernetes                                                    | kube-state-metrics, kubelet/cAdvisor, node-exporter (chart)                                                    | `kps-kube-state-metrics`, `kps-kubelet`, `kps-prometheus-node-exporter` |

Airflow's statsd timers arrive as summaries in seconds (`airflow_dagrun_duration`, `airflow_task_duration`, `airflow_dagrun_schedule_delay`, with `quantile` labels). Counters arrive as `airflow_dagrun_failed_count` and similar. A DAG's failure counter exists only after that DAG's first failed run.

## Metrics modelport defines

Metrics defined in Ray code get a `ray_` prefix, and Serve adds `deployment`, `replica` and `application` labels. No label holds a request ID, run ID, timestamp or user input; `predicted_class` is bounded by the labels in `model.yaml`.

**From the serving replicas** (`ModelDeployment`, `ModelRouter`):

| Metric                                                   | Type      | Labels                            | Meaning                                              |
| -------------------------------------------------------- | --------- | --------------------------------- | ---------------------------------------------------- |
| `ray_modelport_prediction_confidence_bucket/_sum/_count` | histogram | `model, version`                  | confidence of each prediction (0.1 … 1.0)            |
| `ray_modelport_predictions_total`                        | counter   | `model, version, predicted_class` | predictions per class                                |
| `ray_modelport_input_stat_bucket/_sum/_count`            | histogram | `model, version, stat`            | the model's `input_stats`, per request row           |
| `ray_modelport_baseline_confidence_mean`                 | gauge     | `model, version`                  | from the version's drift baseline                    |
| `ray_modelport_baseline_class_share`                     | gauge     | `model, version, predicted_class` | from the version's drift baseline                    |
| `ray_modelport_live_drift_threshold`                     | gauge     | `model, kind`                     | `drift.live_*` of `model.yaml`                       |
| `ray_modelport_model_info`                               | gauge (1) | `model, version, variant`         | which version each variant serves                    |
| `ray_modelport_router_requests_total`                    | counter   | `model, variant, outcome`         | requests per variant (`ok`, `client_error`, `error`) |
| `ray_modelport_router_latency_ms_bucket/_sum/_count`     | histogram | `model, variant`                  | latency through the router                           |
| `ray_modelport_latency_threshold_ms`                     | gauge     | `model`                           | `serving.latency_p95_ms`                             |

**Pushed to the Pushgateway** (one group per model and job, replaced on each push):

| Metric                                                                                                                                  | Pushgateway job       | Pushed by                                       |
| --------------------------------------------------------------------------------------------------------------------------------------- | --------------------- | ----------------------------------------------- |
| `modelport_psi{feature}`, `modelport_psi_threshold{level}`, `modelport_drift_samples`, `modelport_drift_last_success_timestamp_seconds` | `modelport_drift`     | `drift_check` ([Drift](drift.md))               |
| `modelport_gate_last_result`, `_timestamp_seconds`                                                                                      | `modelport_lifecycle` | `evaluate_and_promote` (1 passed, 0 failed)     |
| `modelport_canary_last_result`, `_timestamp_seconds`                                                                                    | `modelport_lifecycle` | `deploy_candidate`                              |
| `modelport_alias_version{alias}`                                                                                                        | `modelport_lifecycle` | every alias change (gate, canary, `serve_sync`) |
| `modelport_job_startup_seconds`, `_duration_seconds`, `_cpu_seconds` (`pattern`, `kind`)                                                | `modelport_jobs`      | the DAGs' Ray jobs and `make bench`             |

**Recording rules** (`deploy/monitoring/prometheus-rules.yaml`, every minute). They read champion apps only (`<model>--champion`), so a canary does not move them:

- `modelport:confidence_mean:1h`, `modelport:prediction_rate:1h`, `modelport:class_share:1h`: the live side of drift.
- `modelport:baseline_confidence_mean`, `modelport:baseline_class_share`, `modelport:live_drift_threshold`: the baseline side.
- `modelport:serve_error_ratio:5m`, `modelport:serve_latency_p95_ms:5m`: per Serve application.

The alerts built on these are in [Alerts](alerts.md).

## Dashboards

Grafana loads the four dashboards from ConfigMaps (`deploy/monitoring/dashboards/*.json`) into the folder `modelport`. The Models and Serving dashboards have a `model` variable.

**Platform overview** (`/d/modelport-platform`): is the platform healthy?

- Firing alerts (`ALERTS`).
- Ray clusters, and RayJobs by deployment status.
- CPU, memory and object store per Ray cluster; Ray tasks by state.
- Container CPU and memory by namespace (`platform`, `ray`, `monitoring`).
- Pods not ready, restarts in the last hour, OOMKilled containers.

**Serving** (`/d/modelport-serving`): how are the served models answering?

- Requests per second and 5xx ratio per Serve application.
- Latency p50/p95/p99, with the model's p95 threshold as a line.
- Canary traffic split (requests per variant) and errors by variant, to watch a canary live.
- Replica processing latency p95, healthy replicas, application status over time.

**Models** (`/d/modelport-models`): what is each model doing?

- Active versions per variant, the promotion history (alias versions over time), the last gate and canary result.
- PSI per feature over time, with the warning and critical thresholds; drift samples and the time since the last check.
- The live confidence distribution over the last hour; confidence mean and class shares against the baseline.
- Means of the input statistics.

**Pipelines** (`/d/modelport-pipelines`): are the DAGs and Ray jobs running?

- DAG runs succeeded and failed in the last 24 hours, and average run duration per DAG.
- Task duration and scheduler delay (90th percentile), scheduler heartbeat rate.
- The Ray patterns side by side (RayJob per job against the shared cluster): startup, duration and CPU-seconds per job.
- The benchmark table ([Bench](bench.md)).

A panel is empty until its source has data. For example, PSI appears after the first `drift_check` with enough logged rows, and the failed-runs panel after a DAG first fails.

## `make metrics-check`

Checks what Prometheus actually has (check V-14):

- every active target is up;
- each scrape pool in the Sources table has at least one target;
- each source has data now: Ray, KubeRay, Serve, the model metrics, the router, Airflow, drift, the lifecycle pushes and Kubernetes.

It port-forwards Prometheus itself and prints one line per problem; exit 0 means none. Run it after `make demo` or the CI flow, when every source has produced data. `--negative` also requires `airflow_dagrun_failed_count`, which exists only after a DAG run has failed; CI starts one on purpose.
