# Alerts

modelport ships seven alerts in one PrometheusRule, `deploy/monitoring/prometheus-rules.yaml`, applied by `make up` on both profiles. Prometheus evaluates them every minute. Each has a `runbook_url` that opens its section of the [runbook](../runbook.md#alerts), which says what to do.

## Where alerts go

- **Prometheus** evaluates the rules on both profiles; firing alerts are the `ALERTS` series, and the Platform overview dashboard lists them.
- **Alertmanager** (full profile, `make ui`: `localhost:9093`) groups them by `alertname`, `model` and `application`.
- **Slack**: with `SLACK_WEBHOOK_URL` set before `make up`, every alert except `Watchdog` goes to Slack, resolved ones too. The URL stays in the Secret `alertmanager-slack` and never enters a values file. Without it, alerts stay in Alertmanager.

The smoke profile (CI) has no Alertmanager or Grafana; CI reads `ALERTS` from Prometheus (check V-16).

## The alerts

| Alert                | Severity | Fires when                                                                                                       | Threshold from                                                  | `for`  |
| -------------------- | -------- | ---------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | ------ |
| `ModelDriftWarning`  | warning  | a feature's daily PSI is at least the warning threshold and below the critical one                               | `drift.psi_warning`, `drift.psi_critical`                       | 0      |
| `ModelDriftCritical` | critical | `layer="batch"`: a feature's daily PSI is at least the critical threshold                                        | `drift.psi_critical`                                            | 0      |
| `ModelDriftCritical` | critical | `layer="live"`: the champion's confidence or class shares moved away from its baseline, with ≥ 100 predictions/h | `drift.live_confidence_drop`, `drift.live_class_share_increase` | 15 min |
| `ServeErrorRate`     | critical | more than 2% of a Serve app's requests return 5xx                                                                | fixed (2%)                                                      | 5 min  |
| `ServeLatencyP95`    | warning  | a Serve app's p95 latency is above its model's threshold                                                         | `serving.latency_p95_ms`                                        | 10 min |
| `CanaryFailed`       | warning  | a canary was rolled back in the last hour                                                                        | the canary judge ([Canary](canary.md))                          | 0      |
| `DagFailed`          | warning  | an Airflow DAG run failed after all retries in the last 10 minutes                                               | fixed                                                           | 0      |
| `RayJobStuck`        | warning  | a RayJob has been `Initializing` or `Waiting` for 10 minutes                                                     | fixed (10 min)                                                  | 10 min |

Thresholds that come from `model.yaml` reach Prometheus as metrics, never as constants in the rules. `drift_check` pushes `modelport_psi_threshold{model, level}`. The serving replicas export `ray_modelport_live_drift_threshold{model, kind}` and `ray_modelport_latency_threshold_ms{model}`. A model with stricter limits gets stricter alerts without a rule change.

### `ModelDriftWarning`

```promql
max by (model, feature) (modelport_psi)
  >= on (model) group_left max by (model) (modelport_psi_threshold{level="warning"})
and on (model, feature)
max by (model, feature) (modelport_psi)
  < on (model) group_left max by (model) (modelport_psi_threshold{level="critical"})
```

The data is moving; nothing is broken. [Drift](drift.md) explains PSI and the daily check. [Runbook](../runbook.md#modeldriftwarning).

### `ModelDriftCritical`

Two rules share the name and differ in the `layer` label. The batch rule compares `modelport_psi` with `modelport_psi_threshold{level="critical"}`. The live rule reads the recording rules over champion apps only, so a canary does not move it:

- `modelport:baseline_confidence_mean − modelport:confidence_mean:1h` above `drift.live_confidence_drop`, or
- `modelport:class_share:1h − modelport:baseline_class_share` above `drift.live_class_share_increase` for any class,
- and `modelport:prediction_rate:1h × 3600 ≥ 100`, so a quiet model does not alert on a handful of requests.

`simulate_drift` fires it on purpose. [Runbook](../runbook.md#modeldriftcritical).

### `ServeErrorRate`

```promql
modelport:serve_error_ratio:5m > 0.02
```

`modelport:serve_error_ratio:5m` is the 5xx share of `ray_serve_num_http_requests_total` per Serve application. During a canary, the canary judge rolls a failing candidate back by itself. [Runbook](../runbook.md#serveerrorrate).

### `ServeLatencyP95`

```promql
modelport:serve_latency_p95_ms:5m > on (application) group_left max by (application) (ray_modelport_latency_threshold_ms)
```

[Runbook](../runbook.md#servelatencyp95).

### `CanaryFailed`

```promql
(max by (model) (modelport_canary_last_result) == 0)
and on (model) (time() - max by (model) (modelport_canary_last_result_timestamp_seconds) < 3600)
```

`deploy_candidate` pushes the canary's verdict. The alert means the safety net worked: the champion kept serving. It clears an hour after the verdict. [Runbook](../runbook.md#canaryfailed).

### `DagFailed`

```promql
sum by (dag_id) (
  (airflow_dagrun_failed_count unless airflow_dagrun_failed_count offset 10m)
  or increase(airflow_dagrun_failed_count[10m])
) > 0
```

Airflow's statsd exporter creates a DAG's failure counter at its first failure, already at 1, and `increase()` alone cannot see a series that starts there. A series younger than the window therefore counts in full. [Runbook](../runbook.md#dagfailed).

### `RayJobStuck`

```promql
max by (name, namespace) (kuberay_job_deployment_status{deployment_status=~"Initializing|Waiting"}) == 1
```

Almost always pods that cannot be scheduled. [Runbook](../runbook.md#rayjobstuck).

## Tests

`make rules-test` runs the promtool unit tests in `deploy/monitoring/rules-tests.yaml` for every alert, including a DAG's first failure, and a healthy case that must not fire for each one. `scripts/extract_rules.py` refuses an alert whose `runbook_url` anchor is missing from the runbook. CI also checks the Alertmanager configs, with and without Slack, using `amtool`.
