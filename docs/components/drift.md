# Drift

A served model keeps answering even when the data it sees no longer looks like the data it was trained on. modelport watches for that in two layers and raises an alert. It never retrains a model by itself: the alert goes to the data scientist, who decides (FR-16).

| Layer | What it compares                                                                        | How often                                        | Alert                                                    |
| ----- | --------------------------------------------------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------- |
| Batch | PSI of each feature of the logged traffic against the version's training baseline       | daily (`drift_check`), or on demand              | `ModelDriftWarning`, `ModelDriftCritical{layer="batch"}` |
| Live  | the champion's mean confidence and class shares over the last hour against its baseline | continuously (Prometheus recording rules, 1 min) | `ModelDriftCritical{layer="live"}` after 15 minutes      |

The batch layer sees every input feature but runs once a day. The live layer reacts within the hour, but sees only what the model outputs.

## The baseline

Each version is registered with `drift/baseline.json`, built from the first 5,000 rows of its validation split (the split is shuffled, so they are a fair sample). It holds bins and shares, never raw rows:

- **`stat_<name>`**, one per column of `input_stats(batch)`: the numeric input columns by default; an image model returns summary statistics such as mean brightness (see [SDK](sdk.md)). Each is cut into `drift.bins` quantile bins (10 by default), outer edges open; repeated edges merge, so a feature can have fewer bins.
- **`confidence`**, binned the same way, and its mean.
- **`prediction`**: one bin per label in `model.yaml`, plus `__other__`, and the share of each class.

The serving replicas read the same file at startup and export the baseline confidence mean and class shares as metrics, so the live layer compares against the same numbers.

## PSI

The Population Stability Index of one feature, over the baseline's bins:

```text
PSI = Σ (a_i − e_i) · ln(a_i / e_i)
```

`e_i` is the baseline share of bin `i` and `a_i` the share of the logged values that fall in it. 0.0001 is added to every bin and the shares are renormalised, so an empty bin does not divide by zero. Rule of thumb: below 0.1 the distribution is stable, 0.1 to 0.25 it is moving, above 0.25 it has changed.

## Thresholds per model

Each model sets its own thresholds in `model.yaml` (see [model.yaml](model-yaml.md#drift)):

| Field                             | Default | Used by                                                                |
| --------------------------------- | ------- | ---------------------------------------------------------------------- |
| `drift.psi_warning`               | `0.1`   | `ModelDriftWarning`: a feature's PSI at least this and below critical  |
| `drift.psi_critical`              | `0.25`  | `ModelDriftCritical`, batch layer                                      |
| `drift.min_samples`               | `500`   | fewer logged rows in the window: no PSI is computed                    |
| `drift.live_confidence_drop`      | `0.15`  | live layer: mean confidence this far below the baseline                |
| `drift.live_class_share_increase` | `0.3`   | live layer: one class's share this far above the baseline              |
| `drift.inference_log_sample_rate` | `1.0`   | share of served requests written to the inference log, which PSI reads |
| `drift.bins`                      | `10`    | quantile bins of the baseline                                          |

`drift_check` pushes the PSI thresholds with each result, and Serve exports the live ones, so the alert rules read each model's own values. Nothing about a model's thresholds is hard-coded in Prometheus.

## DAG `drift_check`

Runs daily, and on demand with params:

| Param          | Default        | Meaning                                    |
| -------------- | -------------- | ------------------------------------------ |
| `models`       | every champion | the models to check                        |
| `window_hours` | `24`           | hours of inference logs to read (1 to 168) |
| `end`          | now            | end of the window (ISO date-time)          |

For each model with a champion, it reads the champion's inference logs in the window (`s3://inference-logs/<model>/<day>/`), keeps the rows its champion version answered (at most 50,000, sampled), and computes PSI per baseline feature. It pushes to the Pushgateway:

- `modelport_psi{model, feature}`;
- `modelport_psi_threshold{model, level}`;
- `modelport_drift_samples{model}`;
- `modelport_drift_last_success_timestamp_seconds{model}`.

With fewer than `drift.min_samples` rows it pushes the sample count and no PSI, and removes the previous PSI, so an old result cannot keep an alert firing. A model without a champion is skipped.

## DAG `simulate_drift`

The drift demo: it sends a champion deliberately drifted requests so the alerts fire on demand. `make demo` ends with it. Run it by hand from the Airflow UI or the API:

```bash
uv run python scripts/ops.py trigger simulate_drift my-run \
  --conf '{"model": "image-classifier", "perturbation": "invert", "duration_minutes": 5}' --wait
```

| Param              | Default      | Meaning                                                                                 |
| ------------------ | ------------ | --------------------------------------------------------------------------------------- |
| `model`            | (required)   | a model with a champion                                                                 |
| `perturbation`     | `brightness` | `brightness`, `noise` or `invert` for an image model; `shift_feature` for a tabular one |
| `feature`          | none         | `shift_feature` only: the numeric input to shift by three standard deviations (default: the first) |
| `rps`              | `5`          | requests per second (up to 50)                                                          |
| `duration_minutes` | `5`          | how long to send (1 to 30)                                                              |
| `rows`             | `2000`       | rows of the champion's validation set to perturb and send                               |

It checks that the perturbation fits the model, then perturbs those rows and sends them to the model's endpoint. Finally it starts `drift_check` over the last hour, with run ID `simulate__<model>__<its own run ID>`. A perturbation that does not fit the model, or a model without a champion, fails at once with what to do instead.

`ModelDriftCritical{layer="batch"}` fires as soon as that check pushes a PSI above `drift.psi_critical`: in CI, about 5 minutes after the start. The live layer needs 15 minutes of drifted traffic at 100 predictions an hour or more.

## When an alert fires

See [Alerts](alerts.md) and the [runbook](../runbook.md#modeldriftcritical): check the input source first, then retrain on data that includes the new distribution, or roll back a recent promotion. The Models dashboard shows PSI per feature over time and the live confidence and class shares against the baseline ([Monitoring](monitoring.md)).
