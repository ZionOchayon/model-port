"""Save what a finished `make demo` left behind into ./results, for charts made after the stack is gone.

Usage: uv run python scripts/collect_results.py [--hours 6] [--screenshots]
Needs `make ui` and .modelport/credentials.env loaded. Every part is best effort: a failed part is logged in
results/errors.txt and the rest still runs. `--screenshots` needs playwright (`uv run --with playwright`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

OUT = Path("results")
PROMETHEUS = "http://localhost:9090"
ALERTMANAGER = "http://localhost:9093"
AIRFLOW = os.environ.get("MODELPORT_AIRFLOW_URL", "http://localhost:8080")
MLFLOW = os.environ.get("MODELPORT_MLFLOW_URL", "http://localhost:5000")
GRAFANA = "http://localhost:3000"
METRIC_PREFIXES = ("modelport_", "ray_serve_", "ALERTS")
DASHBOARDS = ("platform", "models", "serving", "pipelines")
GATE_RUN_TAG = "modelport.gate.eval_run_id"


def save(name: str, data: Any) -> None:  # noqa: ANN401 - any JSON
    """Write `data` as JSON to results/<name>."""
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str))


def get_json(url: str, **params: Any) -> Any:  # noqa: ANN401 - any JSON
    """GET a JSON document, raising on an HTTP error."""
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def prometheus(hours: float) -> None:
    """Every modelport and Serve series over the last `hours`, plus the alerts and rules."""
    end = time.time()
    start = end - hours * 3600
    names = get_json(f"{PROMETHEUS}/api/v1/label/__name__/values")["data"]
    for name in (n for n in names if n.startswith(METRIC_PREFIXES)):
        series = get_json(f"{PROMETHEUS}/api/v1/query_range", query=name, start=start, end=end, step=15)
        save(f"prometheus/{name}.json", series)
    for what in ("alerts", "rules"):
        save(f"prometheus/_{what}.json", get_json(f"{PROMETHEUS}/api/v1/{what}"))


def airflow() -> None:
    """Every DAG run and task instance, with their start and end times."""
    body = {
        "username": os.environ["MODELPORT_AIRFLOW_USERNAME"],
        "password": os.environ["MODELPORT_AIRFLOW_PASSWORD"],
    }
    token = requests.post(f"{AIRFLOW}/auth/token", json=body, timeout=30).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    for what, path in (
        ("dag-runs", "/api/v2/dags/~/dagRuns"),
        ("task-instances", "/api/v2/dags/~/dagRuns/~/taskInstances"),
    ):
        response = requests.get(f"{AIRFLOW}{path}", params={"limit": 1000}, headers=headers, timeout=60)
        response.raise_for_status()
        save(f"airflow/{what}.json", response.json())


def mlflow_records() -> None:
    """Runs, every metric's history, model versions and each version's gate artifacts."""
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(MLFLOW)
    client = MlflowClient()
    (OUT / "mlflow").mkdir(parents=True, exist_ok=True)
    runs = mlflow.search_runs(search_all_experiments=True)
    runs.to_csv(OUT / "mlflow/runs.csv", index=False)
    histories: dict[str, dict[str, list[tuple[int, int, float]]]] = {}
    for run in client.search_runs([e.experiment_id for e in client.search_experiments()], max_results=5000):
        histories[run.info.run_id] = {
            key: [(m.step, m.timestamp, m.value) for m in client.get_metric_history(run.info.run_id, key)]
            for key in run.data.metrics
        }
    save("mlflow/metric-history.json", histories)
    versions = [dict(v) for v in client.search_model_versions()]
    save("mlflow/model-versions.json", versions)
    save("mlflow/registered-models.json", [dict(m) for m in client.search_registered_models()])
    for v in versions:
        if run_id := v.get("tags", {}).get(GATE_RUN_TAG):
            dst = OUT / f"mlflow/gate/{v['name']}-v{v['version']}"
            dst.mkdir(parents=True, exist_ok=True)
            mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="gate", dst_path=str(dst))


def kubernetes() -> None:
    """The Ray objects, pods and events as they stand at the end."""
    (OUT / "kubernetes").mkdir(parents=True, exist_ok=True)
    for name, args in (
        ("ray-crs.yaml", ["get", "rayjobs,rayclusters,rayservices", "-A", "-o", "yaml"]),
        ("pods.txt", ["get", "pods", "-A", "-o", "wide"]),
        ("events.txt", ["get", "events", "-A", "--sort-by=.lastTimestamp"]),
    ):
        cmd = ["kubectl", "--context", "kind-modelport", *args]
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603 - fixed command
        (OUT / "kubernetes" / name).write_text(out.stdout + out.stderr)


def screenshots() -> None:
    """Each modelport Grafana dashboard over the last 3 hours, dark and light."""
    from playwright.sync_api import sync_playwright

    (OUT / "grafana").mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_context(
            viewport={"width": 1600, "height": 1000},
            http_credentials={"username": "admin", "password": os.environ["MODELPORT_GRAFANA_PASSWORD"]},
        ).new_page()
        for uid in DASHBOARDS:
            for theme in ("dark", "light"):
                page.goto(f"{GRAFANA}/d/modelport-{uid}?orgId=1&from=now-3h&to=now&kiosk&theme={theme}")
                page.wait_for_load_state("networkidle")
                page.wait_for_timeout(5000)  # panels draw after their queries return
                page.screenshot(path=str(OUT / f"grafana/{uid}-{theme}.png"), full_page=True)
        browser.close()


def main() -> int:
    """Run every part; exit 1 if any failed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=6.0, help="Prometheus range to save, ending now")
    parser.add_argument("--screenshots", action="store_true", help="also screenshot the Grafana dashboards")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    parts: list[tuple[str, Callable[[], None]]] = [
        ("prometheus", lambda: prometheus(args.hours)),
        ("alertmanager", lambda: save("alertmanager-alerts.json", get_json(f"{ALERTMANAGER}/api/v2/alerts"))),
        ("airflow", airflow),
        ("mlflow", mlflow_records),
        ("kubernetes", kubernetes),
    ]
    if args.screenshots:
        parts.append(("screenshots", screenshots))
    failed = 0
    for name, part in parts:
        try:
            part()
            print(f"collect: {name} saved")
        except Exception:
            failed += 1
            with (OUT / "errors.txt").open("a") as errors:
                errors.write(f"== {name}\n{traceback.format_exc()}\n")
            print(f"collect: {name} FAILED (results/errors.txt)", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
