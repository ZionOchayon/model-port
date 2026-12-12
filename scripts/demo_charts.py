"""Charts and numbers from one `make demo` run: SVGs in docs/results/, the table page, two README blocks.

Usage: uv run python scripts/demo_charts.py extract RESULTS_DIR --source TEXT --host TEXT
           (RESULTS_DIR from scripts/collect_results.py; writes docs/results/demo/demo-<date>.json)
       uv run python scripts/demo_charts.py [--check]
           (draw from the newest docs/results/demo/demo-*.json; --check exits 1 when a file differs)
Drawing uses the standard library only, so the charts can be redrawn without a cluster.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/results/demo"
OUT = ROOT / "docs/results"
MODELS = ("image-classifier", "covertype-classifier")
BLOCKS = {
    "findings": ("<!-- findings:start -->", "<!-- findings:end -->"),
    "demo": ("<!-- demo:start -->", "<!-- demo:end -->"),
}

# ---- extract: the run's raw results -> one small JSON ----


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def _series(results: Path, name: str) -> list[dict[str, Any]]:
    return json.loads((results / f"prometheus/{name}.json").read_text())["data"]["result"]


def quantile(q: float, buckets: Sequence[tuple[float, float]]) -> float:
    """`histogram_quantile` over cumulative (upper bound, count) buckets, linear inside a bucket."""
    buckets = sorted(buckets)
    total = buckets[-1][1]
    rank, lower, below = q * total, 0.0, 0.0
    for upper, count in buckets:
        if count >= rank:
            if math.isinf(upper):
                return lower
            return lower + (upper - lower) * (rank - below) / max(count - below, 1e-9)
        lower, below = upper, count
    return lower


def extract(results: Path, source: str, host: str) -> dict[str, Any]:
    """The numbers the charts and README need, from scripts/collect_results.py output."""
    import yaml

    runs = [
        r for r in json.loads((results / "airflow/dag-runs.json").read_text())["dag_runs"] if r["end_date"]
    ]
    t0 = min(_epoch(r["start_date"]) for r in runs)

    def span(dag: str, run_prefix: str = "") -> tuple[float, float]:
        mine = [r for r in runs if r["dag_id"] == dag and r["dag_run_id"].startswith(run_prefix)]
        start = min(_epoch(r["start_date"]) for r in mine)
        return round((start - t0) / 60, 2), round((max(_epoch(r["end_date"]) for r in mine) - t0) / 60, 2)

    timeline = [{"row": "Datasets: ingest and quality checks", "model": None, "span": span("ingest_dataset")}]
    for m in MODELS:
        timeline += [
            {"row": f"{m}: train (own RayJob)", "model": m, "span": span("train_model", f"submit__{m}__")},
            {
                "row": f"{m}: evaluation gate",
                "model": m,
                "span": span("evaluate_and_promote", f"evaluate__{m}__"),
            },
            {
                "row": f"{m}: canary, then champion",
                "model": m,
                "span": span("deploy_candidate", f"deploy__{m}__"),
            },
        ]
    drift_run = next(r for r in runs if r["dag_id"] == "simulate_drift")
    drift_model = drift_run["conf"]["model"]
    timeline += [
        {"row": "Batch day: both champions", "model": None, "span": span("batch_inference", "demo_batch_")},
        {"row": "Drifted traffic, then drift check", "model": drift_model, "span": span("simulate_drift")},
    ]
    alerts = [
        {
            "alert": s["metric"]["alertname"],
            "feature": s["metric"].get("feature"),
            "first_firing_min": round((float(s["values"][0][0]) - t0) / 60, 2),
        }
        for s in _series(results, "ALERTS")
        if s["metric"].get("alertstate") == "firing" and s["metric"].get("model") == drift_model
    ]

    with (results / "mlflow/runs.csv").open(newline="") as f:
        run_rows = list(csv.DictReader(f))
    histories = json.loads((results / "mlflow/metric-history.json").read_text())
    training = {}
    for row in run_rows:
        if row["tags.mlflow.runName"].startswith("train-"):
            metric = "loss" if "loss" in histories[row["run_id"]] else "train-mlogloss"
            points = sorted(histories[row["run_id"]][metric])
            training[row["tags.modelport.model"]] = {
                "metric": metric,
                "values": [round(p[2], 4) for p in points],
            }

    gate = {}
    for m in MODELS:
        report = json.loads((results / f"mlflow/gate/{m}-v1/gate/report.json").read_text())
        spec = yaml.safe_load((ROOT / f"examples/models/{m}/model.yaml").read_text())
        gate[m] = {
            "metric": report["metric_name"],
            "value": round(report["metric"], 4),
            "min_absolute": spec["evaluation"]["min_absolute"],
            "per_class": {k: round(v, 4) for k, v in report["per_class"].items()},
            "n_samples": report["n_samples"],
            "latency_ms_median": round(report["latency_ms_median"], 1),
            "latency_batch_size": report["latency_batch_size"],
        }

    serving: dict[str, dict[str, float]] = {}
    for m in MODELS:
        buckets: dict[float, float] = {}
        for s in _series(results, "ray_serve_http_request_latency_ms_bucket"):
            if s["metric"].get("application") == m and s["metric"].get("method") == "POST":
                le = float(s["metric"]["le"])
                buckets[le] = buckets.get(le, 0.0) + float(s["values"][-1][1])
        codes: dict[str, float] = {}
        for s in _series(results, "ray_serve_http_request_latency_ms_count"):
            if s["metric"].get("application") == m and s["metric"].get("method") == "POST":
                code = s["metric"]["status_code"]
                codes[code] = codes.get(code, 0.0) + float(s["values"][-1][1])
        pairs = list(buckets.items())
        serving[m] = {
            "requests": int(sum(codes.values())),
            "errors": int(sum(v for c, v in codes.items() if not c.startswith("2"))),
            "p50_ms": round(quantile(0.5, pairs), 1),
            "p95_ms": round(quantile(0.95, pairs), 1),
        }

    jobs = {
        m: {
            s["metric"]["kind"]: float(s["values"][-1][1])
            for s in _series(results, "modelport_job_duration_seconds")
            if s["metric"]["model"] == m
        }
        for m in MODELS
    }
    psi = {
        s["metric"]["feature"]: round(float(s["values"][-1][1]), 4)
        for s in _series(results, "modelport_psi")
        if s["metric"]["model"] == drift_model
    }
    thresholds = {
        s["metric"]["level"]: float(s["values"][-1][1])
        for s in _series(results, "modelport_psi_threshold")
        if s["metric"]["model"] == drift_model
    }
    verify = (results / "verify.log").read_text().splitlines()
    return {
        "source": source,
        "host": host,
        "date": datetime.fromtimestamp(t0).strftime("%Y-%m-%d"),
        "demo_minutes": round(max(row["span"][1] for row in timeline), 1),
        "checks": [line.split()[1] for line in verify if line.startswith("PASS ")],
        "failed_checks": [line.split()[1] for line in verify if line.startswith("FAIL ")],
        "timeline": timeline,
        "alerts": alerts,
        "training": training,
        "gate": gate,
        "serving": serving,
        "jobs_s": jobs,
        "drift": {
            "model": drift_model,
            "perturbation": drift_run["conf"]["perturbation"],
            "minutes": drift_run["conf"]["duration_minutes"],
            "psi": psi,
            "thresholds": thresholds,
        },
    }


# ---- draw: the JSON -> SVG ----

STYLE = """<style>
svg{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;
--s1:#257de0;--s2:#f47230;--s0:#8c8c8c;--warn:#fbb315;--crit:#dc3c3d}
@media (prefers-color-scheme:dark){svg{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;
--axis:#474747;--s1:#338ced;--s2:#e76624;--s0:#7a7a7a}}
text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:12px;fill:var(--ink2)}
.title{font-size:15px;font-weight:600;fill:var(--ink)}.ink{fill:var(--ink)}.num{font-variant-numeric:tabular-nums}
.bg{fill:var(--surface)}.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.s0{fill:var(--s0)}.s1{fill:var(--s1)}.s2{fill:var(--s2)}.l1{stroke:var(--s1)}.l2{stroke:var(--s2)}
.halo{paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}
.warn{stroke:var(--warn)}.crit{stroke:var(--crit)}.ref{stroke:var(--ink2)}
</style>"""
SERIES = {MODELS[0]: "1", MODELS[1]: "2", None: "0"}


def _svg(width: int, height: int, title: str, desc: str, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            STYLE,
            f'<rect class="bg" width="{width}" height="{height}" rx="8"/>',
            *body,
            "</svg>",
            "",
        ]
    )


def _text(x: float, y: float, s: str, cls: str = "", anchor: str = "start") -> str:
    klass = f' class="{cls}"' if cls else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{klass}>{escape(s)}</text>'


def _line(cls: str, x1: float, x2: float, y1: float, y2: float, extra: str = "") -> str:
    return f'<line class="{cls}"{extra} x1="{x1:.1f}" x2="{x2:.1f}" y1="{y1:.1f}" y2="{y2:.1f}"/>'


def _hbar(x: float, y: float, w: float, h: float, cls: str, tip: str) -> str:
    """A horizontal bar, square at its baseline (left), 4 px rounded at its data end."""
    r = min(4.0, w / 2, h / 2)
    if w <= 0.5:
        path = f"M{x:.1f},{y:.1f}h0.5v{h:.1f}h-0.5z"
    else:
        path = (
            f"M{x:.1f},{y:.1f}h{w - r:.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}v{h - 2 * r:.1f}"
            f"a{r:.1f},{r:.1f} 0 0 1 -{r:.1f},{r:.1f}h-{w - r:.1f}z"
        )
    return f'<path class="{cls}" d="{path}"><title>{escape(tip)}</title></path>'


def _ticks(top: float) -> list[float]:
    step = next(s for s in (0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20) if top / s <= 6)
    return [i * step for i in range(int(top / step + 1e-9) + 1)]


def timeline_svg(d: dict[str, Any]) -> str:
    """When each stage of the demo ran, one row per stage, minutes since the first DAG run."""
    rows, label_w, plot_w, row_h = d["timeline"], 250, 470, 30
    top = 58
    height = top + row_h * len(rows) + 50
    end = math.ceil(d["demo_minutes"] / 10) * 10
    x = lambda minutes: label_w + plot_w * minutes / end  # noqa: E731
    body = [
        _text(16, 26, f"make demo, {d['demo_minutes']:.0f} minutes end to end", "title"),
        _text(16, 44, f"{d['source']}; {d['host']}"),
    ]
    for t in range(0, end + 1, 10):
        body.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{height - 40}"/>')
        body.append(_text(x(t), height - 24, f"{t}", "num", "middle"))
    body.append(_text(label_w + plot_w / 2, height - 8, "minutes since the first DAG run", "", "middle"))
    for i, row in enumerate(rows):
        y = top + i * row_h
        start, stop = row["span"]
        minutes = stop - start
        body.append(_text(16, y + 15, row["row"], "ink"))
        tip = f"{row['row']}: {start:.1f}-{stop:.1f} min ({minutes:.1f} min)"
        body.append(_hbar(x(start), y + 4, max(x(stop) - x(start), 1.0), 14, f"s{SERIES[row['model']]}", tip))
        label = f"{minutes:.1f} min" if minutes >= 1 else f"{minutes * 60:.0f} s"
        lx, anchor = x(stop) + 6, "start"
        if any(lx <= x(a["first_firing_min"]) <= lx + 7 * len(label) for a in d["alerts"]):
            lx, anchor = x(start) - 6, "end"  # keep the label clear of the alert line
        body.append(_text(lx, y + 15, label, "num", anchor))
    for a in d["alerts"]:
        if a["alert"].endswith("Critical"):
            ax = x(a["first_firing_min"])
            body.append(
                f'<line class="crit" stroke-width="2" stroke-dasharray="4 3" x1="{ax:.1f}" x2="{ax:.1f}" '
                f'y1="{top - 6}" y2="{height - 40}"/>'
            )
            body.append(_text(ax - 6, top - 12, f"{a['alert']} fires", "ink", "end"))
    desc = "; ".join(f"{r['row']} {r['span'][0]:.1f}-{r['span'][1]:.1f} min" for r in rows)
    return _svg(label_w + plot_w + 70, height, "Timeline of one make demo run", desc, body)


def training_svg(d: dict[str, Any]) -> str:
    """Training loss per epoch (boosting round for XGBoost), one panel per model."""
    panel_w, panel_h, left, top = 340, 190, 52, 86
    body = [
        _text(16, 26, "Training loss per epoch", "title"),
        _text(16, 44, "Each model trains on its own RayJob cluster with 2 workers; lower is better."),
    ]
    for p, m in enumerate(MODELS):
        t = d["training"][m]
        values = t["values"]
        ox = 16 + p * (panel_w + 40)
        ymax = max(values) * 1.1
        ticks = _ticks(ymax)
        ymax = ticks[-1] if ticks[-1] >= max(values) else ymax

        def px(i: int, ox: float = ox, n: int = len(values)) -> float:
            return ox + left + (panel_w - left - 10) * i / max(n - 1, 1)

        def py(v: float, ymax: float = ymax) -> float:
            return top + panel_h * (1 - v / ymax)

        body.append(_text(ox, top - 14, f"{m} ({t['metric']})", "ink"))
        for tv in ticks:
            body.append(_line("grid", ox + left, ox + panel_w - 10, py(tv), py(tv)))
            body.append(_text(ox + left - 6, py(tv) + 4, f"{tv:g}", "num", "end"))
        body.append(_line("axis", ox + left, ox + panel_w - 10, top + panel_h, top + panel_h))
        for i in range(len(values)):
            if (i + 1) in (1, len(values)) or (i + 1) % (5 if len(values) > 12 else 1) == 0:
                body.append(_text(px(i), top + panel_h + 16, str(i + 1), "num", "middle"))
        pts = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(values))
        k = SERIES[m]
        body.append(
            f'<polyline class="l{k}" fill="none" stroke-width="2" stroke-linejoin="round" points="{pts}">'
            f"<title>{escape(m)}: {escape(', '.join(f'{v:g}' for v in values))}</title></polyline>"
        )
        body.append(f'<circle class="s{k}" cx="{px(len(values) - 1):.1f}" cy="{py(values[-1]):.1f}" r="4"/>')
        body.append(_text(px(len(values) - 1), py(values[-1]) - 10, f"{values[-1]:.3g}", "ink num", "end"))
        body.append(
            _text(
                ox + left + (panel_w - left) / 2,
                top + panel_h + 34,
                "epoch" if p == 0 else "boosting round",
                "",
                "middle",
            )
        )
    desc = "; ".join(
        f"{m}: {d['training'][m]['metric']} from {d['training'][m]['values'][0]:g} to "
        f"{d['training'][m]['values'][-1]:g} over {len(d['training'][m]['values'])} epochs"
        for m in MODELS
    )
    return _svg(16 + 2 * panel_w + 40 + 16, top + panel_h + 50, "Training loss per epoch", desc, body)


def gate_svg(d: dict[str, Any]) -> str:
    """F1 per class on the validation set, with the model's macro F1 and the gate's minimum."""
    label_w, plot_w, row_h, top = 150, 230, 22, 86
    n = max(len(d["gate"][m]["per_class"]) for m in MODELS)
    height = top + n * row_h + 60
    body = [
        _text(16, 26, "Evaluation gate: F1 per class on the validation set", "title"),
        _text(
            16,
            44,
            "A version is promoted when its macro F1 clears the minimum; per-class drop rules apply from v2.",
        ),
    ]
    for p, m in enumerate(MODELS):
        g = d["gate"][m]
        ox = 16 + p * (label_w + plot_w + 50)

        def x(v: float, ox: float = ox) -> float:
            return ox + label_w + plot_w * v

        k = SERIES[m]
        body.append(_text(ox, top - 10, f"{m}: macro F1 {g['value']:.2f} (n = {g['n_samples']})", "ink"))
        classes = sorted(g["per_class"].items(), key=lambda kv: -kv[1])
        bottom = top + len(classes) * row_h
        for tv in (0, 0.5, 1.0):
            body.append(f'<line class="grid" x1="{x(tv):.1f}" x2="{x(tv):.1f}" y1="{top}" y2="{bottom}"/>')
            body.append(_text(x(tv), bottom + 16, f"{tv:g}", "num", "middle"))
        for v, cls, dash, label, dy in (
            (g["value"], "ref", "", f"macro {g['value']:.2f}", 32),
            (g["min_absolute"], "crit", ' stroke-dasharray="4 3"', f"gate min {g['min_absolute']:.2f}", 46),
        ):
            body.append(_line(cls, x(v), x(v), top - 2, bottom + 4, f' stroke-width="1.5"{dash}'))
            body.append(_text(x(v), bottom + dy - 2, label, "ink", "middle"))
        for i, (name, v) in enumerate(classes):
            y = top + i * row_h
            body.append(_text(ox + label_w - 8, y + 15, name, "", "end"))
            body.append(_hbar(x(0), y + 5, plot_w * v, 13, f"s{k}", f"{name}: F1 {v:.3f}"))
            body.append(_text(x(v) + 5, y + 15, f"{v:.2f}", "num halo"))
    desc = "; ".join(
        f"{m}: macro F1 {d['gate'][m]['value']:.2f}, gate minimum {d['gate'][m]['min_absolute']:.2f}, "
        + ", ".join(f"{c} {v:.2f}" for c, v in d["gate"][m]["per_class"].items())
        for m in MODELS
    )
    return _svg(16 + 2 * (label_w + plot_w + 50), height, "F1 per class at the evaluation gate", desc, body)


def drift_svg(d: dict[str, Any]) -> str:
    """PSI per monitored feature after the drifted traffic, against the warning and critical thresholds."""
    dr = d["drift"]
    label_w, plot_w, row_h, top = 140, 420, 28, 70
    items = sorted(dr["psi"].items(), key=lambda kv: -kv[1])
    xmax = max(max(dr["psi"].values()), dr["thresholds"]["critical"]) * 1.2
    ticks = _ticks(xmax)
    xmax = ticks[-1]
    x = lambda v: label_w + 16 + plot_w * v / xmax  # noqa: E731
    bottom = top + len(items) * row_h
    k = SERIES[dr["model"]]
    body = [
        _text(
            16,
            26,
            f"Drift: {dr['minutes']} minutes of '{dr['perturbation']}' images sent to {dr['model']}",
            "title",
        ),
        _text(
            16,
            44,
            "PSI of each monitored feature against the training baseline (drift_check after the traffic).",
        ),
    ]
    for tv in ticks:
        body.append(f'<line class="grid" x1="{x(tv):.1f}" x2="{x(tv):.1f}" y1="{top}" y2="{bottom}"/>')
        body.append(_text(x(tv), bottom + 16, f"{tv:g}", "num", "middle"))
    for i, (name, v) in enumerate(items):
        y = top + i * row_h
        body.append(_text(label_w + 8, y + 18, name, "", "end"))
        body.append(_hbar(x(0), y + 7, plot_w * v / xmax, 14, f"s{k}", f"{name}: PSI {v:.4f}"))
        body.append(_text(x(v) + 5, y + 18, f"{v:.2f}", "num halo"))
    for level, cls in (("warning", "warn"), ("critical", "crit")):
        v = dr["thresholds"][level]
        body.append(_line(cls, x(v), x(v), top - 4, bottom, ' stroke-width="2" stroke-dasharray="4 3"'))
        body.append(_text(x(v), top - 8, f"{level} {v:g}", "ink", "middle"))
    fired = ", ".join(f"{a['alert']} ({a['feature']})" for a in d["alerts"])
    body.append(_text(16, bottom + 40, f"Alerts that fired: {fired or 'none'}"))
    desc = (
        f"PSI per feature for {dr['model']}: "
        + ", ".join(f"{n} {v:.3f}" for n, v in items)
        + f"; warning {dr['thresholds']['warning']:g}, critical {dr['thresholds']['critical']:g}"
        + f"; fired: {fired or 'none'}"
    )
    return _svg(
        label_w + plot_w + 80,
        bottom + 56,
        f"PSI per feature after drifted traffic to {dr['model']}",
        desc,
        body,
    )


# ---- text: README blocks and the table page ----


def findings(d: dict[str, Any]) -> str:
    """The Key findings bullets, every number from the demo JSON."""
    img, tab = d["gate"][MODELS[0]], d["gate"][MODELS[1]]
    sv = d["serving"]
    dr = d["drift"]
    crit = next((a for a in d["alerts"] if a["alert"].endswith("Critical")), None)
    drift_end = next(r["span"][1] for r in d["timeline"] if r["row"].startswith("Drifted"))
    (w_img, f_img), (w_tab, f_tab) = (
        min(d["gate"][m]["per_class"].items(), key=lambda kv: kv[1]) for m in MODELS
    )
    s_img, s_tab = sv[MODELS[0]], sv[MODELS[1]]
    checks = len(d["checks"]) + len(d["failed_checks"])
    lines = [
        f"- **One command per model, {d['demo_minutes']:.0f} minutes for the whole demo** on a {d['host']}: "
        "both models trained, gated, sent through a 10-minute canary and promoted, one batch day scored and "
        f"drift detected; `make verify` passed {len(d['checks'])} of {checks} checks.",
        "- **Gate:** the EuroSAT ResNet-18 (from scratch, 10 epochs) reached macro F1 "
        f"{img['value']:.2f} against a minimum of {img['min_absolute']:.2f}; the Covertype XGBoost model "
        f"{tab['value']:.2f} against {tab['min_absolute']:.2f}. Weakest classes: {w_img} ({f_img:.2f}) and "
        f"{w_tab} ({f_tab:.2f}).",
        f"- **Serving:** {s_img['requests'] + s_tab['requests']:,} requests over the run (canary checks "
        "and the drift test), "
        f"{s_img['errors'] + s_tab['errors']} failed; median latency {s_img['p50_ms']:.0f} ms for one image "
        f"and {s_tab['p50_ms']:.0f} ms for one tabular row (Ray Serve, inside the cluster).",
    ]
    if crit:
        top_feature, top_psi = max(dr["psi"].items(), key=lambda kv: kv[1])
        after_s = max(crit["first_firing_min"] - drift_end, 0) * 60
        lines.append(
            f"- **Drift:** {dr['minutes']} minutes of '{dr['perturbation']}' images moved {top_feature} to "
            f"PSI {top_psi:.2f} (critical at {dr['thresholds']['critical']:g}); {crit['alert']} was firing "
            f"{after_s:.0f} s after the traffic ended."
        )
    return "\n".join(lines)


def demo_block(d: dict[str, Any], prefix: str) -> str:
    """The README's demo section: the four charts and a link to the numbers."""
    charts = (
        (
            "demo-timeline.svg",
            "Timeline of one make demo run: ingest, training, gate, canary, batch and drift",
        ),
        ("demo-training.svg", "Training loss per epoch for both example models"),
        (
            "demo-gate.svg",
            "F1 per class at the evaluation gate for both models, with macro F1 and the gate minimum",
        ),
        (
            "demo-drift.svg",
            "PSI per feature after drifted traffic, against the warning and critical thresholds",
        ),
    )
    lines = [f"One `make demo` run ({d['source']}, {d['date']}). Numbers: [demo.md]({prefix}demo.md).", ""]
    lines += [f"![{alt}]({prefix}{name})" for name, alt in charts]
    return "\n".join(lines)


def page(d: dict[str, Any], json_name: str) -> str:
    """docs/results/demo.md: every number behind the charts, as tables."""
    out = [
        "# Demo results",
        "",
        f"One `make demo` and `make verify` run: {d['source']}, {d['date']}, {d['host']}. "
        f"Data: [demo/{json_name}](demo/{json_name}); drawn by `scripts/demo_charts.py`.",
        "",
        f"Checks passed: {', '.join(d['checks'])}."
        + (f" Failed: {', '.join(d['failed_checks'])}." if d["failed_checks"] else ""),
        "",
        "## Timeline",
        "",
        "| Stage | Start min | End min | Minutes |",
        "| --- | --- | --- | --- |",
        *(
            f"| {r['row']} | {r['span'][0]:.1f} | {r['span'][1]:.1f} | {r['span'][1] - r['span'][0]:.1f} |"
            for r in d["timeline"]
        ),
        "",
        "## Models",
        "",
        "| Model | Macro F1 | Gate minimum | Train job s | Eval job s | Batch job s "
        "| Gate latency median ms | Requests | Failed | p50 ms | p95 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in MODELS:
        g, s, j = d["gate"][m], d["serving"][m], d["jobs_s"][m]
        out.append(
            f"| {m} | {g['value']:.3f} | {g['min_absolute']:.2f} | {j.get('train', 0):.0f} "
            f"| {j.get('eval', 0):.0f} | "
            f"{j.get('batch', 0):.0f} | {g['latency_ms_median']:.0f} (batch of {g['latency_batch_size']}) | "
            f"{s['requests']} | {s['errors']} | {s['p50_ms']:.0f} | {s['p95_ms']:.0f} |"
        )
    out += ["", "## F1 per class", ""]
    for m in MODELS:
        out += [f"**{m}**", "", "| Class | F1 |", "| --- | --- |"]
        out += [f"| {c} | {v:.3f} |" for c, v in d["gate"][m]["per_class"].items()]
        out.append("")
    dr = d["drift"]
    out += [
        "## Drift",
        "",
        f"{dr['minutes']} minutes of '{dr['perturbation']}' images sent to {dr['model']}; warning at PSI "
        f"{dr['thresholds']['warning']:g}, critical at {dr['thresholds']['critical']:g}.",
        "",
        "| Feature | PSI |",
        "| --- | --- |",
        *(f"| {n} | {v:.4f} |" for n, v in sorted(dr["psi"].items(), key=lambda kv: -kv[1])),
        "",
        "| Alert | Feature | First firing (min) |",
        "| --- | --- | --- |",
        *(f"| {a['alert']} | {a['feature']} | {a['first_firing_min']:.1f} |" for a in d["alerts"]),
        "",
        "## Training loss",
        "",
    ]
    for m in MODELS:
        t = d["training"][m]
        out.append(f"- {m} ({t['metric']}): {', '.join(f'{v:g}' for v in t['values'])}")
    return "\n".join(out) + "\n"


def replace_block(text: str, name: str, block: str) -> str:
    """`text` with everything between the `name` markers replaced by `block`."""
    start, end = BLOCKS[name]
    if start not in text or end not in text:
        raise ValueError(f"README has no {start} ... {end} block")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{block}\n{end}{tail}"


def expected(readme_text: str) -> dict[Path, str]:
    """Every file the newest demo JSON gives, with its content."""
    newest = sorted(DATA.glob("demo-*.json"))[-1]
    d = json.loads(newest.read_text(encoding="utf-8"))
    text = replace_block(readme_text, "findings", findings(d))
    text = replace_block(text, "demo", demo_block(d, "docs/results/"))
    return {
        OUT / "demo-timeline.svg": timeline_svg(d),
        OUT / "demo-training.svg": training_svg(d),
        OUT / "demo-gate.svg": gate_svg(d),
        OUT / "demo-drift.svg": drift_svg(d),
        OUT / "demo.md": page(d, newest.name),
        ROOT / "README.md": text,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Extract a run's numbers, or draw (or with --check, compare) the charts and README blocks."""
    parser = argparse.ArgumentParser(description="Charts and numbers from one make demo run")
    sub = parser.add_subparsers(dest="cmd")
    ex = sub.add_parser("extract", help="write docs/results/demo/demo-<date>.json from a results folder")
    ex.add_argument("results", type=Path)
    ex.add_argument("--source", required=True, help="where the run ran, e.g. 'GitHub Actions run 123'")
    ex.add_argument("--host", required=True, help="the machine, e.g. 'runner: 4 vCPU, 16 GiB'")
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args(argv)
    if args.cmd == "extract":
        d = extract(args.results, args.source, args.host)
        DATA.mkdir(parents=True, exist_ok=True)
        path = DATA / f"demo-{d['date']}.json"
        path.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"demo_charts: wrote {path.relative_to(ROOT)}")
        return 0
    files = expected((ROOT / "README.md").read_text(encoding="utf-8"))
    if args.check:
        stale = [p for p, want in files.items() if not p.is_file() or p.read_text(encoding="utf-8") != want]
        for p in stale:
            print(
                f"demo_charts: {p.relative_to(ROOT)} is not what the newest demo JSON gives; "
                "run scripts/demo_charts.py"
            )
        return 1 if stale else 0
    for p, content in files.items():
        p.write_text(content, encoding="utf-8", newline="\n")
    print(f"demo_charts: wrote {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
