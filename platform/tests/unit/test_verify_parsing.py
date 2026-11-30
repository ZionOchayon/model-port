import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import verify


def test_parse_checks():
    assert verify.parse_checks("V-01, V-06") == ["V-01", "V-06"]
    with pytest.raises(SystemExit):
        verify.parse_checks("V-99")


def test_default_stage_from_changelog():
    assert verify.default_stage("# Changelog\n\n## [Unreleased]\n\n### Added\n") == "v0.1"
    assert verify.default_stage("## [Unreleased]\n\n## [0.1.0] - 2026-12-01\n") == "v0.1"
    assert verify.default_stage("## [Unreleased]\n\n## [0.2.0] - 2026-12-09\n\n## [0.1.0] - x\n") == "v0.2"


def test_checks_for_stage():
    assert "V-09" not in verify.checks_for_stage("v0.1")
    assert {"V-01", "V-07b", "V-08"} <= set(verify.checks_for_stage("v0.1"))
    assert "V-12" in verify.checks_for_stage("v0.2")


def test_select_checks():
    # make verify after make demo: only what the demo leaves evidence for; Grafana only on full
    demo = verify.select_checks(None, demo=True, stage="v0.3", profile="smoke")
    assert demo == ["V-01", "V-02", "V-04", "V-05", "V-06", "V-07a", "V-14", "V-16"]
    assert verify.select_checks(None, demo=True, stage="v0.3", profile="full") == [*demo, "V-15"]
    assert verify.select_checks(None, demo=False, stage="v0.1", profile="full") == verify.checks_for_stage(
        "v0.1"
    )
    assert verify.select_checks("V-16", demo=True, stage="v0.3", profile="full") == ["V-16"]


def test_zip_matches_folder():
    folder = {"model.py", "model.yaml", "example/input.parquet"}
    entries = ["model/model.py", "model/model.yaml", "model/example/input.parquet"]
    assert verify.zip_extras(entries, folder) == []
    assert verify.zip_extras([*entries, "model/secret.env", "other/x.py"], folder) == [
        "model/secret.env",
        "other/x.py",
    ]


def test_steps_complete():
    assert verify.missing_steps([0, 1], epochs=2) == []
    assert verify.missing_steps([1, 1], epochs=3) == [0, 2]


def test_missing_lineage():
    tags = {"modelport.dataset": "fashion-mnist", "modelport.image": ""}
    missing = verify.missing_lineage(tags)
    assert "modelport.image" in missing
    assert "modelport.code_sha256" in missing
    assert "modelport.dataset" not in missing


def test_report_missing_keys():
    report = {"model": "m", "version": "1", "metric": 0.9}
    assert "latency_ms_median" in verify.report_missing_keys(report)
    assert verify.report_missing_keys({k: 1 for k in verify.REPORT_KEYS}) == []


def test_result_line_format(capsys):
    assert verify.report_results([("V-01", None), ("V-06", "tag modelport.image empty")]) == 1
    out = capsys.readouterr().out
    assert "PASS V-01" in out
    assert "FAIL V-06: tag modelport.image empty" in out


def test_ops_run_state_and_row_hashes():
    import ops
    import pandas as pd

    assert ops.run_state_done("success", "success") is True
    assert ops.run_state_done("running", "success") is False
    with pytest.raises(SystemExit):
        ops.run_state_done("failed", "success")
    a = pd.DataFrame(
        {"x": [1, 2], "prediction": ["p", "q"], "confidence": [0.5, 0.25], "model": "m", "version": "1"}
    )
    b = a.iloc[::-1].reset_index(drop=True)  # same rows, other order
    assert ops.row_hashes(a) == ops.row_hashes(b)
    c = a.assign(confidence=[0.5, 0.26])
    assert ops.row_hashes(a) != ops.row_hashes(c)


def test_clone_tags_keep_lineage_and_drop_decisions():
    import ops

    champion = {
        "modelport.state": "champion",
        "modelport.state_changed_at": "2026-11-29T10:00:00Z",
        "modelport.gate.result": "passed",
        "modelport.gate.reasons": "[]",
        "modelport.canary.result": "passed",
        "modelport.dataset": "fashion-mnist",
        "modelport.dataset_version": "1",
        "modelport.dataset_sha256": "d" * 64,
        "modelport.val_uri": "s3://datasets/fashion-mnist/v1/val.parquet",
        "modelport.code_sha256": "c" * 64,
        "modelport.spec_sha256": "s" * 64,
        "modelport.submission_run_id": "sub-1",
        "modelport.train_run_id": "train-1",
        "modelport.train_rayjob": "train-fashion-classifier-abc",
        "modelport.image": "modelport-ray:dev",
        "modelport.runtime_pip": '["torch==2.15.0"]',
        "modelport.framework": "pytorch",
    }
    tags = ops.clone_tags(champion, champion_version="1", run_id="clone-run", spec_sha256="e" * 64)
    assert tags["modelport.state"] == "registered"
    assert (tags["modelport.train_run_id"], tags["modelport.spec_sha256"]) == ("clone-run", "e" * 64)
    assert tags["modelport.train_rayjob"] == "clone-of-v1"  # never matches the champion's own RayJob
    for key in (
        "dataset",
        "dataset_version",
        "dataset_sha256",
        "val_uri",
        "code_sha256",
        "image",
        "framework",
    ):
        assert tags[f"modelport.{key}"] == champion[f"modelport.{key}"]
    assert tags["modelport.runtime_pip"] == champion["modelport.runtime_pip"]
    assert tags["modelport.submission_run_id"] == "sub-1"
    assert not [k for k in tags if k.startswith(("modelport.gate.", "modelport.canary.", "modelport.state_"))]


def test_snapshot_has_checkpoint():
    import ops

    assert ops.snapshot_has_checkpoint(
        '{"checkpoint_results": [{"checkpoint_dir_name": "checkpoint_2026-11-27_10"}]}'
    )
    assert not ops.snapshot_has_checkpoint('{"checkpoint_results": []}')
    assert not ops.snapshot_has_checkpoint("not json")


def test_resume_evidence():
    assert verify.resume_problems([0, 1, 2, 3], epochs=4, resumed_from=[0, 0, 2, 2]) == []
    assert "logged 2 times" in verify.resume_problems([0, 0, 1, 2, 3], epochs=4, resumed_from=[0, 0, 0, 0])[0]
    assert verify.resume_problems([0, 1, 2, 3], epochs=4, resumed_from=[0, 0, 0, 0]) == [
        "no epoch resumed from a checkpoint (resumed_from stayed 0)"
    ]
    assert verify.resume_problems([0, 1], epochs=4, resumed_from=[0, 1]) == ["epoch steps [2, 3] missing"]


def test_pip_by_app():
    config = """
applications:
  - {name: fashion-classifier, route_prefix: /fashion-classifier}
  - name: fashion-classifier--champion
    runtime_env: {env_vars: {A: b}}
  - name: covertype-classifier--champion
    runtime_env: {pip: {packages: [xgboost==3.4.1], pip_check: false}}
"""
    assert verify.pip_by_app(config) == {
        "fashion-classifier": (),
        "fashion-classifier--champion": (),
        "covertype-classifier--champion": ("xgboost==3.4.1",),
    }


def test_zero_downtime_problems():
    good = {
        "sent": 1500,
        "failed": 0,
        "champion_before": "4",
        "champion_after": "5",
        "promoted_during_load": True,
    }
    assert verify.zero_downtime_problems(good) == []
    bad = {**good, "sent": 120, "failed": 2, "status_counts": {"200": 118, "conn": 2}, "champion_after": "4"}
    assert verify.zero_downtime_problems(bad) == [
        "2 of 120 requests failed ({'200': 118, 'conn': 2})",
        "only 120 requests sent (at least 300)",
        "the champion stayed v4",
    ]
    late = {**good, "promoted_during_load": False}
    assert verify.zero_downtime_problems(late) == ["the promotion finished after the load ended"]


def test_canary_failure_problems():
    tags = {
        "modelport.canary.result": "failed",
        "modelport.canary.reasons": '["error rate 0.480 > max_error_rate 0.010"]',
    }
    aliases = {"champion": "1", "previous": None, "candidate": None}
    ok = {
        "state": "rejected",
        "tags": tags,
        "aliases": aliases,
        "champion_before": "1",
        "apps": ["m", "m--champion"],
        "last_result": 0.0,
    }
    assert verify.canary_failure_problems("m", "2", **ok) == []
    bad = {
        **ok,
        "state": "candidate",
        "tags": {
            "modelport.canary.result": "failed",
            "modelport.canary.reasons": '["only 3 requests (need 50)"]',
        },
        "aliases": {**aliases, "candidate": "2", "champion": "2"},
        "apps": ["m", "m--champion", "m--candidate"],
        "last_result": 1.0,
    }
    assert verify.canary_failure_problems("m", "2", **bad) == [
        "v2 is candidate, not rejected",
        "no error-rate reason: ['only 3 requests (need 50)']",
        "v2 still has the alias candidate, champion",
        "the champion changed from v1 to v2",
        "the RayService still serves m--candidate",
        "modelport_canary_last_result is 1.0 in Prometheus, not 0",
    ]
    absent = {**ok, "last_result": None}
    assert verify.canary_failure_problems("m", "2", **absent) == [
        "modelport_canary_last_result is absent in Prometheus, not 0"
    ]


def test_ops_wait_dag_run_if_exists(monkeypatch):
    import ops

    class Absent:
        def get_run(self, dag_id, run_id):
            return None

    monkeypatch.setattr(ops, "airflow", Absent)
    wait = ["wait-dag-run", "deploy_candidate", "deploy__m__v3"]
    assert ops.main([*wait, "--if-exists", "--timeout", "1"]) == 0
    assert ops.main([*wait, "--timeout", "0"]) != 0


def test_batch_rerun_problems():
    run = {"m": {"rows": 2, "hashes": ["a", "b"]}, "n": {"rows": 1, "hashes": ["c"]}}
    inputs = {"m": 2, "n": 1}
    assert verify.batch_rerun_problems(run, json.loads(json.dumps(run)), inputs) == []
    other = {**run, "n": {"rows": 1, "hashes": ["d"]}}
    assert verify.batch_rerun_problems(run, other, inputs) == ["n: the two runs wrote different predictions"]
    assert verify.batch_rerun_problems(run, run, {"m": 3, "n": 1}) == ["m: 2 predictions for 3 input rows"]
    assert verify.batch_rerun_problems({}, {}, inputs) == ["m: no predictions", "n: no predictions"]


def test_bench_problems(tmp_path):
    (tmp_path / "README.md").write_text("<!-- bench:start -->\nx\n<!-- bench:end -->\n", encoding="utf-8")
    assert verify.bench_problems(tmp_path) == [
        "no docs/results/raw/bench-*.csv (run the bench workflow and commit its results)"
    ]
    raw = tmp_path / "docs/results/raw"
    raw.mkdir(parents=True)
    header = "rep,pattern,startup_s,duration_s,cpu_s,job_id,started_at_utc,host\n"
    lines = [f"{i},{p},1,2,3,j,t,h\n" for p in ("rayjob", "shared", "shared-warm") for i in range(5)]
    (raw / "bench-20260101T000000Z.csv").write_text(header + "".join(lines[:-1]), encoding="utf-8")
    problems = verify.bench_problems(tmp_path)
    import summarize  # on sys.path once verify.bench_problems has run

    assert problems[0] == "bench-20260101T000000Z.csv: shared-warm has 4 rows, not 5"
    assert "stale" in problems[1]
    (raw / "bench-20260101T000000Z.csv").write_text(header + "".join(lines), encoding="utf-8")
    assert summarize.main(["--root", str(tmp_path)]) == 0
    assert verify.bench_problems(tmp_path) == []


def test_dashboard_problems():
    uids = list(verify.DASHBOARDS)
    full = {uid: {1: True, 2: True, 3: True, 4: True} for uid in uids}
    assert verify.dashboard_problems(uids, full) == []
    sparse = {**full, "modelport-models": {1: True, 2: False, 3: False, 4: True}}
    assert verify.dashboard_problems([*uids[:3], "other"], sparse) == [
        "dashboards in folder modelport: "
        "['modelport-models', 'modelport-platform', 'modelport-serving', 'other']",
        "modelport-models: 2 of 4 panels have data (need 75%)",
    ]
    allowed = {**full, "modelport-platform": {1: False, 10: False, 11: False, 12: False, 2: True}}
    assert verify.dashboard_problems(uids, allowed) == []  # panels expected to be empty on a healthy stack


def test_alertmanager_lists_alert():
    alerts = [
        {"labels": {"alertname": "ModelDriftCritical", "model": "m"}, "status": {"state": "active"}},
        {"labels": {"alertname": "ModelDriftCritical", "model": "n"}, "status": {"state": "suppressed"}},
    ]
    assert verify.alertmanager_lists(alerts, "ModelDriftCritical", "m")
    assert not verify.alertmanager_lists(alerts, "ModelDriftCritical", "n")
    assert not verify.alertmanager_lists(alerts, "CanaryFailed", "m")
