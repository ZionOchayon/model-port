import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import demo_charts


def test_quantile_interpolates_inside_the_bucket():
    buckets = [(10.0, 0.0), (20.0, 50.0), (50.0, 100.0), (float("inf"), 100.0)]
    assert demo_charts.quantile(0.5, buckets) == pytest.approx(20.0)
    assert demo_charts.quantile(0.25, buckets) == pytest.approx(15.0)
    assert demo_charts.quantile(0.95, buckets) == pytest.approx(47.0)


def test_quantile_in_the_open_bucket_is_its_lower_bound():
    assert demo_charts.quantile(0.99, [(10.0, 50.0), (float("inf"), 100.0)]) == 10.0


def test_replace_block_keeps_the_text_around_it():
    start, end = demo_charts.BLOCKS["demo"]
    text = f"a\n{start}\nold\n{end}\nb\n"
    assert demo_charts.replace_block(text, "demo", "new") == f"a\n{start}\nnew\n{end}\nb\n"
    with pytest.raises(ValueError, match="no"):
        demo_charts.replace_block("a\n", "demo", "new")


def test_committed_charts_match_the_newest_demo_json():
    assert demo_charts.main(["--check"]) == 0
