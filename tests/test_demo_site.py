"""Offline contracts for the read-only Pages snapshots and their public sources."""

import json
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def snapshot(name: str) -> dict:
    return json.loads((SITE / name).read_text(encoding="utf-8"))


def test_website_contains_only_the_public_bundle() -> None:
    assets = {
        ".nojekyll", "index.html", "mark.svg", "style.css", "public-sans.woff2", "OFL.txt",
        "app.js", "backtest.js", "chart.js", "trades.js", "research.js", "ui.js",
        "walk.json", "research.json",
    }
    assert {p.name for p in SITE.iterdir() if p.name != ".DS_Store"} == assets
    for name in assets:
        path = SITE / name
        assert path.is_file() and not path.is_symlink()
        if path.suffix == ".woff2":
            continue
        source = path.read_text(encoding="utf-8")
        # Pages serves this project under a path prefix, including during local previews.
        for target in re.findall(r'(?:src=|href=|from |url\()"([^"]+)"', source):
            if not target.startswith(("#", "https://", "$")):
                assert target.startswith("./") and target[2:] in assets, target


def test_export_rejects_nonfinite_or_unexpected_public_fields(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_demo

    source = tmp_path / "input.csv"
    source.write_text("symbol,trading_cost,extra\nAAPL,0.0001,private\n", encoding="utf-8")
    assert export_demo._rows(source, "symbol trading_cost", 1) == [
        {"symbol": "AAPL", "trading_cost": 0.0001}
    ]
    with pytest.raises(ValueError, match="Expected 2 rows"):
        export_demo._rows(source, "symbol", 2)
    for data in ("AAPL,nan", "AAPL,inf", "unknown,0.0"):
        source.write_text(f"symbol,trading_cost\n{data}\n", encoding="utf-8")
        with pytest.raises(ValueError):
            export_demo._rows(source, "symbol trading_cost", 1)


def test_window_details_use_training_scores_and_unfiltered_costs() -> None:
    report = snapshot("walk.json")
    previous = None
    for window in report["windows"]:
        index = window["fold_index"]
        scores = [r for r in report["scores"] if r["fold_index"] == index]
        assert {r["parameter_value"] for r in scores} == {5, 10, 20}
        winner = max(scores, key=lambda r: r["train_selection_score"])
        assert winner["parameter_value"] == window["selected_parameter_value"]
        days = [d for d in report["daily"] if d["fold_index"] == index]
        assert len(days) == 6
        assert window["train_end"] < days[0]["date"] == window["test_start"]
        assert days[-1]["date"] == window["test_end"]
        if previous is not None and previous != window["selected_parameter_value"]:
            assert days[0]["turnover_budget_remaining_before"] == days[0]["turnover"] == 0
        previous = window["selected_parameter_value"]
        assert sum(d["trading_cost"] for d in days) == pytest.approx(window["test_transaction_cost"])
        for day in days:
            trades = [r for r in report["trades"] if r["date"] == day["date"]]
            assert sum(t["trading_cost"] for t in trades) == pytest.approx(day["trading_cost"])
            assert sum(abs(t["trade_weight"]) for t in trades) == pytest.approx(day["turnover"])
            for trade in trades:
                assert trade["fold_index"] == index
                assert trade["decision_date"] < day["date"]
                assert trade["trading_cost"] == pytest.approx(abs(trade["trade_weight"]) * .0003)


def test_historical_portfolios_match_the_published_calendar_and_baselines() -> None:
    data = snapshot("research.json")
    portfolios = {r["portfolio"]: r for r in data["overall"]}
    assert set(portfolios) == {"walk_forward", "equal_weight", "fixed_5", "fixed_10", "fixed_20"}
    assert len(data["yearly"]) == 20
    for portfolio, row in portfolios.items():
        years = [r for r in data["yearly"] if r["portfolio"] == portfolio]
        assert [r["periods"] for r in years] == [252, 251, 250, 249]
        assert [r["start"][:4] for r in years] == ["2021", "2022", "2023", "2024"]
        assert row["periods"] == 1002 and row["end"] == "2024-12-26"
        wealth = 1.0
        for year in years:
            wealth *= 1 + year["cumulative_return"]
        assert wealth - 1 == pytest.approx(row["cumulative_return"])
        assert sum(r["total_transaction_cost"] for r in years) == pytest.approx(row["total_transaction_cost"])
    rolling = portfolios["walk_forward"]["cumulative_return"]
    assert round(100 * (rolling - portfolios["equal_weight"]["cumulative_return"]), 2) == -23.70
    assert round(100 * (rolling - portfolios["fixed_20"]["cumulative_return"]), 2) == -17.53


def test_holdout_intervals_match_both_public_study_tables() -> None:
    rows = snapshot("research.json")["signals"]
    guide = ROOT / "docs/research"
    prior = (guide / "inference.md").read_text(encoding="utf-8")
    holdout = (guide / "holdout.md").read_text(encoding="utf-8")
    assert len(rows) == 4
    assert {(r["rule"], r["metric"]) for r in rows} == {
        (rule, metric) for rule in ("fixed_20", "rolling") for metric in ("rank_ic", "spread")
    }
    assert sum(r["observed_prior"] < 0 and r["observed"] < 0 for r in rows) == 1
    for row in rows:
        assert (row["delay"], row["horizon"], row["origins_prior"], row["origins"]) == (1, 5, 982, 172)
        assert row["boot_holm"] == row["perm_holm"] == 1
        for suffix, page in [("_prior", prior), ("", holdout)]:
            low, high = row["boot_low" + suffix], row["boot_high" + suffix]
            assert low < 0 < high
            values = [row["observed" + suffix], low, high]
            if row["metric"] == "spread":
                labels = [f"{n * 10000:+.2f}" for n in values]
            else:
                labels = [f"{n:+.5f}" for n in values]
            evidence = f"| {labels[0]} | [{labels[1]}, {labels[2]}] |"
            assert evidence.replace("-", "−") in page
