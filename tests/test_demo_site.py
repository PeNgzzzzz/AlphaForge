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
        "app.js", "backtest.js", "chart.js", "trades.js", "ledger.js", "research.js", "ui.js",
        "walk.json", "ledger.json", "research.json",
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


def test_reference_cash_and_net_nav_follow_separate_paths() -> None:
    walk, ledger = snapshot("walk.json"), snapshot("ledger.json")
    previous = walk["windows"][0]["train_end"]
    cash = gross = net = 1.0
    idle = 0
    for day, saved in zip(ledger["daily"], walk["daily"], strict=True):
        assert day["price_date"] == previous < day["date"] == saved["date"]
        assert day["fold_index"] == saved["fold_index"]
        assert (day["opening_cash"], day["opening_nav"]) == (cash, gross)
        trades = [t for t in walk["trades"] if t["date"] == day["date"]]
        weights = [t["trade_weight"] for t in trades]
        sales = gross * sum(-w for w in weights if w < 0)
        buys = gross * sum(w for w in weights if w > 0)
        assert day["sales"] == pytest.approx(sales, abs=1e-12)
        assert day["purchases"] == pytest.approx(buys, abs=1e-12)
        assert day["settlement_cash"] == day["market_impact_cost"] == day["borrow_cost"] == 0
        assert day["closing_cash"] == pytest.approx(cash + sales - buys, abs=1e-12)
        assert day["turnover"] == pytest.approx((sales + buys) / gross, abs=1e-12)
        for fee in ("commission_cost", "slippage_cost"):
            assert day[fee] == pytest.approx(sum(t[fee] for t in trades), abs=1e-12)
        cost = day["commission_cost"] + day["slippage_cost"]
        assert day["transaction_cost"] == pytest.approx(cost, abs=1e-12)
        assert day["net_return"] == pytest.approx(day["gross_return"] - cost, abs=1e-12)
        assert day["gross_nav"] == pytest.approx(gross * (1 + day["gross_return"]), abs=1e-12)
        assert day["gross_nav"] == day["closing_cash"] + day["closing_inventory"]
        assert day["net_nav"] == pytest.approx(net * (1 + day["net_return"]), abs=1e-12)
        assert day["net_nav"] == pytest.approx(saved["net_nav"], abs=1e-12)
        if not trades:
            idle += 1
            assert day["closing_cash"] == cash
            assert day["turnover"] == day["transaction_cost"] == 0
        previous = day["date"]
        cash, gross, net = day["closing_cash"], day["gross_nav"], day["net_nav"]
    assert idle == 35


def test_reference_positions_link_only_actual_fills_and_carry_marked_weights() -> None:
    walk, ledger = snapshot("walk.json"), snapshot("ledger.json")
    trades = {(t["date"], t["symbol"]): t for t in walk["trades"]}
    weights = dict.fromkeys(("AAPL", "MSFT", "NVDA", "XOM"), 0.0)
    assert len(ledger["positions"]) == 240
    for day in ledger["daily"]:
        rows = [p for p in ledger["positions"] if p["date"] == day["date"]]
        assert [p["symbol"] for p in rows] == list(weights)
        for row in rows:
            key = row["date"], row["symbol"]
            start, fill = row["starting_weight"], row["trade_weight"]
            assert start == pytest.approx(weights[row["symbol"]], abs=1e-12)
            assert row["ending_weight"] == pytest.approx(start + fill, abs=1e-12)
            weights[row["symbol"]] = row["post_return_weight"]
            if fill:
                trade = trades.pop(key)
                assert row["decision_date"] == trade["decision_date"] <= day["price_date"]
                assert fill == trade["trade_weight"]
                assert row["transaction_cost_contribution"] == trade["trading_cost"]
            else:
                assert "decision_date" not in row and row["transaction_cost_contribution"] == 0
        inventory = sum(weights.values()) * day["gross_nav"]
        assert day["closing_inventory"] == pytest.approx(inventory, abs=1e-12)
    assert not trades


def test_march_fourth_uses_the_prior_close_and_all_three_fills() -> None:
    ledger = snapshot("ledger.json")
    day = next(d for d in ledger["daily"] if d["date"] == "2026-03-04")
    fills = [p for p in ledger["positions"] if p["date"] == day["date"] and p["trade_weight"]]
    assert {p["decision_date"] for p in fills} == {"2026-02-27"}
    assert day["price_date"] == "2026-03-03" and day["fold_index"] == 4
    assert {p["symbol"]: p["trade_weight"] > 0 for p in fills} == {
        "AAPL": True, "MSFT": False, "XOM": True,
    }
    assert round(day["sales"], 8) == round(day["purchases"], 8) == 0.16196852
    assert round(day["closing_cash"], 8) == 0
    assert round(day["transaction_cost"] * 10000, 4) == 0.9957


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
