"""Rebuild the two historical market-cap panels from pinned public snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import quote

import pandas as pd

from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError
from alphaforge.data import cap_prices, load_memberships

if __package__:
    from . import study_sp500_momentum as parent
else:
    import study_sp500_momentum as parent

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROTOCOL = parent.PROTOCOL.with_name("cap_momentum.toml")
PRICES = PROTOCOL.with_name("cap_prices.toml")
LOCK = PROTOCOL.with_suffix(".lock.json")
SUPPLEMENTS = RAW / "sp1000_supplements_2025.csv"
CASH = RAW / "sp1000_cash_2025.csv"
DOLT = "https://www.dolthub.com/api/v1alpha1/post-no-preference/stocks/master?q="


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n", date_format="%Y-%m-%d").encode("utf-8")


def _install(paths: dict[str, Path], tables: dict[str, bytes], expected: dict) -> None:
    for key, data in tables.items():
        path = paths[key]
        if hashlib.sha256(data).hexdigest() != expected[key]:
            raise WorkflowError(f"Revised {path.name}. Use the original data vintage.")
        if path.exists() and parent.original._sha256(path) != expected[key]:
            raise WorkflowError(f"Refusing to replace a different {path.name}.")
    for key, data in tables.items():
        path = paths[key]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)


def _dolt_query(query: str) -> list[dict]:
    """DoltHub may return a query timeout in an otherwise successful HTTP response."""
    for delay in (0, 8, 30):
        time.sleep(delay)
        response = subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "90", DOLT + quote(query, safe="")],
            capture_output=True, check=True,
        )
        data = json.loads(response.stdout)
        if data.get("sql_query") != query:
            raise WorkflowError("DoltHub returned a different query.")
        if data["query_execution_status"] == "Success":
            return data["rows"]
        if "deadline exceeded" not in data.get("query_execution_message", ""):
            break
    raise WorkflowError(f"Incomplete market archive. {data.get('query_execution_message', '')}")


def _dolt_table(table: str, symbols: list[str], days: list[str], vintage: str) -> pd.DataFrame:
    """Batch exact dates and names below the public endpoint's 1,000-row cap."""
    def quoted(values: list[str]) -> str:
        return ",".join(f"'{value}'" for value in values)

    date = "date" if table == "ohlcv" else "ex_date"
    width = 54 if table == "ohlcv" else 133
    span = 18 if table == "ohlcv" else len(days)
    rows = []
    for start in range(0, len(days), span):
        window = days[start:start + span]
        condition = (f"date in ({quoted(window)})" if table == "ohlcv"
                     else f"ex_date between '{window[0]}' and '{window[-1]}'")
        for offset in range(0, len(symbols), width):
            names = quoted(symbols[offset:offset + width])
            query = (f"select * from {table} as of '{vintage}' where {condition} "
                     f"and act_symbol in ({names}) order by act_symbol,{date}")
            rows.extend(_dolt_query(query))
            time.sleep(.7)
    return pd.DataFrame(rows).sort_values(["act_symbol", date])


def _alternate(snapshot: Path, required: pd.DataFrame) -> pd.DataFrame:
    """Project only declared historical rows. The resulting slice has its own lock."""
    prices = pd.read_parquet(
        snapshot, columns=["symbol", "report_date", *cap_prices.PRICES, "volume"],
        filters=[("symbol", "in", sorted(required.act_symbol.unique())),
                 ("report_date", ">=", required.date.min().strftime("%Y-%m-%d")),
                 ("report_date", "<=", required.date.max().strftime("%Y-%m-%d"))],
    ).rename(columns={"report_date": "date", "symbol": "act_symbol"})
    prices["date"] = pd.to_datetime(prices.date)
    return required.drop(columns="scale").merge(
        prices, on=["date", "act_symbol"], how="left", validate="one_to_one",
    )


def pool_symbols(protocol: dict) -> dict[str, set[str]]:
    pools = {}
    for name in ("sp400", "sp600"):
        pool = protocol[name]
        events = load_memberships(PROTOCOL.parent / pool["memberships"])
        pools[name] = set(events.symbol) - set(pool.get("opening_only", []))
    return pools


def adjusted_bars(tables: dict[str, pd.DataFrame], settings: dict) -> pd.DataFrame:
    """Keep nominal prices beside total returns on the same corporate-action basis."""
    def normalized(key: str) -> pd.DataFrame:
        return cap_prices.canonical_tickers(tables[key], settings["aliases"])

    required = read_csv_round_trip(SUPPLEMENTS, parse_dates=["date"])
    bars = cap_prices.combine_quotes(normalized("ohlcv"), tables["supplement"], required)
    conversions = pd.DataFrame(settings["conversions"])
    conversions["date"] = pd.to_datetime(conversions.date)
    split = normalized("split").set_index(cap_prices.KEY)
    overrides = conversions.set_index(cap_prices.KEY)
    combined = pd.concat([split.drop(overrides.index, errors="ignore"), overrides]).reset_index()
    distributions = pd.DataFrame(settings["distributions"])
    distributions["date"] = pd.to_datetime(distributions.date)
    return cap_prices.total_return_quotes(
        bars, normalized("dividend"), combined, read_csv_round_trip(CASH, parse_dates=["date"]),
        exchange=distributions,
    )


def build_tables(
    tables: dict[str, pd.DataFrame], protocol: dict, settings: dict, dates: pd.DatetimeIndex,
) -> dict[str, pd.DataFrame]:
    """Reconcile ticker changes, dollar units and corporate actions before the study."""
    adjusted = adjusted_bars(tables, settings)
    exits = read_csv_round_trip(PROTOCOL.parent / protocol["study"]["exits"])
    return cap_prices.build_cap_inputs(
        adjusted, pool_symbols(protocol), dates, starts=settings["first_quotes"], exits=exits,
    )


def derived_paths(protocol: dict) -> dict[str, Path]:
    paths = {name: PROTOCOL.parent / protocol[name]["data"] for name in ("sp400", "sp600")}
    return {**paths, **{name: PROTOCOL.parent / protocol["study"][name]
                        for name in ("claims", "input_audit")}}


def locked_inputs() -> tuple[dict, dict]:
    """Both entry points verify the same protocol and historical data before use."""
    lock = parse_artifact_json(LOCK.read_bytes())
    for path in [PROTOCOL, PRICES, CASH, SUPPLEMENTS, parent.LOCK, parent.REFERENCE]:
        if parent.original._sha256(path) != lock["files_sha256"][path.name]:
            raise WorkflowError(f"Unrecognized input specification: {path.name}.")
    protocol = parent.original.tomllib.loads(PROTOCOL.read_text(encoding="utf-8"))
    for path in [protocol[key]["memberships"] for key in ("sp400", "sp600")] + [
        protocol["study"]["classifications"], protocol["study"]["exits"],
    ]:
        path = PROTOCOL.parent / path
        if parent.original._sha256(path) != lock["files_sha256"][path.name]:
            raise WorkflowError(f"Changed historical input: {path.name}.")
    return protocol, lock


def _prepare(raw: Path, *, fetch: bool, supplement: Path | None, prices: Path | None = None) -> None:
    protocol, lock = locked_inputs()
    settings = parent.original.tomllib.loads(PRICES.read_text(encoding="utf-8"))
    old = parent._locked_spec()
    if prices is not None:
        parent._inputs(old, prices)
    benchmark = PROTOCOL.parent / old.parent.protocol["paths"]["benchmark"]
    if not benchmark.is_file():
        raise WorkflowError("Missing parent SPY calendar. Supply the S&P 500 snapshot with --prices.")
    if parent.original._sha256(benchmark) != old.parent.lock["inputs_sha256"]["benchmark"]:
        raise WorkflowError("SPY calendar differs from the frozen parent.")
    days = read_csv_round_trip(benchmark).date.tolist()
    exits = read_csv_round_trip(PROTOCOL.parent / protocol["study"]["exits"])
    stocks = set.union(*pool_symbols(protocol).values()) | set(exits.successor.dropna())
    symbols = sorted({s.replace("-", ".") for s in stocks - {"LNWO", "WOLF_NEW"}} | set(settings["aliases"]))
    paths = {key: raw / f"{key}.csv" for key in lock["archive_sha256"]}
    for key, path in paths.items():
        if not path.exists():
            if key == "supplement" and supplement is not None:
                source = _alternate(supplement, read_csv_round_trip(SUPPLEMENTS, parse_dates=["date"]))
            elif key != "supplement" and fetch:
                source = _dolt_table(key, symbols, days, protocol["prices"]["vintage"])
            else:
                raise WorkflowError(f"Missing {path.name}. Supply the archive or use --fetch and --supplement.")
            _install(paths, {key: _csv(source)}, lock["archive_sha256"])
        if parent.original._sha256(path) != lock["archive_sha256"][key]:
            raise WorkflowError(f"Unexpected market archive: {path.name}.")
    tables = {k: read_csv_round_trip(p) for k, p in paths.items()}
    built = build_tables(tables, protocol, settings, pd.DatetimeIndex(days))
    _install(derived_paths(protocol), {k: _csv(v) for k, v in built.items()}, lock["inputs_sha256"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "artifacts" / "cap_inputs" / "raw")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing DoltHub tables with curl.")
    parser.add_argument("--prices", type=Path, help="Parent prices.parquet to prepare the S&P 500 and SPY slices.")
    parser.add_argument("--supplement", type=Path, help="Local US stock_prices.parquet snapshot.")
    args = parser.parse_args()
    _prepare(args.raw_dir, fetch=args.fetch, supplement=args.supplement, prices=args.prices)
    print("Verified the historical market archive and both capitalization panels.")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise SystemExit(f"Preparation stopped. {exc}") from exc
