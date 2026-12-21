"""Project an independent, pinned closing-price archive onto the frozen sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

import pandas as pd

from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

if __package__:
    from . import prepare_cap_inputs as dolt
    from . import study_cap_replication as parent
else:
    import prepare_cap_inputs as dolt
    import study_cap_replication as parent

ROOT = parent.prepare.ROOT
RAW = ROOT / "data" / "raw" / "cap_source_check"
CACHE = ROOT / "artifacts" / "cap_source_check_inputs"
LOCK = parent.CONFIG / "cap_source_check.lock.json"
REFERENCE = parent.CONFIG / "cap_source_check_reference.json"
EXTRA = {"GLIBA", "GLIBP", "SPNV", "BRSWQ", "PESX", "DFODQ"}


def inputs() -> tuple[dict, dict, parent.Plan]:
    lock = parse_artifact_json(LOCK.read_bytes())
    for name, digest in lock["files"].items():
        parent.prepare.require_file(ROOT / name, digest)
    study = parent._toml("cap_source_check")
    rules = study["study"]
    parent.prepare.require_file(parent.prepare.LOCK, rules["parent_lock_sha256"])
    parent.prepare.require_file(parent.REFERENCE, rules["parent_reference_sha256"])
    plan = parent.load_plan()
    if rules["parent"] != plan.lock["study_id"] or lock["study_id"] != rules["id"]:
        raise WorkflowError("Cross-check and replication protocols differ.")
    return lock, study, plan


def batches(year: int, dates: list[str], symbols: list[str], vintage: str):
    """At most 980 possible keys per request, below the 1,000-row limit."""
    def quoted(items: list[str]) -> str:
        return ",".join(f"'{item}'" for item in items)

    if (
        not re.fullmatch(r"[0-9a-z]+", vintage) or not symbols or not dates
        or any(not re.fullmatch(r"[A-Za-z0-9.\-]+", name) for name in symbols)
        or any(not re.fullmatch(rf"{year}-\d\d-\d\d", date) for date in dates)
        or dates != sorted(set(dates)) or symbols != sorted(set(symbols))
    ):
        raise WorkflowError("Invalid price archive keys.")
    for offset in range(0, len(dates), 20):
        days = dates[offset:offset + 20]
        for position in range(0, len(symbols), 49):
            names = symbols[position:position + 49]
            query = (
                f"select date,act_symbol,close,volume from ohlcv as of '{vintage}' "
                f"where date in ({quoted(days)}) and act_symbol in ({quoted(names)}) order by act_symbol,date"
            )
            yield f"{year}_{offset:03}_{position:04}.json", query, days, names


def projection(queries, directory: Path | None) -> pd.DataFrame:
    """Resume long downloads by query. An explicit response directory stays read-only."""
    parts = []
    cache = directory if directory is not None else CACHE / "evidence" / "responses"
    for name, query, days, tickers in queries:
        path = cache / name
        if directory is None and not path.exists():
            records = dolt._dolt_query(query)
            # _dolt_query already checks both the echoed SQL and response status.
            cache.mkdir(parents=True, exist_ok=True)
            packet = {"sql_query": query, "query_execution_status": "Success", "rows": records}
            with path.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(packet))
            time.sleep(.75)
        else:
            data = parse_artifact_json(path.read_bytes())
            if data.get("sql_query") != query or data.get("query_execution_status") != "Success":
                raise WorkflowError(f"Unexpected historical query response in {name}.")
            records = data["rows"]
        if not isinstance(records, list):
            raise WorkflowError(f"Invalid historical rows in {name}.")
        if not records:
            continue
        frame = pd.DataFrame(records).rename(columns={"act_symbol": "symbol", "close": "dollars"})
        if (
            set(frame) != {"symbol", "date", "dollars", "volume"}
            or not frame.date.isin(days).all() or not frame.symbol.isin(tickers).all()
            or frame.duplicated(["date", "symbol"]).any() or frame.isna().any().any()
        ):
            raise WorkflowError(f"Unmatched or duplicate archive key in {name}.")
        parts.append(frame[["date", "symbol", "dollars", "volume"]])
    if not parts:
        raise WorkflowError("No alternate prices in archive.")
    return pd.concat(parts, ignore_index=True).sort_values(["symbol", "date"], ignore_index=True)


def queries(plan: parent.Plan, vintage: str):
    mapping = read_csv_round_trip(parent.RAW / "securities.csv")
    for year in plan.protocol["study"]["years"]:
        dates = parent.load_year(plan, year).dates.strftime("%Y-%m-%d").tolist()
        selected = mapping.loc[mapping.year.eq(year) & mapping.role.isin(["index", "delivery"])]
        yield from batches(year, dates, sorted(set(selected.symbol) | EXTRA), vintage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="Query the pinned DoltHub revision.")
    source.add_argument("--responses", type=Path, help="Directory of saved JSON responses.")
    args = parser.parse_args()
    lock, study, plan = inputs()
    table = projection(queries(plan, study["closes"]["vintage"]), args.responses)
    paths = {"quotes.csv": CACHE / "quotes.csv"}
    dolt._install(paths, {"quotes.csv": dolt._csv(table)}, lock["cache"])
    print(f"Verified {len(table):,} rows in {paths['quotes.csv']}.")


if __name__ == "__main__":
    main()
