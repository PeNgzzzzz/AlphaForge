"""Reproduce the dated close and adjusted-close slice from the archived vendor file."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

if __package__:
    from . import prepare_cap_source_check as source
else:
    import prepare_cap_source_check as source

parent = source.parent
ROOT = source.ROOT
CACHE = ROOT / "artifacts" / "cap_official_inputs"
RAW = ROOT / "data" / "raw" / "cap_official"
LOCK = parent.CONFIG / "cap_official.lock.json"
EVIDENCE = parent.CONFIG / "cap_official_evidence.json"
REFERENCE = parent.CONFIG / "cap_official_reference.json"
# The archived tickers refer to Clarivate, new Fox, New Media and Chemical.
# Do not inherit a successor's time series via the old company's symbol.
REUSED = {"CCC", "FOX", "FOXA", "GCI", "TCF"}
EXTRA = {"GLIBA", "GLIBP"}


def inputs() -> tuple[dict, dict, dict, parent.Plan]:
    lock = parse_artifact_json(LOCK.read_bytes())
    for name, digest in lock["files"].items():
        parent.prepare.require_file(ROOT / name, digest)
    study = parent._toml("cap_official")
    spec = study["study"]
    for path, key in [
        (source.LOCK, "parent_lock"), (source.REFERENCE, "parent_reference"),
        (parent.prepare.LOCK, "replication_lock"), (parent.REFERENCE, "replication_reference"),
    ]:
        parent.prepare.require_file(path, spec[key + "_sha256"])
    previous, rules, plan = source.inputs()
    if (
        lock["study_id"] != spec["id"] or previous["study_id"] != spec["parent"]
        or study["returns"]["archive_sha256"] != plan.sources["archive"]["alternate_sha256"]
    ):
        raise WorkflowError("The vendor archive or parent protocol does not match.")
    return lock, study, rules, plan


def evidence_manifest(lock: dict) -> tuple[dict, dict]:
    """Bind later transcriptions separately from the original eight-case protocol."""
    manifest = parse_artifact_json(EVIDENCE.read_bytes())
    parent.prepare.require_file(LOCK, manifest["lock_sha256"])
    files = {p.relative_to(ROOT).as_posix() for p in RAW.glob("*.csv")}
    if (
        manifest["study_id"] != lock["study_id"]
        or set(manifest["files"]) != files | {"configs/studies/cap_official_checks.toml"}
    ):
        raise WorkflowError("Unexpected market evidence or sensitivity specification.")
    for name, digest in manifest["files"].items():
        parent.prepare.require_file(ROOT / name, digest)
    checks = parent._toml("cap_official_checks")
    if checks["checks"]["parent_lock_sha256"] != manifest["lock_sha256"]:
        raise WorkflowError("The additional checks refer to a different study.")
    return manifest, checks


def verified_reference(lock: dict) -> dict:
    reference = parse_artifact_json(REFERENCE.read_bytes())
    parent.prepare.require_file(LOCK, reference["lock_sha256"])
    parent.prepare.require_file(EVIDENCE, reference["evidence_sha256"])
    if reference["study_id"] != lock["study_id"]:
        raise WorkflowError("Unexpected official-price reference.")
    return reference


def quotes(path: Path) -> pd.DataFrame:
    frame = read_csv_round_trip(path)
    for key in ("date", "previous", "last_trade", "first_unquoted"):
        if key in frame:
            frame[key] = pd.to_datetime(frame[key], format="%Y-%m-%d").astype("datetime64[ns]")
    return frame


def market_inputs(lock: dict, directory: Path) -> dict[str, pd.DataFrame]:
    """Fail before training if a quote cache or one of the parent control tables drifted."""
    previous = parse_artifact_json(source.LOCK.read_bytes())
    reference = parse_artifact_json(source.REFERENCE.read_bytes())
    parent.prepare.require_file(source.LOCK, reference["lock_sha256"])
    paths = {
        "vendor": (CACHE / "vendor.csv", lock["cache"]["vendor.csv"]),
        "alternate": (source.CACHE / "quotes.csv", previous["cache"]["quotes.csv"]),
    }
    for name in ("prior_copies", "events", "digests"):
        paths[name] = directory / (name + ".csv"), reference["tables_sha256"][name]
    for path, digest in paths.values():
        parent.prepare.require_file(path, digest)
    tables = {name: quotes(path) for name, (path, _) in paths.items()}
    for name in ("tape", "actions"):
        tables[name] = quotes(RAW / f"{name}.csv")
    return tables


def project(path: Path, symbols: set[str], periods: dict) -> bytes:
    """Copy the vendor's exact decimals. A missing ticker is a coverage gap."""
    limits = {
        year.encode(): (span["first"].encode(), span["last"].encode())
        for year, span in periods.items()
    }
    output = io.BytesIO()
    output.write(b"symbol,date,dollars,adjusted,volume\n")
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        for symbol in sorted(symbols):
            name = f"stocks/{symbol}.csv"
            if name not in names:
                continue
            lines = archive.read(name).splitlines()
            if not lines or lines[0] != b"Date,Open,High,Low,Close,Adj Close,Volume":
                raise WorkflowError(f"Unexpected vendor columns for {symbol}.")
            previous = b""
            for line in lines[1:]:
                interval = limits.get(line[:4])
                if interval is None or not interval[0] <= line[:10] <= interval[1]:
                    continue
                fields = line.split(b",")
                if len(fields) != 7 or len(fields[0]) != 10 or fields[0] <= previous:
                    raise WorkflowError(f"Invalid or out-of-order vendor row for {symbol}.")
                previous = fields[0]
                output.write(b",".join([symbol.encode(), previous, *fields[4:]]) + b"\n")
    return output.getvalue()


def vendor_slice(plan: parent.Plan, archive: Path) -> bytes:
    parent.prepare.require_file(archive, plan.sources["archive"]["alternate_sha256"])
    identifiers = read_csv_round_trip(parent.RAW / "securities.csv")
    names = identifiers.loc[identifiers.role.isin(["index", "delivery"]), "symbol"]
    return project(archive, set(names) | EXTRA, plan.protocol["periods"])


def exclusions(plan: parent.Plan, year: int) -> dict[str, str]:
    supplements = {
        symbol: "shared_source" for symbol, spec in plan.sources["supplements"].items()
        if spec["first"].startswith(str(year))
    }
    return {**dict.fromkeys(REUSED, "reused_symbol"), **supplements}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive", type=Path, default=parent.CACHE / "archives" / "alternate.zip")
    args = parser.parse_args()
    lock, _, _, plan = inputs()
    payload = vendor_slice(plan, args.archive)
    expected = lock["cache"]["vendor.csv"]
    if hashlib.sha256(payload).hexdigest() != expected:
        raise WorkflowError("Unexpected adjusted-price projection.")
    target = CACHE / "vendor.csv"
    if not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)
    parent.prepare.require_file(target, expected)
    print(f"Verified {target.name} {expected}")


if __name__ == "__main__":
    main()
