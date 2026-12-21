"""Rebuild the CTA price slice and check SEC dispositions and exchange activity from local archives."""

from __future__ import annotations

import argparse
from pathlib import Path

from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import prepare_cap_official as prepare
    from . import verify_cap_activity as activity
    from . import verify_cap_closes as closes
    from . import verify_cap_holders as holders
    from . import verify_cap_payments as payments
else:
    import prepare_cap_official as prepare
    import verify_cap_activity as activity
    import verify_cap_closes as closes
    import verify_cap_holders as holders
    import verify_cap_payments as payments


def verify(directory: Path, daily: Path) -> None:
    lock, _, _, plan = prepare.inputs()
    manifest, _ = prepare.evidence_manifest(lock)
    archives = manifest["archives"]
    for group in archives.values():
        for name, expected in group["files"].items():
            prepare.parent.prepare.require_file(directory / name, expected)

    records = read_csv_round_trip(prepare.RAW / "dispositions.csv", dtype=str, na_filter=False)
    if set(records.archive) != set(archives["sec"]["files"]):
        raise WorkflowError("Disposition archives differ from the evidence manifest.")
    for name, rows in records.groupby("archive", sort=True):
        payments.verify_archive(directory / name, rows)
    print(f"Verified {len(records)} common-share dispositions and their note references.", flush=True)

    listings = closes.listings(daily, plan)
    days = listings.loc[listings.exchange.ne("NASDAQ"), "date"].unique()
    names = {"CTA.Summary.EODSUM." + day.replace("-", "") + ".csv" for day in days}
    if names != set(archives["cta"]["files"]):
        raise WorkflowError("CTA archive dates differ from the historical listing dates.")
    rows = closes.project(directory, listings)
    if rows.to_csv(index=False, lineterminator="\n").encode() != (prepare.RAW / "tape.csv").read_bytes():
        raise WorkflowError("CTA messages disagree with the published evidence.")
    print(f"Verified {len(rows)} dated requests against {len(days)} CTA files and historical listing codes.")


def verify_activity(directory: Path) -> None:
    followup = parse_artifact_json((prepare.parent.CONFIG / "cap_official_claims.json").read_bytes())
    prepare.parent.prepare.require_file(prepare.REFERENCE, followup["reference_sha256"])
    path = prepare.RAW.with_name("cap_official_activity.csv")
    prepare.parent.prepare.require_file(path, followup["activity_sha256"])
    if set(activity.REQUESTS) != set(followup["activity"]):
        raise WorkflowError("Unexpected MIDAS archives.")
    for name, source in followup["activity"].items():
        prepare.parent.prepare.require_file(directory / name, source["sha256"])
    if activity.project(directory) != path.read_bytes():
        raise WorkflowError("Exchange activity differs from the dated MIDAS extract.")
    print("Verified MIDAS exchange activity around GNCMA, AMAG and DF.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive-dir", type=Path, default=prepare.CACHE / "evidence")
    parser.add_argument("--daily-archive", type=Path, default=prepare.parent.CACHE / "archives" / "daily.zip")
    parser.add_argument("--activity", action="store_true", help="Also verify the two supplemental MIDAS files.")
    parser.add_argument("--holder-reports", action="store_true", help="Also check the reviewed PDF editions.")
    args = parser.parse_args()
    if args.activity:
        verify_activity(args.archive_dir)
    if args.holder_reports:
        records = parse_artifact_json((prepare.parent.CONFIG / "cap_official_claims.json").read_bytes())
        prepare.parent.prepare.require_file(prepare.REFERENCE, records["reference_sha256"])
        holders.lots(records, args.archive_dir)
        print("Verified holder report and transcription hashes.")
    verify(args.archive_dir, args.daily_archive)


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
