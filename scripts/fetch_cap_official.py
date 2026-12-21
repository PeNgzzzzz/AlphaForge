"""Check the public price and settlement archives. Download missing files only on request."""

from __future__ import annotations

import argparse
from http.client import HTTPException
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.common.errors import WorkflowError
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import prepare_cap_official as prepare
else:
    import prepare_cap_official as prepare

HOSTS = {
    "ftp.nyse.com", "www.sec.gov", "www.tiaa.org", "apps.irs.gov",
    "www.lockheedmartin.com", "www.allstatecorporation.com",
}


def archives(supplemental: bool) -> dict[str, tuple[str, str]]:
    """Build one local filename, source URL and SHA-256 per public original."""
    lock = parse_artifact_json(prepare.LOCK.read_bytes())
    prepare.verified_reference(lock)
    manifest, _ = prepare.evidence_manifest(lock)
    groups = manifest["archives"]
    items = [
        (name, group["url_prefix"] + name, digest)
        for group in groups.values() for name, digest in group["files"].items()
    ]
    if supplemental:
        extra = parse_artifact_json((prepare.parent.CONFIG / "cap_official_claims.json").read_bytes())
        prepare.parent.prepare.require_file(prepare.REFERENCE, extra["reference_sha256"])
        prefix = groups["cta"]["url_prefix"]
        items.extend((name, prefix + name, digest) for name, digest in extra["extra_cta"].items())
        for group in ("activity", "holder_reports"):
            items.extend((name, data["url"], data["sha256"]) for name, data in extra[group].items())
    result = {}
    for name, url, digest in items:
        origin = urlsplit(url)
        if (
            name in result or not re.fullmatch(r"[A-Za-z0-9_-][\w.-]*\.(?:csv|pdf|zip)", name)
            or not re.fullmatch(r"[0-9a-f]{64}", digest) or origin.scheme != "https" or origin.netloc not in HOSTS
        ):
            raise WorkflowError("Invalid or duplicate evidence archive.")
        result[name] = url, digest
    return result


def fetch(path: Path, url: str, digest: str) -> None:
    """Verify a complete response before publishing it, without replacing an existing path."""
    request = Request(url)
    agent = "AlphaForge/1.0 (historical equity research)"
    if urlsplit(url).hostname == "www.sec.gov":
        agent = os.environ.get("ALPHAFORGE_SEC_USER_AGENT") or agent
    request.add_unredirected_header("User-Agent", agent)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        try:
            with urlopen(request, timeout=120) as response, staged.open("xb") as stream:
                shutil.copyfileobj(response, stream)
        except HTTPError as exc:
            exc.close()
            raise WorkflowError(f"HTTP {exc.code} for {path.name}. Check {url}") from exc
        prepare.parent.prepare.require_file(staged, digest)
        path.hardlink_to(staged)


def check(directory: Path, files: dict[str, tuple[str, str]], *, download: bool) -> None:
    missing = []
    for name, (url, digest) in files.items():
        path = directory / name
        if path.exists() or path.is_symlink():
            prepare.parent.prepare.require_file(path, digest)
        else:
            missing.append((path, url, digest))
    if missing and not download:
        for path, url, _ in missing:
            print(f"{path.name}  {url}")
        raise WorkflowError(f"{len(missing)} missing files. Supply them locally or add --download.")
    for index, (path, url, digest) in enumerate(missing, start=1):
        if index > 1:
            time.sleep(1)
        print(f"{index}/{len(missing)}  {path.name}", flush=True)
        fetch(path, url, digest)
    print(f"Archives verified: {len(files)}. Downloads: {len(missing)}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive-dir", type=Path, default=prepare.CACHE / "evidence")
    parser.add_argument("--supplemental", action="store_true", help="Include claim prices, MIDAS and holder reports.")
    parser.add_argument("--download", action="store_true", help="Fetch missing originals over HTTPS.")
    args = parser.parse_args()
    check(args.archive_dir, archives(args.supplemental), download=args.download)


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, HTTPException, OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
