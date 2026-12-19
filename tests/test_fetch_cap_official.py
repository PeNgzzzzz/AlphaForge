"""Public evidence downloads are opt-in, resumable by file and content checked."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest

from alphaforge.cli.errors import WorkflowError


@pytest.fixture(scope="module")
def fetcher():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import fetch_cap_official
        yield fetch_cap_official


def test_public_manifest_covers_both_scopes_without_loading_prices(fetcher):
    primary = fetcher.archives(False)
    all_files = fetcher.archives(True)
    assert primary.items() <= all_files.items()
    assert len(primary) == 125 and len(all_files) == 154
    assert sum(name.endswith(".csv") for name in all_files) == 137
    assert sum(name.endswith(".zip") for name in all_files) == 10
    assert sum(name.endswith(".pdf") for name in all_files) == 7
    assert all(url.startswith("https://") for url, _ in all_files.values())


def test_offline_missing_then_resume_without_replacing_local_files(fetcher, tmp_path, monkeypatch):
    directory = tmp_path / "cache"
    digest = hashlib.sha256(b"source").hexdigest()
    files = {name: (f"https://ftp.nyse.com/{name}", digest) for name in ("a.csv", "b.csv")}
    calls = []

    def open_file(request, timeout):
        calls.append(request.full_url)
        return BytesIO(b"source" if len(calls) != 2 else b"error page")

    monkeypatch.setattr(fetcher, "urlopen", open_file)
    monkeypatch.setattr(fetcher.time, "sleep", lambda seconds: None)
    with pytest.raises(WorkflowError, match="2 missing"):
        fetcher.check(directory, files, download=False)
    assert not calls and not directory.exists()
    with pytest.raises(WorkflowError, match="b.csv"):
        fetcher.check(directory, files, download=True)
    assert {p.name for p in directory.iterdir()} == {"a.csv"}
    fetcher.check(directory, files, download=True)
    fetcher.check(directory, files, download=True)
    assert calls == [files[name][0] for name in ("a.csv", "b.csv", "b.csv")]
    (directory / "a.csv").write_bytes(b"local change")
    with pytest.raises(WorkflowError, match="a.csv"):
        fetcher.check(directory, files, download=True)
    assert (directory / "a.csv").read_bytes() == b"local change" and len(calls) == 3


def test_sec_identity_is_scoped_and_rejection_leaves_no_partial_file(fetcher, tmp_path, monkeypatch):
    requests = []

    def denied(request, timeout):
        requests.append(request)
        raise HTTPError(request.full_url, 403, "Denied", {}, BytesIO())

    monkeypatch.setattr(fetcher, "urlopen", denied)
    monkeypatch.setenv("ALPHAFORGE_SEC_USER_AGENT", "Sample test@example.invalid")
    for host in ("www.sec.gov", "www.tiaa.org"):
        with pytest.raises(WorkflowError, match="HTTP 403"):
            fetcher.fetch(tmp_path / "file", f"https://{host}/file", "a" * 64)
    assert not list(tmp_path.iterdir())
    assert requests[0].get_header("User-agent") == "Sample test@example.invalid"
    assert all("example.invalid" not in item for item in requests[0].headers.values())
    assert all("example.invalid" not in str(item) for item in requests[1].header_items())


def test_archive_created_during_transfer_is_preserved(fetcher, tmp_path, monkeypatch):
    target = tmp_path / "a.csv"

    def concurrent_file(request, timeout):
        target.write_bytes(b"someone else's file")
        return BytesIO(b"source")

    monkeypatch.setattr(fetcher, "urlopen", concurrent_file)
    with pytest.raises(FileExistsError):
        fetcher.fetch(target, "https://ftp.nyse.com/a.csv", hashlib.sha256(b"source").hexdigest())
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"someone else's file"
