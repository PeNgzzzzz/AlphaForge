"""Content-based lineage and comparison of saved experiments."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pandas as pd
import pytest

from alphaforge.research import pipeline
from alphaforge.experiments import fingerprints
from alphaforge.cli.artifacts import (
    load_experiment_registry,
    load_run_index,
    write_indexed_artifact_bundle,
)
from alphaforge.cli.comparison import prepare_run_comparison
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.main import main
from alphaforge.cli.parameter_sweep import build_sweep_artifact_metadata, run_signal_parameter_sweep
from alphaforge.cli.pipeline import load_experiment_inputs
from alphaforge.cli.walk_forward import run_walk_forward_with_details
from alphaforge.cli.walk_forward_comparison import compare_conditions
from alphaforge.common import AlphaForgeConfig, load_pipeline_config
from alphaforge.common.config import CorporateActionsConfig, FundamentalsConfig, UniverseConfig


MOMENTUM = "configs/momentum_example.toml"
BENCHMARK = "configs/stage3_benchmark_example.toml"
SWEEP = {"parameter_name": "lookback", "values": [1, 2]}
NET = "summary_cumulative_return"


def _sweep(root: Path, config: AlphaForgeConfig) -> str:
    inputs = load_experiment_inputs(config)
    frame = run_signal_parameter_sweep(config, inputs=inputs, **SWEEP)
    metadata = build_sweep_artifact_metadata(
        config, config_path="archived.toml", results=frame, inputs=inputs, **SWEEP,
    )
    paths = write_indexed_artifact_bundle(
        root, command_name="sweep-signal", results=frame, report_text="sweep", metadata=metadata,
    )
    return paths["artifact_dir"].name


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _with_market_copy(tmp_path: Path) -> AlphaForgeConfig:
    config = load_pipeline_config(MOMENTUM)
    market = tmp_path / "prices.csv"
    market.write_bytes(config.data.path.read_bytes())
    return replace(config, data=replace(config.data, path=market))


def _revise_volume(path: Path) -> None:
    path.write_bytes(path.read_bytes().replace(b"30000000", b"30000001", 1))


def test_input_identity_uses_bytes_not_names_timestamps_or_strategy_settings(tmp_path) -> None:
    base = load_experiment_inputs(load_pipeline_config(MOMENTUM)).fingerprints
    config = _with_market_copy(tmp_path)
    market = config.data.path
    config = replace(
        config,
        signal=replace(config.signal, lookback=3),
        corporate_actions=CorporateActionsConfig(path=tmp_path / "unused_actions.csv"),
        fundamentals=FundamentalsConfig(path=tmp_path / "unused_fundamentals.csv"),
    )
    moved = load_experiment_inputs(config).fingerprints
    assert moved == base
    assert moved["data"]["sources"] == {
        "data": {
            "sha256": hashlib.sha256(market.read_bytes()).hexdigest(),
            "size_bytes": market.stat().st_size,
            "options": {"price_adjustment": "raw"},
        }
    }
    assert str(tmp_path) not in json.dumps(moved)
    before = market.stat()
    _revise_volume(market)
    os.utime(market, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert market.stat().st_size == before.st_size
    revised = load_experiment_inputs(config).fingerprints
    assert revised["data"]["sha256"] != moved["data"]["sha256"]
    assert revised["universe"] == moved["universe"]


def test_benchmark_mapping_changes_identity_even_for_identical_bytes(tmp_path) -> None:
    config = load_pipeline_config(BENCHMARK)
    path = tmp_path / "returns.csv"
    returns = pd.read_csv(config.benchmark.path)
    returns.assign(alternate=returns.benchmark_return).to_csv(path, index=False)

    def version(column: str, name: str) -> dict:
        benchmark = replace(config.benchmark, path=path, return_column=column, name=name)
        return load_experiment_inputs(replace(config, benchmark=benchmark)).fingerprints["data"]

    original = version("benchmark_return", "A")
    assert original == version("benchmark_return", "B")
    alternate = version("alternate", "A")
    assert original["sha256"] != alternate["sha256"]
    assert original["sources"]["benchmark"]["sha256"] == alternate["sources"]["benchmark"]["sha256"]


def _write_config(path: Path) -> None:
    template = Path(MOMENTUM).read_text()
    path.write_text(template.replace("../data/raw/example_strategies_ohlcv.csv", "prices.csv"))


def test_input_replaced_during_load_cannot_be_published(tmp_path, monkeypatch, capsys) -> None:
    config = _with_market_copy(tmp_path)
    path = tmp_path / "pipeline.toml"
    _write_config(path)
    original = pipeline.load_market_data_from_config

    def changing_input(config):
        market = original(config)
        _revise_volume(config.data.path)
        return market

    monkeypatch.setattr(pipeline, "load_market_data_from_config", changing_input)
    root = tmp_path / "runs"
    assert main([
        "sweep-signal", "--config", str(path), "--parameter", "lookback",
        "--values", "1", "2", "--experiment-root", str(root),
    ]) == 1
    assert "data changed while loading" in capsys.readouterr().err
    assert not root.exists()
    assert b"30000001" in config.data.path.read_bytes()


def test_only_original_inputs_can_attest_to_an_evaluated_sweep(tmp_path) -> None:
    config = _with_market_copy(tmp_path)
    inputs = load_experiment_inputs(config)
    results = run_signal_parameter_sweep(config, inputs=inputs, **SWEEP)
    options = dict(config_path=MOMENTUM, results=results, **SWEEP)
    _revise_volume(config.data.path)
    reconstructed = build_sweep_artifact_metadata(config, **options)
    assert "experiment_fingerprints" not in reconstructed["research_context"]
    config.data.path.unlink()
    context = build_sweep_artifact_metadata(config, inputs=inputs, **options)["research_context"]
    assert context["experiment_fingerprints"] == inputs.fingerprints
    with pytest.raises(WorkflowError, match="different configuration"):
        run_walk_forward_with_details(
            load_pipeline_config(BENCHMARK), inputs=inputs, train_periods=4, test_periods=3, **SWEEP,
        )


def test_universe_hash_tracks_daily_members_including_empty_dates() -> None:
    config = load_pipeline_config(MOMENTUM)
    panel = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]).repeat(2),
        "symbol": ["A", "B"] * 3,
        "is_universe_eligible": [False, False, True, False, False, True],
    })
    version = fingerprints.universe_version(config, panel)
    assert version["date_count"] == 3
    assert version["eligible_rows"] == version["eligible_symbols"] == 2
    expected = b'["2024-01-02",[]]\n["2024-01-03",["A"]]\n["2024-01-04",["B"]]\n'
    assert version["membership_sha256"] == hashlib.sha256(expected).hexdigest()
    assert version == fingerprints.universe_version(config, panel.sample(frac=1, random_state=11))
    swapped = panel.assign(is_universe_eligible=[False, False, False, True, True, False])
    alternate = fingerprints.universe_version(config, swapped)
    assert alternate["eligible_rows"] == alternate["eligible_symbols"] == 2
    assert alternate["membership_sha256"] != version["membership_sha256"]
    assert alternate["sha256"] != version["sha256"]
    empty = fingerprints.universe_version(config, panel.assign(is_universe_eligible=False))
    assert empty["date_count"] == 3
    assert empty["eligible_rows"] == empty["eligible_symbols"] == 0


def test_universe_uses_effective_windows_and_detects_rules_with_same_members(tmp_path) -> None:
    config = load_pipeline_config(MOMENTUM)
    rules = UniverseConfig(min_average_volume=1.0, min_average_dollar_volume=1.0)
    base = replace(config, universe=rules)
    explicit = replace(
        config, universe=replace(rules, average_volume_window=3, average_dollar_volume_window=3),
    )
    first = load_experiment_inputs(base).fingerprints
    assert load_experiment_inputs(explicit).fingerprints["universe"] == first["universe"]
    changed = replace(base, universe=replace(rules, min_average_volume=2.0))
    ids = [_sweep(tmp_path, conf) for conf in (base, changed)]
    result = prepare_run_comparison(tmp_path, run_ids=ids)
    assert result.results.universe_membership_sha256.nunique() == 1
    assert result.results.universe_rules_sha256.nunique() == 2
    assert compare_conditions(result.results)["reasons"] == {"universe": "Different screening rules"}


def test_code_identity_uses_relative_python_paths_with_optional_git(tmp_path, monkeypatch) -> None:
    package = tmp_path / "src" / "alphaforge"
    (package / "cli").mkdir(parents=True)
    (package / "cli" / "run.py").write_text("x = 1\n")
    monkeypatch.setattr(fingerprints, "PACKAGE_ROOT", package)
    code = fingerprints.code_version()
    assert code["git_commit"] is code["git_dirty"] is None
    assert code["files"] == {"cli/run.py": hashlib.sha256(b"x = 1\n").hexdigest()}
    (tmp_path / ".git").mkdir()
    (package / "README.md").write_text("description")
    (package / "cli" / "run.pyc").write_bytes(b"cache")
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "stale.py").write_text("stale")
    (tmp_path / "unrelated.py").write_text("unrelated")

    def no_git(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="git", timeout=5)

    monkeypatch.setattr(subprocess, "run", no_git)
    assert fingerprints.code_version() == code
    new_package = tmp_path / "wheel" / "alphaforge"
    new_package.parent.mkdir()
    package.rename(new_package)
    monkeypatch.setattr(fingerprints, "PACKAGE_ROOT", new_package)
    assert fingerprints.code_version() == code
    (new_package / "cli" / "run.py").rename(new_package / "cli" / "other.py")
    assert fingerprints.code_version()["sha256"] != code["sha256"]


def test_dirty_checkouts_compare_actual_working_files(tmp_path, monkeypatch) -> None:
    package = tmp_path / "alphaforge"
    package.mkdir()
    module = package / "strategy.py"
    module.write_text("x = 1\n")
    monkeypatch.setattr(fingerprints, "PACKAGE_ROOT", package)
    monkeypatch.setattr(fingerprints, "_git_revision", lambda package: ("a" * 40, True))
    config = load_pipeline_config(MOMENTUM)
    root = tmp_path / "runs"
    one = _sweep(root, config)

    # Same source, different commit. A documentation-only commit is harmless.
    monkeypatch.setattr(fingerprints, "_git_revision", lambda package: ("b" * 40, True))
    two = _sweep(root, config)
    before = prepare_run_comparison(root, run_ids=[one, two], strict=True)
    assert before.results.git_commit.nunique() == 2
    assert before.results.code_sha256.nunique() == 1
    assert before.results.git_dirty.all()

    module.write_text("x = 2\n")
    (package / "extra.py").write_text("new = True\n")
    three = _sweep(root, config)
    after = prepare_run_comparison(root, run_ids=[three, two])
    assert after.results.git_commit.nunique() == 1
    assert after.results.code_sha256.nunique() == 2
    assert after.results.comparison_status.eq("not_comparable").all()
    assert after.results.comparison_issues.eq("code_version").all()
    assert json.loads(after.results.code_changed_files.iloc[0]) == ["extra.py", "strategy.py"]
    assert "Different Python files: extra.py, strategy.py" in after.report_text
    assert "_code_files" not in after.results
    with pytest.raises(WorkflowError, match="code_version"):
        prepare_run_comparison(root, run_ids=[two, three], rank_by=[NET], limit=1)


def test_cli_compares_saved_versions_offline(tmp_path, monkeypatch, capsys) -> None:
    config = _with_market_copy(tmp_path)
    config_path = tmp_path / "pipeline.toml"
    _write_config(config_path)
    root = tmp_path / "runs"
    for values in (["1", "2"], ["2", "3"]):
        assert main([
            "sweep-signal", "--config", str(config_path), "--parameter", "lookback",
            "--values", *values, "--experiment-root", str(root),
        ]) == 0

    config.data.path.unlink()
    config_path.unlink()

    def unexpected_read(*args):
        pytest.fail("Comparison must only read saved evidence")

    monkeypatch.setattr(fingerprints, "code_version", unexpected_read)
    monkeypatch.setattr(fingerprints, "environment_version", unexpected_read)
    monkeypatch.setattr(fingerprints, "_file_digest", unexpected_read)
    index = load_run_index(root)
    registry = load_experiment_registry(root)
    for row, entry in zip(index.itertuples(), registry["runs"], strict=True):
        assert row.run_id == entry["run_id"]
        saved = _read(Path(row.metadata_path))["research_context"]["experiment_fingerprints"]
        assert saved["schema_version"] == row.fingerprint_schema_version == 2
        for key in ("data", "code", "environment", "universe"):
            column = f"{key}_sha256"
            value = saved[key]["sha256"]
            assert len(value) == 64
            assert value == getattr(row, column) == entry["lineage"][column]
        assert saved["code"]["git_commit"] == entry["lineage"]["git_commit"]
        assert saved["code"]["git_dirty"] == entry["lineage"]["git_dirty"]

    assert main(["list-runs", "--experiment-root", str(root)]) == 0
    output = capsys.readouterr().out
    assert index.data_sha256.iloc[0][:12] in output
    assert index.data_sha256.iloc[0] not in output
    assert index.environment_sha256.iloc[0][:12] in output
    dest = tmp_path / "comparison"
    assert main([
        "compare-runs", "--experiment-root", str(root), "--limit", "2",
        "--require-comparable", "--artifact-dir", str(dest),
    ]) == 0
    checks = _read(dest / "metadata.json")["comparison_summary"]["comparability"]
    assert checks == {
        "status": "comparable", "reasons": {},
        "checks": {
            "data_version": "matched", "code_version": "matched",
            "environment": "matched", "universe": "matched",
        },
    }
    assert "Sweep Comparability (fingerprints only)" in (dest / "report.txt").read_text()
    results = pd.read_csv(dest / "results.csv")
    assert results.data_sha256.eq(index.data_sha256.iloc[0]).all()
    assert results.universe_eligible_rows.eq(40).all()


def test_data_changes_block_selection_before_limit_but_allow_inspection(tmp_path, capsys) -> None:
    config = _with_market_copy(tmp_path)
    root = tmp_path / "runs"
    one = _sweep(root, config)
    _revise_volume(config.data.path)
    two = _sweep(root, config)
    cmd = ["compare-runs", "--experiment-root", str(root)]
    rejected = tmp_path / "rejected"
    for flags in (
        ["--rank-by", NET, "--limit", "1"],
        ["--sort-by", "overall_cumulative_return", "--limit", "1"],
        ["--run-id", one, two, "--require-comparable"],
    ):
        assert main([*cmd, *flags, "--artifact-dir", str(rejected)]) == 1
        assert "data_version: Different input files or settings: data" in capsys.readouterr().err
        assert not rejected.exists()

    dest = tmp_path / "comparison"
    assert main([*cmd, "--run-id", one, two, "--artifact-dir", str(dest)]) == 0
    summary = _read(dest / "metadata.json")["comparison_summary"]
    assert summary["comparability"]["status"] == "not_comparable"
    assert summary["best_run_by_cumulative_return"] is None
    assert summary["best_run_by_mean_ic"] is None
    table = pd.read_csv(dest / "results.csv")
    assert table.data_sha256.nunique() == 2
    assert table.summary_cumulative_return.nunique() == 1
    assert table.comparison_issues.eq("data_version").all()


def test_missing_manifest_is_unverified_even_with_an_index_digest(tmp_path) -> None:
    config = load_pipeline_config(MOMENTUM)
    ids = [_sweep(tmp_path, config) for _ in range(2)]
    path = tmp_path / ids[0] / "metadata.json"
    legacy = _read(path)
    del legacy["research_context"]["experiment_fingerprints"]
    path.write_text(json.dumps(legacy))
    comparison = prepare_run_comparison(tmp_path, run_ids=ids)
    assert comparison.results.fingerprint_status.tolist() == ["unavailable", "available"]
    assert comparison.results.comparison_status.eq("unverified").all()
    assert pd.isna(comparison.results.data_sha256.iloc[0])
    assert "N/A" in comparison.report_text
    with pytest.raises(WorkflowError, match="Missing input data fingerprints"):
        prepare_run_comparison(tmp_path, run_ids=ids, rank_by=[NET], limit=1)
    with pytest.raises(WorkflowError, match="code_version"):
        prepare_run_comparison(tmp_path, run_ids=ids, strict=True)


@pytest.mark.parametrize(
    "keys,value,error",
    [
        (["schema_version"], True, "schema_version"),
        (["schema_version"], 99, "schema_version"),
        (["environment", "versions", "numpy"], "replaced", "environment fingerprint"),
        (["environment"], None, "environment fingerprint"),
        (["code", "git_dirty"], "false", "git_dirty"),
        (["code", "git_commit"], "HEAD", "git_commit"),
        (["code", "sha256"], "a" * 64, "code fingerprint disagrees"),
        (["code", "files"], {}, "code file manifest"),
        (["data", "sources", "data", "sha256"], "bad", "data source manifest"),
        (["data", "sources", "data", "size_bytes"], 1, "data fingerprint disagrees"),
        (["universe", "membership_sha256"], "b" * 64, "universe fingerprint disagrees"),
        (["universe", "eligible_rows"], -1, "universe manifest"),
        (["universe", "rules", "lag"], float("nan"), "non-finite"),
    ],
)
def test_malformed_metadata_cannot_supply_comparison_evidence(tmp_path, keys, value, error) -> None:
    saved = load_experiment_inputs(load_pipeline_config(MOMENTUM)).fingerprints
    target = saved
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    metadata = {"research_context": {"experiment_fingerprints": saved}}
    with pytest.raises(WorkflowError, match=error):
        write_indexed_artifact_bundle(
            tmp_path, command_name="sweep-signal", results=pd.DataFrame(),
            report_text="", metadata=metadata,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "column", ["data_sha256", "code_sha256", "environment_sha256", "universe_sha256", "results_path"],
)
def test_comparison_rejects_mixed_index_evidence(tmp_path, column) -> None:
    run_id = _sweep(tmp_path, load_pipeline_config(MOMENTUM))
    index = load_run_index(tmp_path)
    if column == "results_path":
        index.loc[0, column] = str(tmp_path / "another-run" / "results.csv")
        error = "Mixed bundle paths"
    else:
        index.loc[0, column] = "c" * 64
        error = column
    index.to_csv(tmp_path / "runs.csv", index=False)
    with pytest.raises(WorkflowError, match=error):
        prepare_run_comparison(tmp_path, run_ids=[run_id])


def test_appending_to_legacy_index_preserves_unknowns_and_known_mismatches(tmp_path) -> None:
    root = tmp_path / "runs"
    config = _with_market_copy(tmp_path)
    results = run_signal_parameter_sweep(config, **SWEEP)
    metadata = build_sweep_artifact_metadata(config, config_path=MOMENTUM, results=results, **SWEEP)
    old = write_indexed_artifact_bundle(
        root, command_name="sweep-signal", results=results, report_text="legacy", metadata=metadata,
    )["artifact_dir"].name
    assert "data_sha256" not in load_run_index(root)
    one = _sweep(root, config)
    _revise_volume(config.data.path)
    two = _sweep(root, config)
    assert pd.isna(load_run_index(root).data_sha256.iloc[0])
    assert "data_sha256" not in load_experiment_registry(root)["runs"][0]["lineage"]
    result = prepare_run_comparison(root, run_ids=[old, one, two])
    conditions = compare_conditions(result.results)
    assert conditions["status"] == "not_comparable"
    assert conditions["checks"] == {
        "data_version": "mismatch", "code_version": "unverified",
        "environment": "unverified", "universe": "unverified",
    }


def test_environment_manifest_only_tracks_relevant_versions(monkeypatch) -> None:
    first = fingerprints.environment_version()
    versions = first["versions"]
    assert versions["pandas"] == pd.__version__
    assert set(versions) == {
        "python", "implementation", "machine", "system", "numpy", "pandas", "pyarrow", "matplotlib",
    }
    assert first["sha256"] == fingerprints.digest(versions)
    monkeypatch.setenv("HOSTNAME", "private-host")
    monkeypatch.setenv("VIRTUAL_ENV", "/other/path")
    assert fingerprints.environment_version() == first


def test_dependency_change_is_visible_and_blocks_performance_ranking(tmp_path, monkeypatch) -> None:
    config = load_pipeline_config(MOMENTUM)
    first = _sweep(tmp_path, config)
    original_version = fingerprints.package_metadata.version
    monkeypatch.setattr(
        fingerprints.package_metadata, "version",
        lambda name: "99.0.1" if name == "numpy" else original_version(name),
    )
    second = _sweep(tmp_path, config)
    ids = [first, second]
    result = prepare_run_comparison(tmp_path, run_ids=ids)
    assert result.results.code_sha256.nunique() == 1
    assert result.results.environment_sha256.nunique() == 2
    assert result.results.comparison_status.eq("not_comparable").all()
    assert result.results.comparison_issues.eq("environment").all()
    assert "Different runtime components: numpy" in result.report_text
    assert "numpy=99.0.1" in result.report_text
    with pytest.raises(WorkflowError, match="environment"):
        prepare_run_comparison(tmp_path, run_ids=ids, rank_by=[NET], limit=1)


def test_schema_one_keeps_saved_versions_but_cannot_prove_environment(tmp_path) -> None:
    config = load_pipeline_config(MOMENTUM)
    inputs = load_experiment_inputs(config)
    results = run_signal_parameter_sweep(config, inputs=inputs, **SWEEP)
    meta = build_sweep_artifact_metadata(
        config, config_path=MOMENTUM, results=results, inputs=inputs, **SWEEP,
    )
    archived = meta["research_context"]["experiment_fingerprints"]
    archived["schema_version"] = 1
    del archived["environment"]
    old = write_indexed_artifact_bundle(
        tmp_path, command_name="sweep-signal", results=results, report_text="old", metadata=meta,
    )["artifact_dir"].name
    new = _sweep(tmp_path, config)
    pair = [old, new]
    result = prepare_run_comparison(tmp_path, run_ids=pair)
    assert result.results.fingerprint_status.tolist() == ["partial", "available"]
    assert result.results.comparison_status.eq("unverified").all()
    assert result.results.comparison_issues.eq("environment").all()
    assert pd.isna(result.results.environment_sha256.iloc[0])
    with pytest.raises(WorkflowError, match="Missing runtime environment"):
        prepare_run_comparison(tmp_path, run_ids=pair, strict=True)
