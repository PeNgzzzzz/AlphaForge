"""Shared fixtures for offline study tests."""

from pathlib import Path

import pytest

from alphaforge.common.config import AlphaForgeConfig, parse_pipeline_config

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


@pytest.fixture(scope="module")
def djia_config():
    """Bind synthetic files before path validation, even on a checkout without market data."""
    path = Path(__file__).resolve().parents[1] / "configs/studies/djia_walk_forward.toml"

    def build(
        prices: Path, *, memberships: Path | None = None, benchmark: Path | None = None,
    ) -> AlphaForgeConfig:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        raw["data"]["path"] = str(prices)
        if memberships is not None:
            raw["memberships"]["path"] = str(memberships)
        if benchmark is None:
            del raw["benchmark"]
        else:
            raw["benchmark"]["path"] = str(benchmark)
        return parse_pipeline_config(raw, config_path=path)

    return build
