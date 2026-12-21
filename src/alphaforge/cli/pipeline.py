"""Compatibility imports for alphaforge.research.pipeline."""

from alphaforge.research.pipeline import (
    ExperimentInputs,
    active_input_roles,
    load_experiment_inputs,
    build_dataset_from_config,
    build_dataset_from_market_data,
    add_signal_from_config,
    build_weights_from_config,
    run_backtest_from_config,
    maybe_attach_benchmark_to_backtest,
    attach_benchmark_to_backtest,
    align_benchmark_to_backtest,
    run_backtest_with_config,
    require_signal_config,
    require_portfolio_config,
    require_backtest_config,
    signal_parameters_from_config,
)

__all__ = [
    "ExperimentInputs", "active_input_roles", "load_experiment_inputs", "add_signal_from_config",
    "build_dataset_from_config", "build_dataset_from_market_data", "build_weights_from_config",
    "align_benchmark_to_backtest", "attach_benchmark_to_backtest",
    "maybe_attach_benchmark_to_backtest", "run_backtest_from_config", "run_backtest_with_config",
    "require_backtest_config", "require_portfolio_config", "require_signal_config",
    "signal_parameters_from_config",
]
