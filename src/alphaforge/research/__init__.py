"""Config-driven research entry points that run without the command line."""

from alphaforge.common.errors import WorkflowError
from alphaforge.research.parameter_sweep import run_signal_parameter_sweep
from alphaforge.research.pipeline import (
    ExperimentInputs,
    build_dataset_from_config,
    load_experiment_inputs,
    run_backtest_from_config,
)
from alphaforge.research.walk_forward import (
    WalkForwardResult,
    run_walk_forward_parameter_selection,
    run_walk_forward_with_details,
)

__all__ = [
    "ExperimentInputs",
    "WalkForwardResult",
    "WorkflowError",
    "build_dataset_from_config",
    "load_experiment_inputs",
    "run_backtest_from_config",
    "run_signal_parameter_sweep",
    "run_walk_forward_parameter_selection",
    "run_walk_forward_with_details",
]
