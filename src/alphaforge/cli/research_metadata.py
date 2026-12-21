"""Compatibility imports for alphaforge.research.metadata."""

from alphaforge.research.metadata import (
    build_artifact_research_context,
    build_research_context_metadata,
    build_config_snapshot,
    restore_config_snapshot,
    build_dataset_feature_metadata_from_config,
    build_signal_pipeline_metadata_from_config,
    build_research_metadata_from_config,
    series_to_metadata_dict,
    dataframe_records,
    scalar_or_none,
)

__all__ = [
    "build_artifact_research_context", "build_config_snapshot",
    "build_dataset_feature_metadata_from_config", "build_research_context_metadata",
    "build_research_metadata_from_config", "build_signal_pipeline_metadata_from_config",
    "dataframe_records", "restore_config_snapshot", "scalar_or_none", "series_to_metadata_dict",
]
