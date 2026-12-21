"""Compatibility imports for alphaforge.research.data_loading."""

from alphaforge.research.data_loading import (
    load_market_data_from_config,
    load_trading_calendar_from_config,
    load_symbol_metadata_from_config,
    load_corporate_actions_from_config,
    load_fundamentals_from_config,
    load_shares_outstanding_from_config,
    load_classifications_from_config,
    load_memberships_from_config,
    load_borrow_availability_from_config,
    load_trading_status_from_config,
    load_benchmark_returns_from_config,
    dataset_requires_benchmark_returns,
    dataset_requires_fundamentals,
    dataset_requires_shares_outstanding,
    dataset_requires_memberships,
    dataset_requires_trading_status,
    dataset_membership_indexes,
)

__all__ = [
    "load_market_data_from_config", "load_trading_calendar_from_config",
    "load_symbol_metadata_from_config", "load_corporate_actions_from_config",
    "load_fundamentals_from_config", "load_shares_outstanding_from_config",
    "load_classifications_from_config", "load_memberships_from_config",
    "load_borrow_availability_from_config", "load_trading_status_from_config",
    "load_benchmark_returns_from_config",
]
