"""Analysis utilities for PolyDDI M3 signal mining."""

from .signal_detection import SignalConfig, compute_prr_chi2, mine_triplet_signals

__all__ = ["SignalConfig", "compute_prr_chi2", "mine_triplet_signals"]
