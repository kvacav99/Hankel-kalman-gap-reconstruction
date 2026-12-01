"""gapfill: reconstruction of long gaps in half-hourly electricity demand records.

Modules
-------
core       the method itself: screening, slow channel, fast channel, smoothers
proposed   the complete method (`reconstruct_gap`) and its ablations
baselines  the competing methods used in the benchmark
"""
from .core import DAILY
from .proposed import reconstruct_gap

__all__ = ["DAILY", "reconstruct_gap"]
