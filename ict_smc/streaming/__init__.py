"""Streaming (incremental, bar-by-bar) detectors.

These complement the vectorized top-level API for live/streaming use: each
detector is a state machine whose ``update(bar)`` consumes exactly one bar
and returns the signals confirmed ON that bar. A signal's timestamp is the
bar on which it became knowable — never the bar where the pattern "started" —
which makes the output prefix-invariant: feeding bars 0..n always yields
exactly the signals the full run emitted on bars 0..n. The test suite
enforces that property, because it is what rules out lookahead bias.

Typical use::

    from ict_smc.streaming import FVGDetector, run

    detector = FVGDetector()
    for bar in live_feed:          # or: signals = run(detector, df)
        for signal in detector.update(bar):
            handle(signal)
"""

from .fvg import FVGDetector
from .order_block import OrderBlockDetector
from .sessions import SessionDetector
from .structure import StructureDetector
from .types import Bar, Detector, Signal, iter_bars, run

__all__ = [
    "Bar",
    "Detector",
    "FVGDetector",
    "OrderBlockDetector",
    "SessionDetector",
    "Signal",
    "StructureDetector",
    "iter_bars",
    "run",
]
