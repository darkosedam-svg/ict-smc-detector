"""Tests for the streaming detectors.

The prefix-invariance test is the important one: it is the property that
rules out lookahead bias in an incremental detector.
"""

import numpy as np
import pandas as pd
import pytest

from ict_smc.streaming import (
    FVGDetector,
    OrderBlockDetector,
    SessionDetector,
    StructureDetector,
    run,
)

DETECTORS = {
    "fvg": FVGDetector,
    "order_block": OrderBlockDetector,
    "structure": StructureDetector,
    "sessions": SessionDetector,
}


@pytest.fixture(scope="module")
def fixture_df() -> pd.DataFrame:
    """Deterministic synthetic 15m OHLCV with regime-switching drift so every
    detector fires (same construction as the research suite's fixture)."""
    n, seed = 5000, 42
    rng = np.random.RandomState(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    regime = np.repeat(rng.choice([-1.0, 0.0, 1.0], size=n // 50 + 1), 50)[:n]
    returns = regime * 8e-4 + rng.normal(0, 1.6e-3, n)
    close = 40000.0 * np.exp(np.cumsum(returns))
    open_ = np.concatenate([[40000.0], close[:-1]])
    spread = np.abs(rng.normal(0, 1.1e-3, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 1.1e-3, n)) * close
    volume = np.abs(rng.normal(100, 30, n))
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    df.index.name = "timestamp"
    return df.round(2)


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_prefix_invariance(name, fixture_df):
    """Signals on bars 0..n must be identical whether the detector saw only
    those bars or the whole series — i.e. no future bar can change the past."""
    detector_cls = DETECTORS[name]
    full = run(detector_cls(), fixture_df)
    for n in [250, 1000, 2500, 4999]:
        prefix_df = fixture_df.iloc[:n]
        cutoff = prefix_df.index[-1]
        prefix_signals = run(detector_cls(), prefix_df)
        expected = [s for s in full if s.timestamp <= cutoff]
        assert [s.key() for s in prefix_signals] == [s.key() for s in expected]


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_detectors_fire_on_fixture(name, fixture_df):
    assert len(run(DETECTORS[name](), fixture_df)) > 0


def test_structure_choch_flips_trend():
    """First break against the prior trend must be CHoCH, not BOS."""
    idx = pd.date_range("2024-01-01", periods=40, freq="15min", tz="UTC")
    prices = (
        [100, 101, 102, 103, 104, 103, 102, 101, 102, 103]
        + [105, 106, 107, 108, 109, 108, 107, 106, 105, 104]
        + [103, 102, 101, 100, 99, 100, 101, 102, 101, 100]
        + [99, 98, 97, 96, 95, 94, 93, 92, 91, 90]
    )
    df = pd.DataFrame(
        {
            "open": prices,
            "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices],
            "close": prices,
            "volume": [1.0] * 40,
        },
        index=idx,
    )
    signals = run(StructureDetector(), df)
    kinds = [(s.kind, s.direction) for s in signals if s.kind in ("bos", "choch")]
    assert ("bos", "bullish") in kinds
    first_bear = next(k for k in kinds if k[1] == "bearish")
    assert first_bear[0] == "choch"


def test_fvg_mitigation_emitted(fixture_df):
    signals = run(FVGDetector(), fixture_df)
    kinds = {s.kind for s in signals}
    assert "fvg_created" in kinds and "fvg_mitigated" in kinds
