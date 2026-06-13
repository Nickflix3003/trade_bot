"""TG-07 – Feature boundary-case tests.

Covers the specific gaps listed in TG-07:
  - SMA==0 momentum branch (sma > 0 guard in momentum)
  - _volatility with < vol_window+1 closes -> 0
  - _volatility with exactly 1 return (len(rets) < 2) -> 0
  - _rsi with insufficient history -> 0
  - _zscore with insufficient history -> 0
  - _drawdown with empty closes -> 0
  - FeatureExtractor.dim and .warmup values
  - position_weight clamped to [-1, 1]
"""

from __future__ import annotations

import math

import pytest

from trade_bot.lab.features import FeatureExtractor

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def fe() -> FeatureExtractor:
    """Default FeatureExtractor for most tests."""
    return FeatureExtractor()


# ---------------------------------------------------------------------------
# dim / warmup
# ---------------------------------------------------------------------------

class TestDimWarmup:
    def test_dim_default(self, fe):
        # return_horizons=(1,5,20) -> 3
        # momentum_windows=(10,50) -> 2
        # vol, rsi, zscore, drawdown -> 4
        # include_position=True -> 1
        # total = 10
        assert fe.dim == 10

    def test_dim_no_position(self):
        fe2 = FeatureExtractor(include_position=False)
        assert fe2.dim == 9

    def test_dim_custom_horizons(self):
        fe2 = FeatureExtractor(return_horizons=(1, 2), momentum_windows=(5,), include_position=False)
        # 2 + 1 + 4 = 7
        assert fe2.dim == 7

    def test_warmup_default(self, fe):
        # max(20+1, 50, 20+1, 14+1, 20, 60) = max(21, 50, 21, 15, 20, 60) = 60
        assert fe.warmup == 60

    def test_warmup_custom(self):
        fe2 = FeatureExtractor(
            return_horizons=(1,),
            momentum_windows=(5,),
            vol_window=10,
            rsi_window=7,
            zscore_window=10,
            drawdown_window=30,
        )
        # max(1+1, 5, 10+1, 7+1, 10, 30) = max(2, 5, 11, 8, 10, 30) = 30
        assert fe2.warmup == 30

    def test_extract_length_matches_dim(self, fe):
        closes = [100.0] * (fe.warmup + 10)
        result = fe.extract(closes, position_weight=0.0)
        assert len(result) == fe.dim

    def test_extract_length_no_position(self):
        fe2 = FeatureExtractor(include_position=False)
        closes = [100.0] * (fe2.warmup + 10)
        result = fe2.extract(closes, position_weight=0.5)
        assert len(result) == fe2.dim


# ---------------------------------------------------------------------------
# Position clamping
# ---------------------------------------------------------------------------

class TestPositionClamping:
    def test_position_above_1_clamped_to_1(self, fe):
        closes = [100.0] * (fe.warmup + 10)
        result = fe.extract(closes, position_weight=5.0)
        position_feat = result[-1]
        assert position_feat == 1.0

    def test_position_below_neg1_clamped_to_neg1(self, fe):
        closes = [100.0] * (fe.warmup + 10)
        result = fe.extract(closes, position_weight=-3.5)
        position_feat = result[-1]
        assert position_feat == -1.0

    def test_position_zero_stays_zero(self, fe):
        closes = [100.0] * (fe.warmup + 10)
        result = fe.extract(closes, position_weight=0.0)
        position_feat = result[-1]
        assert position_feat == 0.0

    def test_position_0_5_unchanged(self, fe):
        closes = [100.0] * (fe.warmup + 10)
        result = fe.extract(closes, position_weight=0.5)
        position_feat = result[-1]
        assert position_feat == pytest.approx(0.5)

    def test_position_boundary_exact_1(self, fe):
        closes = [100.0] * (fe.warmup + 10)
        result = fe.extract(closes, position_weight=1.0)
        assert result[-1] == 1.0

    def test_position_boundary_exact_neg1(self, fe):
        closes = [100.0] * (fe.warmup + 10)
        result = fe.extract(closes, position_weight=-1.0)
        assert result[-1] == -1.0

    def test_position_not_in_result_when_disabled(self):
        fe2 = FeatureExtractor(include_position=False)
        closes = [100.0] * (fe2.warmup + 10)
        # pass absurd position_weight — should not appear
        result_no = fe2.extract(closes, position_weight=99.0)
        result_yes = FeatureExtractor(include_position=True).extract(closes, position_weight=99.0)
        assert len(result_no) == len(result_yes) - 1


# ---------------------------------------------------------------------------
# Momentum: SMA == 0 branch
# ---------------------------------------------------------------------------

class TestMomentumSmaZero:
    def test_sma_zero_closes_yields_zero_momentum(self):
        """When every close in the window is 0, sma==0 -> momentum feature must be 0."""
        fe2 = FeatureExtractor(
            return_horizons=(),
            momentum_windows=(5,),
            include_position=False,
        )
        # All-zero closes; we need at least 5 to compute SMA
        closes = [0.0] * 10
        # Call extract directly – _volatility etc. will also get computed.
        # We just need to verify the momentum slot doesn't blow up and returns 0.
        result = fe2.extract(closes, position_weight=0.0)
        # momentum is the first (and only) return+momentum feature: index 0
        assert result[0] == 0.0

    def test_sma_zero_last_element_with_mixed_zeros(self):
        """last / sma would be nan if sma==0; the guard returns 0 instead."""
        fe2 = FeatureExtractor(
            return_horizons=(),
            momentum_windows=(3,),
            include_position=False,
        )
        closes = [0.0, 0.0, 0.0, 5.0]  # last=5, but SMA of last 3 includes 2 zeros
        # SMA = (0+0+5)/3 = 5/3 > 0 -> no guard triggered; just checking no crash
        result = fe2.extract(closes, position_weight=0.0)
        assert math.isfinite(result[0])

    def test_sma_exactly_zero_with_full_window_of_zeros(self):
        """Construct a case where every value in the window is 0 -> sma==0 -> returns 0."""
        w = 4
        fe2 = FeatureExtractor(
            return_horizons=(),
            momentum_windows=(w,),
            include_position=False,
        )
        closes = [0.0] * (w + 2)  # enough length, all zeros
        result = fe2.extract(closes)
        assert result[0] == 0.0


# ---------------------------------------------------------------------------
# _volatility boundary cases
# ---------------------------------------------------------------------------

class TestVolatilityBoundary:
    def test_volatility_insufficient_history_returns_zero(self, fe):
        """Less than vol_window+1 closes must return 0."""
        closes = [100.0] * fe.vol_window  # exactly vol_window, need vol_window+1
        assert fe._volatility(closes) == 0.0

    def test_volatility_empty_returns_zero(self, fe):
        assert fe._volatility([]) == 0.0

    def test_volatility_one_close_returns_zero(self, fe):
        assert fe._volatility([100.0]) == 0.0

    def test_volatility_exactly_vol_window_returns_zero(self, fe):
        """vol_window closes: still insufficient (need vol_window+1 for one return)."""
        closes = [100.0 + i for i in range(fe.vol_window)]
        assert fe._volatility(closes) == 0.0

    def test_volatility_one_return_window_returns_zero(self):
        """If _returns yields only 1 value (len < 2), return 0 (can't compute variance)."""
        # vol_window=2 -> needs 3 closes for len(rets)==2, but if we give exactly 3
        # identical closes the returns are [0.0, 0.0] -> variance computable.
        # To hit len(rets)<2: provide exactly vol_window+1 closes where one price is 0
        # so _returns skips it, giving only 1 usable return.
        fe2 = FeatureExtractor(vol_window=2)
        # seg = closes[-(2+1):] = closes[-3:]
        # _returns: for i in 1..2: seg[i]/seg[i-1]-1 if seg[i-1]>0
        # Make seg = [0.0, 5.0, 6.0]: seg[0]=0 -> skipped; only 1 return (6/5-1)
        closes = [0.0, 0.0, 5.0, 6.0]  # len=4 >= vol_window+1=3; seg[-3:]=[0,5,6]
        assert fe2._volatility(closes) == 0.0

    def test_volatility_positive_with_sufficient_data(self, fe):
        """Enough data and real variation -> should produce a non-zero result."""
        closes = [100.0 * (1.01 ** i) for i in range(fe.vol_window + 5)]
        vol = fe._volatility(closes)
        assert vol != 0.0
        # tanh(x)*2-1 is in [-1, 2)
        assert -1.0 <= vol < 2.0

    def test_volatility_constant_series_returns_neg_one(self, fe):
        """Constant closes -> daily_vol==0 -> tanh(0)*2-1 = -1."""
        closes = [100.0] * (fe.vol_window + 5)
        vol = fe._volatility(closes)
        assert vol == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# _rsi boundary cases
# ---------------------------------------------------------------------------

class TestRsiBoundary:
    def test_rsi_insufficient_history_returns_zero(self, fe):
        """Fewer than rsi_window+1 closes -> 0."""
        closes = [100.0] * fe.rsi_window  # exactly rsi_window, need rsi_window+1
        assert fe._rsi(closes) == 0.0

    def test_rsi_empty_returns_zero(self, fe):
        assert fe._rsi([]) == 0.0

    def test_rsi_one_close_returns_zero(self, fe):
        assert fe._rsi([100.0]) == 0.0

    def test_rsi_exactly_rsi_window_returns_zero(self, fe):
        closes = [100.0 + i for i in range(fe.rsi_window)]
        assert fe._rsi(closes) == 0.0

    def test_rsi_flat_series_avg_gain_plus_loss_zero(self, fe):
        """Perfectly flat prices -> avg_gain+avg_loss==0 -> returns 0."""
        closes = [50.0] * (fe.rsi_window + 5)
        assert fe._rsi(closes) == 0.0

    def test_rsi_just_enough_history(self, fe):
        """Exactly rsi_window+1 closes -> should NOT return 0 (for non-flat data)."""
        closes = [100.0 * (1.01 ** i) for i in range(fe.rsi_window + 1)]
        val = fe._rsi(closes)
        assert val != 0.0
        assert -1.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# _zscore boundary cases
# ---------------------------------------------------------------------------

class TestZscoreBoundary:
    def test_zscore_insufficient_history_returns_zero(self, fe):
        """Fewer than zscore_window closes -> 0."""
        closes = [100.0] * (fe.zscore_window - 1)
        assert fe._zscore(closes) == 0.0

    def test_zscore_empty_returns_zero(self, fe):
        assert fe._zscore([]) == 0.0

    def test_zscore_one_close_returns_zero(self, fe):
        assert fe._zscore([100.0]) == 0.0

    def test_zscore_constant_series_sd_zero_returns_zero(self, fe):
        """Constant prices -> sd==0 -> returns 0 (no division by zero)."""
        closes = [42.0] * (fe.zscore_window + 5)
        assert fe._zscore(closes) == 0.0

    def test_zscore_exactly_window_length(self, fe):
        """Exactly zscore_window closes -> should compute (not return 0 for varied data)."""
        closes = [100.0 + i for i in range(fe.zscore_window)]
        val = fe._zscore(closes)
        # Last bar is the max in a rising series -> positive zscore
        assert val > 0.0
        assert -1.0 <= val <= 1.0

    def test_zscore_result_bounded(self, fe):
        """tanh output must stay in [-1, 1]."""
        closes = [100.0 * (1.05 ** i) for i in range(fe.zscore_window + 10)]
        val = fe._zscore(closes)
        assert -1.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# _drawdown boundary cases
# ---------------------------------------------------------------------------

class TestDrawdownBoundary:
    def test_drawdown_empty_returns_zero(self, fe):
        assert fe._drawdown([]) == 0.0

    def test_drawdown_single_close(self, fe):
        """Single close -> seg=[close], peak==close -> drawdown = 0."""
        assert fe._drawdown([100.0]) == pytest.approx(0.0)

    def test_drawdown_all_zeros_returns_zero(self, fe):
        """All-zero closes -> peak==0 -> guard returns 0."""
        closes = [0.0] * 10
        assert fe._drawdown(closes) == 0.0

    def test_drawdown_at_peak_is_zero(self, fe):
        """If current close equals the peak, drawdown is 0."""
        closes = [100.0] * (fe.drawdown_window + 5)
        assert fe._drawdown(closes) == pytest.approx(0.0)

    def test_drawdown_below_peak_is_negative(self, fe):
        """After a drop, drawdown should be negative."""
        closes = [100.0] * (fe.drawdown_window - 1) + [100.0, 80.0]
        dd = fe._drawdown(closes)
        assert dd < 0.0
        assert dd >= -1.0  # bounded to [-1, 0]

    def test_drawdown_insufficient_history_still_works(self, fe):
        """_drawdown uses closes[-w:] so any non-empty input is fine."""
        closes = [100.0, 90.0]
        dd = fe._drawdown(closes)
        # peak in window = 100, last = 90 -> 90/100-1 = -0.1
        assert dd == pytest.approx(-0.1)

    def test_drawdown_uses_rolling_window(self, fe):
        """Old peaks outside the drawdown_window are ignored."""
        w = fe.drawdown_window
        # A huge peak at the very start, then flat at 100
        closes = [10_000.0] + [100.0] * (w + 5)
        dd = fe._drawdown(closes)
        # The window [-w:] no longer includes the 10_000 spike -> dd should be 0 (at peak of flat region)
        assert dd == pytest.approx(0.0)
