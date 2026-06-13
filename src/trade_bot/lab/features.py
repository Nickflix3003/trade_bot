"""Leak-free feature engineering for learning agents.

Every feature is computed from history *up to and including the current bar only*
— never the future — and normalised with rolling/expanding statistics rather than
full-sample ones (full-sample normalisation is a classic, silent look-ahead leak).

The exact same :class:`FeatureExtractor` is used to train the RL agent and to drive
it live inside the engine, so the observation the agent learns on is byte-for-byte
the observation it acts on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureExtractor:
    return_horizons: tuple[int, ...] = (1, 5, 20)
    momentum_windows: tuple[int, ...] = (10, 50)
    vol_window: int = 20
    rsi_window: int = 14
    zscore_window: int = 20
    drawdown_window: int = 60
    include_position: bool = True

    @property
    def warmup(self) -> int:
        return max(
            max(self.return_horizons) + 1,
            max(self.momentum_windows),
            self.vol_window + 1,
            self.rsi_window + 1,
            self.zscore_window,
            self.drawdown_window,
        )

    @property
    def dim(self) -> int:
        n = len(self.return_horizons) + len(self.momentum_windows) + 1 + 1 + 1 + 1  # vol,rsi,z,dd
        if self.include_position:
            n += 1
        return n

    def extract(self, closes, position_weight: float = 0.0) -> list[float]:
        """Return a fixed-length, bounded feature vector for the latest bar.

        ``closes`` is the sequence of closes up to and including the current bar.
        Insufficient history yields neutral (0) features for the affected entries.
        """
        feats: list[float] = []
        n = len(closes)
        last = closes[-1] if closes else 0.0

        # multi-horizon returns (tanh-squashed so they're O(1))
        for h in self.return_horizons:
            if n > h and closes[-h - 1] > 0:
                r = closes[-1] / closes[-h - 1] - 1.0
                feats.append(math.tanh(r * 5.0))
            else:
                feats.append(0.0)

        # momentum: price / SMA(window) - 1
        for w in self.momentum_windows:
            if n >= w:
                sma = sum(closes[-w:]) / w
                feats.append(math.tanh((last / sma - 1.0) * 5.0) if sma > 0 else 0.0)
            else:
                feats.append(0.0)

        # rolling realised volatility (annualised-ish, squashed)
        feats.append(self._volatility(closes))
        # RSI in [-1, 1]
        feats.append(self._rsi(closes))
        # z-score of price vs rolling mean (squashed)
        feats.append(self._zscore(closes))
        # drawdown from rolling peak in [-1, 0]
        feats.append(self._drawdown(closes))

        if self.include_position:
            feats.append(max(-1.0, min(1.0, position_weight)))
        return feats

    # -- individual indicators ------------------------------------------- #
    def _returns(self, closes, w):
        seg = closes[-(w + 1):]
        return [seg[i] / seg[i - 1] - 1.0 for i in range(1, len(seg)) if seg[i - 1] > 0]

    def _volatility(self, closes) -> float:
        if len(closes) < self.vol_window + 1:
            return 0.0
        rets = self._returns(closes, self.vol_window)
        if len(rets) < 2:
            return 0.0
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)  # sample variance
        daily_vol = math.sqrt(var)
        # ~2% daily vol -> ~0.5 feature; squashed and centred
        return math.tanh(daily_vol * 40.0) * 2.0 - 1.0

    def _rsi(self, closes) -> float:
        """Wilder's RSI (EMA-smoothed gains/losses), rescaled to [-1, 1].

        Bounded to a recent window (4×rsi_window) so the EMA seed doesn't depend on
        the full history — keeps the feature leak-free and identical whether the env
        or the live strategy passes a long or a bounded close series."""
        w = self.rsi_window
        if len(closes) < w + 1:
            return 0.0
        closes = closes[-(4 * w + 1):]
        gains, losses = [], []
        for i in range(1, len(closes)):
            ch = closes[i] - closes[i - 1]
            gains.append(max(ch, 0.0))
            losses.append(max(-ch, 0.0))
        avg_gain = sum(gains[:w]) / w  # seed with the simple average...
        avg_loss = sum(losses[:w]) / w
        for i in range(w, len(gains)):  # ...then Wilder-smooth (EMA, alpha=1/w)
            avg_gain = (avg_gain * (w - 1) + gains[i]) / w
            avg_loss = (avg_loss * (w - 1) + losses[i]) / w
        if avg_gain + avg_loss == 0:
            return 0.0
        rsi01 = avg_gain / (avg_gain + avg_loss)  # equivalent to RSI/100
        return rsi01 * 2.0 - 1.0                  # -1..1

    def _zscore(self, closes) -> float:
        w = self.zscore_window
        if len(closes) < w:
            return 0.0
        seg = closes[-w:]
        mean = sum(seg) / w
        var = sum((c - mean) ** 2 for c in seg) / w
        sd = math.sqrt(var)
        if sd == 0:
            return 0.0
        return math.tanh((closes[-1] - mean) / sd / 2.0)

    def _drawdown(self, closes) -> float:
        w = self.drawdown_window
        if not closes:
            return 0.0
        seg = closes[-w:]
        peak = max(seg)
        if peak <= 0:
            return 0.0
        return closes[-1] / peak - 1.0  # in [-1, 0]
