"""Calibrated pre-heat quantiles from the episode log (spec §3.6).

The published ``p50 / p80 / p90`` minutes are the simulated minutes × a quantile of the
logged ``actual / predicted`` ratios. The ratios are taken from the
:data:`LAST_EPISODES` most recent heat-ups, live ones first (legacy entries migrated
from v0.5 only fill up to that number), each weighted by its age like the archive
(``max(0.15, 0.5^(age / 60 d))``), and pooled with a prior sample
:data:`PRIOR_RATIOS` (median 1.0, p80 1.25) of weight 1 per value, i.e. worth
:data:`PRIOR_WEIGHT` fresh episodes. This is the v0.5 correction without its
"inactive below 5 episodes" cliff: an empty log gives the prior, every episode moves it.

The quantile is the weighted inverse CDF: the smallest ratio whose cumulative weight
exceeds ``q`` of the total. On the prior alone that is 1.0 at ``q = 0.5`` and 1.25 at
``q = 0.8`` -- the prior's stated median and p80. The multiplier is clamped to
[:data:`MIN_MULT`, :data:`MAX_MULT`]; the quantile is non-decreasing in ``q``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .episodes import EpisodeLog
from .features import ARCHIVE_HALF_LIFE_D, ARCHIVE_WEIGHT_FLOOR

LAST_EPISODES = 60
PRIOR_RATIOS = (0.85, 0.95, 1.0, 1.1, 1.25)
PRIOR_WEIGHT = 5.0  # the prior sample counts as this many fresh episodes
HALF_LIFE_DAYS = ARCHIVE_HALF_LIFE_D  # recency weight of the archive (spec §3)
MIN_RECENCY_WEIGHT = ARCHIVE_WEIGHT_FLOOR
MIN_MULT = 0.7
MAX_MULT = 2.0
_DAY_S = 86400.0


def recency_weight(age_s: float) -> float:
    """Weight of a heat-up ``age_s`` seconds old (a future one counts as new)."""
    age_d = max(0.0, age_s) / _DAY_S
    return max(MIN_RECENCY_WEIGHT, 0.5 ** (age_d / HALF_LIFE_DAYS))


@dataclass(frozen=True)
class Calibration:
    """Weighted ratio sample (sorted, prior included) and the number of logged
    heat-ups that entered it (``episodes``)."""

    ratios: tuple[float, ...]
    weights: tuple[float, ...]
    episodes: int

    @classmethod
    def from_log(cls, log: EpisodeLog, now_ts: float) -> Calibration:
        usable = [(ep, r) for ep in log.entries if (r := ep.ratio) is not None]
        usable.sort(key=lambda er: (er[0].legacy, -er[0].ts))  # live first, newest first
        chosen = usable[:LAST_EPISODES]
        w_prior = PRIOR_WEIGHT / len(PRIOR_RATIOS)
        pairs = [(r, w_prior) for r in PRIOR_RATIOS]
        pairs += [(r, recency_weight(now_ts - ep.ts)) for ep, r in chosen]
        pairs.sort()
        return cls(tuple(r for r, _ in pairs), tuple(w for _, w in pairs), len(chosen))

    def quantile(self, q: float) -> float:
        """Ratio multiplier at level ``q`` (0 < q < 1), clamped to [0.7, 2.0]."""
        if not (0.0 < q < 1.0):  # also rejects NaN
            raise ValueError(f"quantile level must be in (0, 1), got {q}")
        total = math.fsum(self.weights)
        cut = q * total + 1e-9 * total  # ties at the cut go to the upper value
        cum = 0.0
        value = self.ratios[-1]
        for r, w in zip(self.ratios, self.weights, strict=True):
            cum += w
            if cum > cut:
                value = r
                break
        return min(MAX_MULT, max(MIN_MULT, value))
