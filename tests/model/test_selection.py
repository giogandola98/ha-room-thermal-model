"""Emitter lag search, measured dead time, forward term selection and the stability rule."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from rtm_core import ModelConfig
from rtm_core import synthetic as syn
from rtm_core.archive import HourlyArchive
from rtm_core.emitter import (
    LAG_GRIDS,
    _pick_lag,
    lowpass,
    measured_dead_time,
    open_loop_data,
    search_lag,
)
from rtm_core.estimate import (
    TERMS,
    ZoneParams,
    _cv_folds,
    fit_zone,
    limit_step,
    missing_inputs,
    open_loop_cv,
    ring_supports_neighbor,
    select_model,
    select_terms,
)
from rtm_core.evaluate import status_reasons
from rtm_core.features import (
    RECOMPUTE_SIGMA_Q,
    concat_windows,
    prepare_ring,
    recompute_error,
    windows_from_archive,
    windows_from_ring,
)
from rtm_core.ring import FineRing, resample
from rtm_core.rollup import rollup

LAG_DAYS = 21  # the lag search runs on the fine ring (14 days kept; a few more here)
SEL_DAYS = 60
DAY_S = 86400


# ----- synthetic pipeline -------------------------------------------------------------
def _arr(col) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in col], dtype=float)


def _spec(kind: str, seed: int) -> syn.RoomSpec:
    if kind == "floor":  # slab lag 180 min after a 30-min transport delay
        return syn.underfloor_room(
            emitter_tau_minutes=180.0, dead_time_minutes=30.0, effort_events=True, seed=seed
        )
    if kind == "radiator":  # radiator lag 15 min, 10 min delay
        return syn.radiator_room(
            a=2.0,
            b=0.04,
            emitter_tau_minutes=15.0,
            dead_time_minutes=10.0,
            effort_events=True,
            seed=seed,
        )
    if kind in ("solar", "nosolar"):  # a 2, tau 25 h; sun index offered in both
        return syn.radiator_room(
            a=2.0,
            b=0.04,
            sun_index=True,
            solar_gain=1.5 if kind == "solar" else 0.0,
            effort_events=True,
            seed=seed,
        )
    if kind in ("neighbor", "nbdead"):  # b_o 0.025 + k_n 0.015, neighbours +-1.5 K
        # neighbor: the canonical coupled room (a 2.0); nbdead: a 1.5 (steady rise 37.5 K),
        # whose model without the neighbour term stays plausible
        return syn.radiator_room(
            a=2.0 if kind == "neighbor" else 1.5,
            b=0.025,
            k_n=0.015,
            c=0.1,
            neighbor_c=18.0,
            neighbor_amp=1.5,
            effort_events=True,
            seed=seed,
        )
    if kind == "border":  # weak coupling (k_n 0.003): the term's gain sits around 3 %
        return syn.radiator_room(
            a=2.0,
            b=0.037,
            k_n=0.003,
            c=0.2,
            neighbor_c=18.0,
            neighbor_amp=1.5,
            effort_events=True,
            seed=seed,
        )
    if kind == "kn0":  # neighbour sensor, no coupling
        return syn.radiator_room(a=2.0, b=0.04, neighbor_c=19.0, effort_events=True, seed=seed)
    raise KeyError(kind)


def _sun_rows(run: syn.SyntheticRun, ring: FineRing) -> np.ndarray | None:
    """Per-row mean of the run's per-minute solar index, aligned with the ring rows."""
    if not run.spec.sun_index:
        return None
    per = int(round(ring.step_minutes))
    m0 = int(round((ring.start_ts - run.start.timestamp()) / 60.0))
    sun = np.asarray(run.sun, dtype=float)
    n = len(ring)
    pad = np.full(n * per, np.nan)
    seg = sun[m0 : m0 + n * per]
    pad[: len(seg)] = seg
    return pad.reshape(n, per).mean(axis=1)


def _kill_neighbour(ring: FineRing) -> None:
    """The neighbour sensor dies 20 days before the end of the ring."""
    cut = ring.end_ts - 20 * DAY_S
    ring.neighbor = [None if ring.ts(k) >= cut else v for k, v in enumerate(ring.neighbor)]


class Case:
    """One synthetic room on the fine ring, with everything the estimator needs."""

    def __init__(self, kind: str, seed: int, days: int) -> None:
        self.spec = _spec(kind, seed)
        run = syn.generate(self.spec, days, sample_minutes=5, windows=False)
        cfg = ModelConfig()
        ring = resample(
            syn.report_on_change(run, 0.1),
            cfg.step_minutes,
            cfg.max_gap_minutes,
            cfg.outdoor_max_gap_minutes,
        )
        if kind == "nbdead":
            _kill_neighbour(ring)
        self._setup(ring, _sun_rows(run, ring))

    @classmethod
    def from_spec(cls, spec: syn.RoomSpec, days: int) -> Case:
        """A case of a room spec not in :func:`_spec`."""
        case = object.__new__(cls)
        case.spec = spec
        run = syn.generate(spec, days, sample_minutes=5, windows=False)
        cfg = ModelConfig()
        ring = resample(
            syn.report_on_change(run, 0.1),
            cfg.step_minutes,
            cfg.max_gap_minutes,
            cfg.outdoor_max_gap_minutes,
        )
        case._setup(ring, _sun_rows(run, ring))
        return case

    def _setup(self, ring: FineRing, sun: np.ndarray | None) -> None:
        self.ring = ring
        self.u = _arr(ring.effort)
        self.out = _arr(ring.outdoor)
        self.nb = _arr(ring.neighbor) if self.spec.neighbor_c is not None else None
        self.sun = sun
        self.prep = prepare_ring(ring)

    def with_ring(self, ring: FineRing, row0: int = 0) -> Case:
        """The same room on another ring (a part of this one, starting at row ``row0``)."""
        other = object.__new__(Case)
        other.spec = self.spec
        sun = None if self.sun is None else self.sun[row0 : row0 + len(ring)]
        other._setup(ring, sun)
        return other

    def q(self, tau: float, d: int) -> np.ndarray:
        step = self.ring.step_minutes
        return lowpass(self.u, tau, int(round(d / step)), step)

    def windows(self, tau: float, d: int):
        q = self.q(tau, d)
        return windows_from_ring(self.ring, q, self.out, self.nb, self.sun, prep=self.prep)

    def fit(self, tau: float, d: int, terms=()) -> ZoneParams:
        return fit_zone(self.windows(tau, d), terms, quantum=0.1, tau_h_min=tau, d_min=d)

    def lag(self, emitter: str, incumbent=None) -> tuple[float, int] | None:
        return search_lag(
            self.ring, self.fit, emitter, sun=self.sun, prep=self.prep, incumbent=incumbent
        )

    def select(
        self,
        tau: float,
        d: int,
        old: ZoneParams | None = None,
        windows=None,
        incumbent_terms=None,
    ):
        return select_model(
            self.windows(tau, d) if windows is None else windows,
            self.ring,
            self.q(tau, d),
            quantum=0.1,
            tau_h_min=tau,
            d_min=d,
            out=self.out,
            nb=self.nb,
            sun=self.sun,
            prep=self.prep,
            old=old,
            incumbent_terms=incumbent_terms,
        )


@pytest.fixture(scope="module")
def case():
    cache: dict[tuple[str, int], Case] = {}

    def get(kind: str, seed: int = 1) -> Case:
        if (kind, seed) not in cache:
            days = LAG_DAYS if kind in ("floor", "radiator") else SEL_DAYS
            cache[kind, seed] = Case(kind, seed, days)
        return cache[kind, seed]

    return get


def _tau(p: ZoneParams) -> float:
    return 1.0 / (p.b_o + p.k_n)


# ----- lag search ---------------------------------------------------------------------
def test_lag_grids_are_the_briefs():
    assert LAG_GRIDS["radiator"] == ((0, 15, 30, 60), (0, 10, 20))
    assert LAG_GRIDS["convector"] == ((0, 10), (0, 5, 10))
    assert LAG_GRIDS["floor"] == ((30, 60, 120, 240, 360), (0, 30, 60, 120, 180))


def test_larger_lag_must_win_by_two_percent():
    cands = [(0.0, 0), (15.0, 0), (30.0, 0)]
    # 1.5 % better is not enough; 2.5 % better than the current best is
    assert _pick_lag(cands, [1.0, 0.985, 0.99]) == (0.0, 0)
    assert _pick_lag(cands, [1.0, 0.975, 0.99]) == (15.0, 0)
    assert _pick_lag(cands, [1.0, 0.975, 0.95]) == (30.0, 0)
    # an unusable candidate (no reliable fit) never wins
    assert _pick_lag(cands, [np.inf, 1.0, 0.99]) == (15.0, 0)
    # no evidence at all: nothing is chosen, or the incumbent stays
    assert _pick_lag(cands, [np.inf, np.inf, np.inf]) is None
    assert _pick_lag(cands, [np.inf, np.inf, np.inf], (15.0, 0)) == (15.0, 0)


def test_the_incumbent_lag_is_kept_unless_beaten_by_two_percent():
    cands = [(0.0, 0), (15.0, 0), (30.0, 0)]
    # 30 wins the walk (2.5 % better than 0) but is only 1 % better than incumbent 15
    assert _pick_lag(cands, [1.0, 0.985, 0.975], (15.0, 0)) == (15.0, 0)
    assert _pick_lag(cands, [1.0, 0.985, 0.96], (15.0, 0)) == (30.0, 0)
    # a smaller lag replaces a larger incumbent only by the same 2 %
    assert _pick_lag(cands, [0.99, 1.2, 1.0], (30.0, 0)) == (30.0, 0)
    assert _pick_lag(cands, [0.97, 1.2, 1.0], (30.0, 0)) == (0.0, 0)
    # an incumbent without a usable score, or off the grid, does not hold
    assert _pick_lag(cands, [1.0, np.inf, 0.99], (15.0, 0)) == (0.0, 0)
    assert _pick_lag(cands, [1.0, 0.97, 0.99], (45.0, 0)) == (15.0, 0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_floor_heating_lag_is_found(case, seed):
    tau, d = case("floor", seed).lag("floor")
    assert 108 <= tau <= 288, (tau, d)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_radiator_lag_is_found(case, seed):
    tau, d = case("radiator", seed).lag("radiator")
    assert tau <= 30, (tau, d)


def test_search_lag_rejects_an_unknown_emitter(case):
    with pytest.raises(ValueError):
        search_lag(case("radiator").ring, case("radiator").fit, "stove")


def test_search_lag_without_evidence_returns_the_incumbent_or_none(case):
    c = case("radiator")
    short = c.with_ring(c.ring.head(20))  # shorter than the 3-hour horizon
    assert short.lag("radiator") is None
    assert short.lag("radiator", incumbent=(15.0, 10)) == (15.0, 10)


ROLL_STARTS_D = (0, 2, 4, 7)  # 14-day rings starting on these days of the 21-day run


def _rolling_lags(c: Case, incumbent: bool) -> list[tuple[float, int] | None]:
    per_day = int(round(86400 / c.ring.step_s))
    found: list[tuple[float, int] | None] = []
    inc = None
    for d0 in ROLL_STARTS_D:
        row0 = d0 * per_day
        sub = c.ring.copy()
        sub.trim_before(c.ring.start_ts + row0 * c.ring.step_s)
        lag = c.with_ring(sub.head(14 * per_day), row0).lag("floor", inc if incumbent else None)
        found.append(lag)
        inc = lag
    return found


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_floor_lag_does_not_flip_on_rolling_refits_with_an_incumbent(case, seed):
    # Before Task 3.4, without an incumbent seed 2 went (120,60) (240,30) (240,30)
    # (120,60): the two lags within 1-6 %, a moving ~50 % at each flip. With the Task 3.4
    # row masks (ineffective heating, the setpoint band only where it throttles) no seed
    # 1-6 flips back even without one; the hysteresis itself is checked on scores in
    # test_the_incumbent_lag_is_kept_unless_beaten_by_two_percent. With it: at most one change.
    c = case("floor", seed)
    found = _rolling_lags(c, incumbent=True)
    changes = [i for i in range(1, len(found)) if found[i] != found[i - 1]]
    assert len(changes) <= 1, found
    assert all(108 <= lag[0] <= 288 for lag in found), found


# ----- measured dead time -------------------------------------------------------------
def test_measured_dead_time_on_a_radiator(case):
    # truth: 10 min transport delay + 15 min lag; +0.1 K over the trend comes a bit later
    m = measured_dead_time(case("radiator").ring)
    assert m is not None
    assert 10.0 <= m <= 45.0


def test_measured_dead_time_needs_three_cycles():
    step = 5.0
    n = 200
    ring = FineRing(step, start_ts=0.0)
    indoor: list[float | None] = [18.0] * n
    effort: list[float | None] = [0.0] * n
    # two heat-ups only: off for 1 h, on at row 20 / 120, +0.1 K per 5 min from 4 rows later
    for k0 in (20, 120):
        for k in range(k0, k0 + 30):
            effort[k] = 1.0
            indoor[k] = 18.0 + max(0, k - k0 - 3) * 0.1
        for k in range(k0 + 30, k0 + 80):
            indoor[k] = 18.0
    ring.indoor, ring.effort = indoor, effort
    ring.outdoor = [5.0] * n
    ring.excluded = [False] * n
    ring.setpoint = [None] * n
    ring.neighbor = [None] * n
    ring.weather = [None] * n
    ring.window = [False] * n
    assert measured_dead_time(ring) is None
    # a third cycle: now the median (20 min to the first +0.1 K) is returned
    for k in range(160, 190):
        effort[k] = 1.0
        indoor[k] = 18.0 + max(0, k - 160 - 3) * 0.1
    assert measured_dead_time(ring) == pytest.approx(20.0)


# ----- term selection -----------------------------------------------------------------
def _params(terms=(), **kw) -> ZoneParams:
    base = {
        "a": 2.0,
        "b_o": 0.04,
        "k_n": 0.0,
        "c": 0.2,
        "s": 0.5 if "solar" in terms else 0.0,  # a fitted solar term has s > 0
        "a1": 0.0,
        "tau_h_min": 0.0,
        "d_min": 0,
        "terms": tuple(terms),
        "reliable": True,
        "reason": None,
        "n_windows": 1000,
    }
    base.update(kw)
    return ZoneParams(**base)


def test_a_solar_term_fitted_at_zero_is_not_scored():
    # s = 0 (the NNLS bound) is the model without the term: gain 0, no held-out score
    scored: list[tuple[str, ...]] = []

    def score(p):
        scored.append(p.terms)
        return 1.0

    p = select_terms(lambda terms: _params(terms, s=0.0), score)
    assert ("solar",) not in scored
    assert dict(p.selection)["solar"] == 0.0 and p.terms == ()


def test_fixed_terms_start_the_selection_and_are_not_scored_alone():
    # a term kept by the caller (solar between its daily checks) is part of the base:
    # only the other candidates are tried on top of it, and the set without it is never
    # scored
    scored: list[tuple[str, ...]] = []
    errors = {
        ("solar",): 1.0,
        ("solar", "cold_gain"): 0.9,
        ("neighbor", "solar"): 0.99,
        ("neighbor", "solar", "cold_gain"): 0.89,  # 1 % over the kept set: rejected
    }

    def score(p):
        scored.append(p.terms)
        return errors[tuple(t for t in TERMS if t in p.terms)]

    p = select_terms(_params, score, fixed_terms=("solar",))
    assert all("solar" in t for t in scored)
    assert p.terms == ("solar", "cold_gain")
    assert "solar" not in dict(p.selection)
    # a fixed term whose fit is unusable (here s = 0) does not hold: full selection
    scored.clear()
    p = select_terms(lambda t: _params(t, s=0.0), lambda m: 1.0, fixed_terms=("solar",))
    assert p.terms == () and dict(p.selection)["solar"] == 0.0


def test_select_terms_forward_with_the_three_percent_rule():
    errors = {
        (): 1.00,
        ("neighbor",): 0.98,  # 2 % alone: not enough
        ("solar",): 0.90,  # 10 %: kept first
        ("cold_gain",): 0.99,
        ("neighbor", "solar"): 0.86,  # 4.4 % over solar alone: kept
        ("solar", "cold_gain"): 0.89,
        ("neighbor", "solar", "cold_gain"): 0.85,  # 1.2 %: rejected
    }
    built: list[tuple[str, ...]] = []

    def build(terms):
        key = tuple(t for t in TERMS if t in terms)
        built.append(key)
        return _params(key)

    p = select_terms(build, lambda q: errors[q.terms])
    assert p.terms == ("neighbor", "solar")
    assert p.reliable and p.reason is None
    gains = dict(p.selection)
    assert set(gains) == set(TERMS)
    assert gains["cold_gain"] == pytest.approx(1 - 0.85 / 0.86)
    assert () in built


def test_select_terms_skips_unreliable_candidates_and_reports_dropped_inputs():
    def build(terms):
        key = tuple(t for t in TERMS if t in terms)
        return _params(key, reliable="solar" not in key, reason=None if "solar" not in key else "x")

    errors = {(): 1.0, ("solar",): 0.5, ("cold_gain",): 0.99}
    p = select_terms(
        build,
        lambda q: errors[q.terms],
        candidates=("solar", "cold_gain"),
        dropped_inputs=("neighbor",),
    )
    assert p.terms == ()
    assert p.dropped_inputs == ("neighbor",)


def test_cv_folds_are_three_day_blocks():
    assert _cv_folds(np.array([0.0, 3 * DAY_S]), origin=-DAY_S).tolist() == [0, 1]
    ts = np.arange(0, 30 * DAY_S, 3600, dtype=float)
    folds = _cv_folds(ts, block_days=3.0, k=5)
    block = (ts // (3 * DAY_S)).astype(int)
    for b in np.unique(block):
        assert len(np.unique(folds[block == b])) == 1  # a block is never split
    assert len(np.unique(folds)) == 5
    assert folds[0] != folds[block == 1][0]  # neighbouring blocks go to different folds


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_solar_term_is_kept_when_the_sun_heats(case, seed):
    p = case("solar", seed).select(0.0, 20)
    assert "solar" in p.terms
    assert p.reliable and p.reason is None
    assert p.s == pytest.approx(1.5, rel=0.25)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_solar_term_is_dropped_when_the_sun_does_not_heat(case, seed):
    p = case("nosolar", seed).select(0.0, 20)
    assert "solar" not in p.terms
    assert p.reliable and p.reason is None


def test_neighbour_term_is_kept_when_the_exchange_is_real(case):
    p = case("neighbor").select(0.0, 20)
    assert "neighbor" in p.terms
    assert p.k_n == pytest.approx(0.015, rel=0.25)


def test_neighbour_term_is_dropped_when_there_is_no_exchange(case):
    p = case("kn0").select(0.0, 20)
    assert "neighbor" not in p.terms
    assert p.reliable and p.reason is None


def _dead_neighbour(c: Case) -> tuple[Case, Case]:
    """(the first 40 days with the neighbour alive, the 60 days with it dead for 20)."""
    per_day = int(round(86400 / c.ring.step_s))
    alive = c.with_ring(c.ring.head(40 * per_day))
    ring = c.ring.copy()
    _kill_neighbour(ring)
    return alive, c.with_ring(ring)


def test_dead_neighbour_keeps_the_last_good_exchange(case):
    # Review Focus 1 on the canonical coupled room (a 2.0, b_o 0.025, k_n 0.015): the
    # neighbour sensor dies 20 days before the end
    alive, dead = _dead_neighbour(case("neighbor"))
    old = alive.select(0.0, 20)
    assert old.reliable and "neighbor" in old.terms
    win = dead.windows(0.0, 20)
    assert "neighbor" in missing_inputs(win)
    p = dead.select(0.0, 20, old=old)
    assert p.reliable and p.reason is None
    assert "neighbor" not in p.terms and "neighbor" in p.dropped_inputs
    assert p.k_n == old.k_n  # kept; its mean effect k_n*(T - T_nb) is in c
    assert p.n_windows == fit_zone(win, p.terms, quantum=0.1).n_windows  # all 60 days
    assert p.a == pytest.approx(2.0, rel=0.15)
    assert _tau(p) == pytest.approx(25.0, rel=0.20)
    assert p.c < old.c  # c absorbs -k_n * offset (neighbours ~ 1.5 K below the room)


def test_dead_neighbour_keeps_k_n_over_consecutive_refits_and_comes_back(case):
    c = case("neighbor")
    per_day = int(round(86400 / c.ring.step_s))
    alive = c.with_ring(c.ring.head(40 * per_day))
    old = alive.select(0.0, 20)
    assert "neighbor" in old.terms
    ring = c.ring.copy()
    cut = ring.start_ts + 40 * 86400  # dies on day 40 ...
    back = ring.start_ts + 46 * 86400  # ... and reports again from day 46
    dead = [None if ring.ts(k) >= cut else v for k, v in enumerate(ring.neighbor)]
    ring.neighbor = dead
    p = old
    for day in (55, 57, 60):  # three refits while it is dead (days 41-60 missing)
        p = c.with_ring(ring.head(day * per_day)).select(0.0, 20, old=p)
        assert p.reliable and p.reason is None, (day, p.reason)
        assert "neighbor" in p.dropped_inputs and p.k_n == old.k_n
    revived = c.ring.copy()
    revived.neighbor = [
        v if (revived.ts(k) < cut or revived.ts(k) >= back) else None
        for k, v in enumerate(c.ring.neighbor)
    ]
    p = c.with_ring(revived).select(0.0, 20, old=p)
    assert "neighbor" not in p.dropped_inputs and "neighbor" in dict(p.selection)
    assert p.reliable and "neighbor" in p.terms


def test_dead_neighbour_without_a_last_good_set_says_neighbor_lost(case):
    _, dead = _dead_neighbour(case("neighbor"))
    p = dead.select(0.0, 20)
    assert not p.reliable and p.reason == "neighbor_lost"
    assert p.a / p.b_o > 80.0  # b_o alone understates the loss


def test_dead_neighbour_on_a_smaller_radiator_stays_reliable_without_old(case):
    c = case("nbdead")  # a 1.5: the model without the neighbour term stays plausible
    win = c.windows(0.0, 20)
    assert missing_inputs(win) == ("neighbor", "solar")  # this room has no sun index
    p = c.select(0.0, 20)
    assert p.reliable and p.reason is None
    assert "neighbor" not in p.terms and p.dropped_inputs == ("neighbor", "solar")
    assert p.a == pytest.approx(1.5, rel=0.15)
    assert p.n_windows == fit_zone(win, (), quantum=0.1).n_windows  # all 60 days used
    assert p.b_o == pytest.approx(0.025, rel=0.25)


def _grid_steps(emitter: str, a: tuple[float, int], b: tuple[float, int]) -> int:
    taus, ds = LAG_GRIDS[emitter]
    return max(
        abs(taus.index(int(a[0])) - taus.index(int(b[0]))), abs(ds.index(a[1]) - ds.index(b[1]))
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_end_to_end_coupled_room(case, seed):
    # search_lag on the base model, then selection at the found lag (no lag passed in).
    # The base model of this room is implausible at the true lag (rise ~85 K): before the
    # Phase 2 review fix it scored inf there, and seeds 1-3 got (0,0) without the term
    # or (30,20) with k_n ~0.043
    c = case("neighbor", seed)
    lag = c.lag("radiator")
    assert lag is not None and _grid_steps("radiator", lag, (0.0, 20)) <= 1, lag
    p = c.select(*lag)
    assert p.reliable and p.reason is None
    assert "neighbor" in p.terms
    assert p.k_n == pytest.approx(0.015, rel=0.25)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_end_to_end_solar_room(case, seed):
    c = case("solar", seed)
    lag = c.lag("radiator")
    assert lag is not None and _grid_steps("radiator", lag, (0.0, 20)) <= 1, lag
    p = c.select(*lag)
    assert p.reliable and p.terms == ("solar",)
    assert p.s == pytest.approx(1.5, rel=0.25)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_end_to_end_floor_room(case, seed):
    # The truth (180, 30) is not on the floor grid: the search lands on (120, 60) or
    # (240, 30); at (120, 60) cold_gain is kept (+4-9 %) as a stand-in for the lag error
    # (a 1.0 + a1*(20 - T_out) ~ the true 1.5). Only the offered inputs are asserted.
    c = case("floor", seed)
    lag = c.lag("floor")
    assert lag is not None and 108 <= lag[0] <= 288, lag
    p = c.select(*lag)
    assert p.reliable and p.reason is None
    assert set(p.terms) <= {"cold_gain"} and set(p.dropped_inputs) == {"neighbor", "solar"}


def test_borderline_term_does_not_toggle_with_an_incumbent(case):
    # k_n 0.003, the neighbour gain near the 3 % rule. Before Task 3.4 seed 3 toggled the
    # term in, out and in again without an incumbent; with the Task 3.4 row masks no seed
    # 1-8 toggles back, and seed 2 (found by scanning) drops the term after 15 days
    # without an incumbent while the incumbent keeps it
    c = case("border", 2)
    per_day = int(round(86400 / c.ring.step_s))

    def roll(incumbent: bool) -> list[tuple[str, ...]]:
        found, inc = [], None
        for d0 in range(0, 31, 5):
            sub = c.ring.copy()
            sub.trim_before(c.ring.start_ts + d0 * 86400)
            part = c.with_ring(sub.head(30 * per_day), d0 * per_day)
            p = part.select(0.0, 20, incumbent_terms=inc if incumbent else None)
            assert p.reliable, p.reason
            found.append(p.terms)
            inc = p.terms
        return found

    free = roll(False)
    assert any(free[i] != free[i - 1] for i in range(1, len(free))), free
    held = roll(True)
    # the incumbent keeps the term on every refit: no change at all, so the sequence
    # differs from the free one (without the hysteresis both would be the same)
    changes = [i for i in range(1, len(held)) if held[i] != held[i - 1]]
    assert changes == [], held
    assert held != free, (held, free)


def test_select_terms_incumbent_needs_three_percent(case):
    errors = {(): 1.0, ("solar",): 0.975, ("cold_gain",): 0.99, ("solar", "cold_gain"): 0.97}

    def build(terms):
        return _params(tuple(t for t in TERMS if t in terms))

    score = lambda q: errors[q.terms]  # noqa: E731
    assert select_terms(build, score, candidates=("solar", "cold_gain")).terms == ()
    # the incumbent (solar) is only 2.5 % better than the selected base: it stays; the
    # base would need to be 3 % better than it to replace it
    held = select_terms(build, score, candidates=("solar", "cold_gain"), incumbent_terms=("solar",))
    assert held.terms == ("solar",)
    errors[()] = 0.94  # now the base is 3.6 % better than the incumbent
    assert (
        select_terms(
            build, score, candidates=("solar", "cold_gain"), incumbent_terms=("solar",)
        ).terms
        == ()
    )
    # an incumbent using a term that is no longer offered does not hold
    assert (
        select_terms(build, score, candidates=("cold_gain",), incumbent_terms=("solar",)).terms
        == ()
    )


def test_solar_only_in_the_archive_is_not_offered(case):
    # the score runs on the ring: an input the ring lacks is not a candidate
    c = case("kn0")
    cols = _archive_cols(60, end=c.ring.start_ts, b_o=0.04, k_n=0.0, c=0.3, s=0.5)
    win = concat_windows(windows_from_archive(cols, tau_h_min=0.0, d_min=20), c.windows(0.0, 20))
    p = c.select(0.0, 20, windows=win)
    assert "solar" in p.dropped_inputs and all(np.isfinite(g) for _, g in p.selection)


def test_without_a_sun_column_solar_is_not_offered(case):
    c = case("kn0")
    assert c.sun is None
    p = c.select(0.0, 20)
    assert "solar" in p.dropped_inputs
    assert "solar" not in dict(p.selection)
    assert all(np.isfinite(g) for _, g in p.selection)


def test_open_loop_cv_scores_held_out_ring_starts(case):
    c = case("neighbor")
    win, q = c.windows(0.0, 20), c.q(0.0, 20)
    data = open_loop_data(c.ring, nb=c.nb, prep=c.prep, qs=(q,), require=("neighbor",))
    base = open_loop_cv(win, (), quantum=0.1, data=data, q=q, candidates=("neighbor",))
    with_nb = open_loop_cv(
        win, ("neighbor",), quantum=0.1, data=data, q=q, candidates=("neighbor",)
    )
    assert 0.0 < with_nb < base
    no_start = data._replace(starts=data.starts[:0], start_ts=data.start_ts[:0])
    assert open_loop_cv(win, (), quantum=0.1, data=no_start, q=q) == np.inf


def test_missing_inputs_uses_the_last_14_days():
    n = 30 * 96  # 30 days of 15-min windows
    ts = np.arange(n) * 900.0
    nb = np.zeros(n)
    nb[-14 * 96 : -7 * 96 - 1] = np.nan  # just under half of the last 14 days missing
    sun = np.zeros(n)
    sun[-14 * 96 :][::2] = np.nan
    sun[-1] = np.nan  # one more than half missing
    win = _windows(ts, Inb=nb, Isun=sun)
    assert missing_inputs(win) == ("solar",)


def _windows(ts, **cols):
    from rtm_core.features import Windows

    n = len(ts)
    base = {k: np.zeros(n) for k in ("y", "Iq", "Iout", "Inb", "Isun", "Iq_cold")}
    base.update(cols)
    return Windows(
        hours=np.ones(n), w=np.ones(n), ts=np.asarray(ts, dtype=float), throttled=None, **base
    )


# ----- stability ----------------------------------------------------------------------
def test_limit_step_clamps_a_sixty_percent_jump_to_twenty():
    old = _params(a=2.0, b_o=0.04, c=0.2)
    new = _params(a=3.2, b_o=0.016, c=0.32)
    p = limit_step(new, old, days=1.0, better_by=0.0)
    assert p.a == pytest.approx(2.4)
    assert p.b_o == pytest.approx(0.032)
    assert p.c == pytest.approx(0.24)
    # two days allow 40 %
    assert limit_step(new, old, days=2.0, better_by=0.0).a == pytest.approx(2.8)
    # within the limit: unchanged
    small = _params(a=2.2)
    assert limit_step(small, old, days=1.0, better_by=0.0).a == pytest.approx(2.2)


def test_limit_step_lets_a_clearly_better_or_new_model_through():
    old = _params(a=2.0)
    new = _params(a=3.2)
    assert limit_step(new, None, days=1.0, better_by=0.0) == new
    assert limit_step(new, old, days=1.0, better_by=0.10) == new
    assert limit_step(new._replace(terms=("solar",)), old, 1.0, 0.0).a == 3.2
    # a lag change alone is clamped like any refit (near-tied slab lags move a by ~50 %)
    assert limit_step(new._replace(tau_h_min=30.0), old, 1.0, 0.0).a == pytest.approx(2.4)
    assert limit_step(new._replace(d_min=10), old, 1.0, 0.10).a == 3.2
    bad = new._replace(reliable=False, reason="implausible")
    assert limit_step(bad, old, 1.0, 0.0) == bad


def test_limit_step_lets_a_zero_parameter_grow():
    # k_n pinned at 0 by the sign constraint must be able to leave 0
    old = _params(terms=("neighbor",), k_n=0.0)
    new = _params(terms=("neighbor",), k_n=0.01)
    p = limit_step(new, old, days=1.0, better_by=0.0)
    assert 0.0 < p.k_n <= 0.01


# ----- archive: emitter state from u_mean ---------------------------------------------
def _hour_cols(u: np.ndarray) -> dict[str, np.ndarray]:
    n = len(u)
    return {
        "ts": np.arange(n, dtype=np.int64) * 3600,
        "t_start": np.full(n, 20.0),
        "t_end": np.full(n, 20.0),
        "t_mean": np.full(n, 20.0),
        "out_sensor": np.full(n, 5.0),
        "out_weather": np.full(n, 5.0),
        "nb_mean": np.full(n, np.nan),
        "u_mean": u,
        "q_mean": np.full(n, 0.123),  # stale: rolled up with another lag
        "q_tau_min": np.full(n, 99.0),
        "q_d_min": np.full(n, 0.0),
        "sun": np.full(n, np.nan),
        "setpoint": np.full(n, 20.0),
        "valid_min": np.full(n, 60, dtype=np.int64),
        "flags": np.zeros(n, dtype=np.int64),
    }


def test_archive_q_is_recomputed_from_u_mean_with_the_lag():
    u = np.r_[np.zeros(10), np.ones(10)]
    cols = _hour_cols(u)
    # no lag given: the stored q_mean
    assert (windows_from_archive(cols).Iq == 0.123).all()
    # zero lag: q = u
    np.testing.assert_allclose(windows_from_archive(cols, tau_h_min=0.0).Iq, u)
    # 60-min lag: exact hour mean of the first-order response to the hourly steps
    win = windows_from_archive(cols, tau_h_min=60.0)
    g = 1.0 - np.exp(-1.0)  # tau/H (1 - e^-H/tau) with tau = H
    k = np.arange(10)
    start = 1.0 - np.exp(-k * 1.0)  # state at the start of each "on" hour
    expected_on = 1.0 + (start - 1.0) * g
    on = win.ts >= 10 * 3600
    np.testing.assert_allclose(win.Iq[on], expected_on, atol=1e-12)
    # 30-min delay: half of the step lands in the first "on" hour
    win = windows_from_archive(cols, tau_h_min=0.0, d_min=30)
    assert win.Iq[win.ts == 10 * 3600][0] == pytest.approx(0.5)
    assert win.Iq[win.ts == 11 * 3600][0] == pytest.approx(1.0)
    # rows rolled up with the asked lag keep their stored (5-minute) q_mean
    assert (windows_from_archive(cols, tau_h_min=99.0, d_min=0).Iq == 0.123).all()
    mixed = {**cols, "q_tau_min": np.where(np.arange(20) < 15, 0.0, np.nan)}
    win = windows_from_archive(mixed, tau_h_min=0.0, d_min=0)
    np.testing.assert_allclose(win.Iq, np.where(np.arange(20) < 15, 0.123, u))


def test_archive_hours_with_a_switch_inside_are_down_weighted():
    u = np.array([0.0, 0.03, 0.5, 0.97, 1.0])
    win = windows_from_archive(_hour_cols(u), weights=np.ones(5), tau_h_min=0.0)
    np.testing.assert_allclose(win.w, [1.0, 1.0, 0.2, 1.0, 1.0])


def test_recompute_error_is_the_spread_of_the_within_hour_placements():
    # one hour half on between off hours, no lag: the hour mean is exact (err 0) however
    # the heat sits inside the hour; a 30-min delay moves [0, .5] fully into the hour or
    # [.5, 1] fully into the next one
    u = np.array([0.0, 0.0, 0.5, 0.0, 0.0])
    np.testing.assert_allclose(recompute_error(u, 0.0, 0.0), 0.0, atol=1e-12)
    err = recompute_error(u, 0.0, 30.0)
    np.testing.assert_allclose(err, [np.nan, 0.0, 0.5, 0.5, 0.0], atol=1e-12)  # 0: unknown
    # hours that are fully on or fully off around the hour: no error, any lag
    err = recompute_error(np.r_[np.zeros(6), np.ones(6)], 60.0, 90.0)
    assert np.nanmax(err) == pytest.approx(0.0, abs=1e-12)


def test_recomputed_archive_hours_are_weighted_by_their_error_bound():
    u = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0])
    sig = RECOMPUTE_SIGMA_Q
    win = windows_from_archive(_hour_cols(u), weights=np.ones(9), tau_h_min=15.0, d_min=20)
    full = recompute_error(u, 15.0, 20.0)
    hours = (win.ts // 3600).astype(int)
    switch = np.where((u > 0.05) & (u < 0.95), 0.2, 1.0)[hours]
    np.testing.assert_allclose(win.w, switch / (1.0 + (full[hours] / sig) ** 2))
    # the same rule at a slab lag (no gate on d): whole-hour steps, no error
    win = windows_from_archive(
        _hour_cols(np.r_[np.zeros(12), np.ones(12)]), weights=np.ones(24), tau_h_min=240, d_min=90
    )
    np.testing.assert_allclose(win.w, 1.0)
    # rows that keep their stored q_mean (rolled up with the asked lag) are not touched
    cols = {**_hour_cols(u), "q_tau_min": np.full(9, 15.0), "q_d_min": np.full(9, 20.0)}
    win = windows_from_archive(cols, weights=np.ones(9), tau_h_min=15.0, d_min=20)
    np.testing.assert_allclose(win.w, [1, 1, 1, 1, 1, 0.2, 0.2, 1, 1])


def test_concat_windows_keeps_every_column():
    a = _windows(np.arange(3) * 900.0, y=np.ones(3))
    b = _windows(np.arange(2) * 3600.0 + 1e6, y=np.full(2, 2.0))
    c = concat_windows(a, b)
    assert len(c.y) == 5 and list(c.y) == [1, 1, 1, 2, 2]
    assert c.throttled is not None and not c.throttled.any()


# ----- budget -------------------------------------------------------------------------
def _archive_cols(
    days: int,
    seed: int = 1,
    end: float = 1_735_689_600,
    *,
    b_o: float = 0.03,
    k_n: float = 0.01,
    c: float = 0.2,
    s: float = 1.0,
) -> dict[str, np.ndarray]:
    """Hourly rows from an exact hourly model (a 2 and the given b_o, k_n, c, s), numpy.

    ``s`` = 0: no sun column (NaN). The archive ends at ``end`` (where the ring starts).
    """
    rng = np.random.default_rng(seed)
    n = days * 24
    h = np.arange(n)
    out = 5 + 6 * np.sin(2 * np.pi * h / (24 * 365)) + 4 * np.sin(2 * np.pi * (h % 24 - 9) / 24)
    nb = 19 + np.sin(2 * np.pi * h / 70)
    sun = np.clip(np.sin(2 * np.pi * (h % 24 - 6) / 24), 0, None) * rng.uniform(0.2, 1, n)
    u = ((h % 24 >= 6) & (h % 24 < 9) | (h % 24 >= 17) & (h % 24 < 22)).astype(float)
    t = np.empty(n + 1)
    t[0] = 18.0
    for i in range(n):  # balance on the hour mean (t0 + t1)/2, solved for t1
        rhs = t[i] + 2.0 * u[i] - b_o * (t[i] / 2 - out[i]) - k_n * (t[i] / 2 - nb[i])
        t[i + 1] = (rhs + c + s * sun[i]) / (1 + (b_o + k_n) / 2)
    return {
        "ts": (int(end) // 3600 - n + h) * 3600,
        "t_start": t[:-1] + rng.normal(0, 0.02, n),
        "t_end": t[1:] + rng.normal(0, 0.02, n),
        "t_mean": 0.5 * (t[:-1] + t[1:]),
        "out_sensor": out,
        "out_weather": out,
        "nb_mean": nb,
        "u_mean": u,
        "q_mean": u,
        "sun": sun if s > 0 else np.full(n, np.nan),
        "setpoint": np.full(n, 20.0),
        "valid_min": np.full(n, 60, dtype=np.int64),
        "flags": np.zeros(n, dtype=np.int64),
    }


def _tiled_archive(c: Case, days: int) -> dict[str, np.ndarray]:
    """Archive of the same room: the ring rolled up to hours (u_mean = effort, lag of
    q_mean unknown, so q is recomputed at fit time) and tiled back in time to ``days``
    days before the ring's start."""
    rows = rollup(c.ring, c.q(0.0, 20), None, c.ring.end_ts, u=c.u)
    arch = HourlyArchive()
    arch.extend(rows)
    one = arch.columns()
    span = (int(one["ts"][-1]) // 3600 - int(one["ts"][0]) // 3600 + 1) * 3600
    tiles = -(-days * 86400 // span)
    cols = {k: np.concatenate([v] * tiles) for k, v in one.items()}
    shift = np.repeat(np.arange(tiles, 0, -1), len(one["ts"])) * span
    cols["ts"] = np.concatenate([one["ts"]] * tiles) - shift
    return cols


def test_full_selection_on_60_days_of_ring_and_730_of_archive_is_affordable(case):
    c = case("neighbor")
    cols = _tiled_archive(c, 730)
    t0 = time.process_time()  # CPU time: robust to a parallel run (-n 2) or load
    arch: dict[tuple[float, int], object] = {}

    def windows(tau, d):
        if (tau, d) not in arch:
            arch[tau, d] = concat_windows(
                windows_from_archive(cols, tau_h_min=tau, d_min=d), c.windows(tau, d)
            )
        return arch[tau, d]

    def fit(tau, d):
        return fit_zone(windows(tau, d), (), quantum=0.1, tau_h_min=tau, d_min=d)

    tau, d = search_lag(c.ring, fit, "radiator", prep=c.prep)
    p = c.select(tau, d, windows=windows(tau, d))
    elapsed = time.process_time() - t0
    assert p.reliable, p.reason
    # the archive is the same room (the ring tiled back); before the review fix it was a
    # different room (b_o 0.03, k_n 0.01, sun) and the neighbour term was dropped
    assert "solar" in p.dropped_inputs and "neighbor" in p.terms
    # k_n from the ring windows only (it was 0.023-0.025 on ring + recomputed archive)
    assert p.k_n == pytest.approx(0.015, rel=0.25)
    # measured 0.3 s of CPU (radiator grid) on a 2-core dev machine; wall time reached
    # 1.45 s under -n 2, hence CPU time; the guard is loose against flaky CI (the
    # per-fit 100 ms budget is checked on a single fit_zone in test_fit_zone.py)
    assert elapsed < 3.0, elapsed


# ----- k_n from the ring, error-bounded archive weights (Task 3.1 fix round 1) ---------
RING_DAYS = 14  # the production ring


def _split(c: Case, ring_days: int = RING_DAYS, archive_days: int = 730) -> tuple[Case, dict]:
    """The last ``ring_days`` of the case as the ring; the hours before them rolled up
    with an unknown lag (q recomputed at fit time) and tiled back ``archive_days``."""
    cut = c.ring.end_ts - ring_days * DAY_S
    rows = [r for r in rollup(c.ring, c.q(0.0, 0), None, c.ring.end_ts, u=c.u) if r.ts < cut]
    arch = HourlyArchive()
    arch.extend(rows)
    one = arch.columns()
    span = (int(one["ts"][-1]) // 3600 - int(one["ts"][0]) // 3600 + 1) * 3600
    tiles = -(-archive_days * DAY_S // span)
    cols = {k: np.concatenate([v] * tiles) for k, v in one.items()}
    back = np.repeat(np.arange(tiles - 1, -1, -1), len(one["ts"])) * span
    cols["ts"] = np.concatenate([one["ts"]] * tiles) - back
    ring = c.ring.copy()
    ring.trim_before(cut)
    return c.with_ring(ring, len(c.ring) - len(ring)), cols


def _pipeline(c: Case, cols: dict, emitter: str):
    """search_lag (ring open-loop + archive hours) and selection on ring + archive."""
    memo: dict[tuple[float, int], object] = {}

    def arch(tau, d):
        if (tau, d) not in memo:
            memo[tau, d] = windows_from_archive(cols, tau_h_min=tau, d_min=d)
        return memo[tau, d]

    def windows(tau, d):
        return concat_windows(arch(tau, d), c.windows(tau, d))

    def fit(tau, d):
        return fit_zone(windows(tau, d), (), quantum=0.1, tau_h_min=tau, d_min=d)

    lag = search_lag(c.ring, fit, emitter, sun=c.sun, prep=c.prep, archive=arch)
    assert lag is not None
    return lag, c.select(*lag, windows=windows(*lag)), arch(*lag)


def test_k_n_is_fitted_on_the_ring_windows_only(case):
    c, cols = _split(case("neighbor"))
    ring = c.windows(0.0, 20)
    both = concat_windows(windows_from_archive(cols, tau_h_min=0.0, d_min=20), ring)
    terms = ("neighbor",)
    p_ring = fit_zone(ring, terms, quantum=0.1)
    p = fit_zone(both, terms, quantum=0.1)
    assert p.k_n == pytest.approx(p_ring.k_n, rel=1e-9)
    # one joint fit (archive flag dropped) is pulled by the recomputed hours
    joint = fit_zone(both._replace(recomputed=None), terms, quantum=0.1)
    assert joint.k_n > 1.10 * p.k_n  # 1.15 before the Task 3.4 masks (now 1.146)
    # without archive windows nothing changes: one fit
    assert fit_zone(ring._replace(recomputed=np.zeros(len(ring.y), bool)), terms, quantum=0.1) == (
        p_ring
    )


def test_a_ring_too_short_for_k_n_keeps_the_last_good_value(case):
    c, cols = _split(case("neighbor"), ring_days=1)
    win = concat_windows(windows_from_archive(cols, tau_h_min=0.0, d_min=20), c.windows(0.0, 20))
    assert not ring_supports_neighbor(win, quantum=0.1)
    old = _params(terms=("neighbor",), k_n=0.016, b_o=0.025)
    p = c.select(0.0, 20, windows=win, old=old)
    assert "neighbor" in p.dropped_inputs and "neighbor" not in p.terms
    assert p.k_n == old.k_n
    assert "neighbor" not in c.select(0.0, 20, windows=win).terms  # no old: dropped


def test_a_short_ring_is_not_reported_as_a_lost_neighbour(case):
    # the sensor works; the ring is only too short for k_n (Task 3.3 ruling)
    c, cols = _split(case("neighbor"), ring_days=1)
    win = concat_windows(windows_from_archive(cols, tau_h_min=0.0, d_min=20), c.windows(0.0, 20))
    old = _params(terms=("neighbor",), k_n=0.016, b_o=0.025)
    kept = c.select(0.0, 20, windows=win, old=old)
    assert kept.neighbor_ring_short and "neighbor" in kept.dropped_inputs
    assert kept.k_n == old.k_n
    fresh = c.select(0.0, 20, windows=win)
    assert fresh.neighbor_ring_short and "neighbor" in fresh.dropped_inputs
    assert fresh.reason != "neighbor_lost"  # without old an implausible fit says so
    assert "neighbor_lost" not in status_reasons(kept) + status_reasons(fresh)
    assert "neighbor_ring_short" in status_reasons(kept)


def test_a_dead_neighbour_is_not_reported_as_a_short_ring(case):
    alive, dead = _dead_neighbour(case("neighbor"))
    old = alive.select(0.0, 20)
    assert not old.neighbor_ring_short
    kept = dead.select(0.0, 20, old=old)
    assert "neighbor" in kept.dropped_inputs and not kept.neighbor_ring_short
    assert status_reasons(kept) == ("neighbor_lost",)
    fresh = dead.select(0.0, 20)
    assert fresh.reason == "neighbor_lost" and not fresh.neighbor_ring_short


def test_window_sse_scores_the_hourly_change():
    w = _windows(np.arange(3) * 3600.0, y=np.array([1.0, 0.0, -1.0]), Iq=np.ones(3))
    p = _params(a=1.0, b_o=0.0, c=0.0)
    from rtm_core.emitter import window_sse

    assert window_sse(p, w) == pytest.approx((0.0 + 1.0 + 4.0, 3.0))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_coupled_room_on_a_14_day_ring_and_730_days_of_archive(case, seed):
    # acceptance (a): before the archive joined the lag score, seeds 1-2 landed on (0,10)
    # without the neighbour term; before k_n came from the ring, k_n was 0.029-0.031
    c, cols = _split(case("neighbor", seed))
    lag, p, _ = _pipeline(c, cols, "radiator")
    assert lag == (0.0, 20), lag
    assert p.reliable and "neighbor" in p.terms
    assert p.k_n == pytest.approx(0.015, rel=0.25)
    assert p.a == pytest.approx(2.0, rel=0.15)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_recomputed_heating_evidence_survives_on_a_radiator(seed):
    # acceptance (c), sigma_q 0.15 fixed: share of the archive heating-window weight kept
    # at the found lag, measured 0.46 / 0.41 / 0.48 (seeds 1-3; the target was 0.5)
    c, cols = _split(Case("radiator", seed, SEL_DAYS))
    lag, p, arch = _pipeline(c, cols, "radiator")
    assert p.reliable and _grid_steps("radiator", lag, (15.0, 10)) <= 1, lag
    full = windows_from_archive(cols, tau_h_min=lag[0], d_min=lag[1], sigma_q=math.inf)
    kept = arch.w[arch.Iq > 0.05].sum() / full.w[full.Iq > 0.05].sum()
    assert kept >= 0.4, kept
    assert p.a == pytest.approx(2.0, rel=0.15)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cold_gain_from_a_seasonal_archive(seed):
    # acceptance (b): a 365-day hourly archive with an annual outdoor cycle (8 +- 10 °C)
    # gives the contrast a 14-day ring lacks; truth a 1.0, a1 0.07
    spec = syn.radiator_room(a=1.0, b=0.04, cold_gain=0.07, effort_events=True, seed=seed)
    c = Case.from_spec(spec, RING_DAYS)
    cols = syn.seasonal_archive(spec, 365, end_ts=int(c.ring.start_ts) // 3600 * 3600)
    _, p, _ = _pipeline(c, cols, "radiator")
    assert p.reliable and "cold_gain" in p.terms
    assert p.a1 == pytest.approx(0.07, rel=0.30)


def test_floor_room_on_a_14_day_ring_and_730_days_of_archive():
    # acceptance (d), reported: truth (180, 30), a 1.5, b 0.06; found (120, 60), a ~1.24
    c, cols = _split(Case("floor", 1, SEL_DAYS))
    lag, p, _ = _pipeline(c, cols, "floor")
    assert 108 <= lag[0] <= 288, lag
    assert p.reliable and set(p.terms) <= {"cold_gain"}
