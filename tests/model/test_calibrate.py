"""Episode log and calibrated pre-heat quantiles (spec §3.6, plan Task 3.2)."""

from __future__ import annotations

import pytest

from rtm_core import synthetic as syn
from rtm_core.calibrate import MAX_MULT, MIN_MULT, Calibration
from rtm_core.episodes import MAX_EPISODES, Episode, EpisodeLog
from rtm_core.ring import ts_of
from rtm_core.simulate import Inputs, time_to_target
from rtm_core.types import ZoneParams

DAY = 86400
NOW = 1_800_000_000


def _ep(ts, ratio=1.0, predicted=60.0, legacy=False, **kw) -> Episode:
    base = {
        "ts": ts,
        "actual_min": predicted * ratio,
        "predicted_min": predicted,
        "t0_c": 17.0,
        "target_c": 20.7,
        "out_c": 5.0,
        "scenario": "frozen",
        "duty": 0.9,
        "legacy": legacy,
    }
    base.update(kw)
    return Episode(**base)


def _log(eps) -> EpisodeLog:
    log = EpisodeLog()
    log.merge(eps)
    return log


# ----- brief Step 1 -------------------------------------------------------------------
def test_empty_log_gives_the_prior():
    cal = Calibration.from_log(EpisodeLog(), NOW)
    assert cal.quantile(0.5) == 1.0
    assert cal.quantile(0.8) == pytest.approx(1.25, abs=0.06)


def test_thirty_slow_heat_ups_move_the_median():
    log = _log(_ep(NOW - (30 - i) * DAY / 2, ratio=1.3) for i in range(30))
    cal = Calibration.from_log(log, NOW)
    assert 1.22 <= cal.quantile(0.5) <= 1.32
    assert cal.quantile(0.8) >= cal.quantile(0.5)


def _trv_episodes(days: float = 42.0) -> list[Episode]:
    """Real heat-ups of a synthetic TRV room, predicted with its true full-power params.

    A heat-up = a step up of the setpoint (eco → comfort) that needs a rise ≥ 0.8 K to
    the target ``comfort − 0.3 K``; actual = minutes until the true temperature reaches
    it. The valve throttles over its 0.8 K band and the burner fires 90 % of the time, so
    the full-power simulation is too early by a varying amount.
    """
    spec = syn.trv_cycling_room()
    run = syn.generate(spec, days, windows=False)
    p = ZoneParams(
        a=spec.a,
        b_o=spec.b,
        k_n=0.0,
        c=spec.c,
        s=0.0,
        a1=0.0,
        tau_h_min=0.0,
        d_min=int(spec.dead_time_minutes),
        terms=(),
        reliable=True,
        reason=None,
    )
    sp, temp, out = run.setpoint, run.true_temp, run.outdoor
    t0_ts = ts_of(run.start)
    eps: list[Episode] = []
    for m in range(1, len(sp) - 720):
        if sp[m] <= sp[m - 1] + 0.5:
            continue
        target = sp[m] - 0.3
        if target - temp[m] < 0.8:
            continue
        hit = next((j for j in range(m, m + 720) if temp[j] >= target), None)
        if hit is None or any(sp[j] < sp[m] for j in range(m, hit)):
            continue
        inp = Inputs(out=lambda mm, m=m: out[m + int(mm)], nb0=None, sun=None, q0=0.0, floor_c=None)
        pred = time_to_target(p, None, temp[m], inp, None, "frozen", target, 720.0)
        if pred is None or pred <= 0:
            continue
        eps.append(
            Episode(
                ts=int(t0_ts) + 60 * m,
                actual_min=float(hit - m),
                predicted_min=pred,
                t0_c=temp[m],
                target_c=target,
                out_c=out[m],
                scenario="frozen",
                duty=0.9,
                legacy=False,
            )
        )
    return eps


def test_leave_one_out_p80_coverage_on_a_trv_room():
    eps = _trv_episodes()
    assert len(eps) >= 40
    ratios = sorted(e.actual_min / e.predicted_min for e in eps)
    assert ratios[0] > 1.0  # the throttling valve is slower than full power
    covered = 0
    for i, e in enumerate(eps):
        cal = Calibration.from_log(_log(eps[:i] + eps[i + 1 :]), e.ts)
        covered += e.actual_min <= e.predicted_min * cal.quantile(0.8)
    coverage = covered / len(eps)
    assert 0.7 <= coverage <= 0.9, coverage


# ----- calibration --------------------------------------------------------------------
def test_quantiles_are_monotone_and_clamped():
    slow = Calibration.from_log(_log(_ep(NOW - i * 3600, ratio=3.0) for i in range(40)), NOW)
    fast = Calibration.from_log(_log(_ep(NOW - i * 3600, ratio=0.4) for i in range(40)), NOW)
    assert slow.quantile(0.5) == MAX_MULT == 2.0
    assert fast.quantile(0.5) == MIN_MULT == 0.7
    mixed = _log(_ep(NOW - i * 3600, ratio=0.8 + 0.02 * i) for i in range(40))
    cal = Calibration.from_log(mixed, NOW)
    qs = [cal.quantile(q / 20) for q in range(1, 20)]
    assert qs == sorted(qs)
    assert cal.quantile(0.8) >= cal.quantile(0.5)


def test_quantile_rejects_levels_outside_zero_one():
    cal = Calibration.from_log(EpisodeLog(), NOW)
    for q in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            cal.quantile(q)


def test_only_the_last_sixty_entries_count_non_legacy_first():
    # 60 live heat-ups at ratio 1.0, then 100 newer legacy ones at 1.6: legacy only fills
    # up to 60, so none of them counts
    live = [_ep(NOW - 400 * DAY + i * DAY, ratio=1.0) for i in range(60)]
    legacy = [_ep(NOW - 100 * DAY + i * DAY // 2, ratio=1.6, legacy=True) for i in range(100)]
    cal = Calibration.from_log(_log(live + legacy), NOW)
    assert cal.episodes == 60
    assert cal.quantile(0.5) == pytest.approx(1.0)
    # with 10 live heat-ups the 50 most recent legacy ones fill up the 60
    cal = Calibration.from_log(_log(live[-10:] + legacy), NOW)
    assert cal.episodes == 60
    assert cal.quantile(0.5) == pytest.approx(1.6)
    # and older live heat-ups beyond the 60 most recent ones are dropped
    old = [_ep(NOW - 900 * DAY + i * DAY, ratio=1.9) for i in range(20)]
    cal = Calibration.from_log(_log(old + live), NOW)
    assert cal.episodes == 60
    assert cal.quantile(0.9) < 1.25 + 1e-9


def test_recent_heat_ups_weigh_more():
    old = [_ep(NOW - 300 * DAY - i * DAY, ratio=1.5) for i in range(16)]
    new = [_ep(NOW - i * DAY, ratio=1.1) for i in range(10)]
    cal = Calibration.from_log(_log(old + new), NOW)
    # unweighted the 16 old ones (plus the prior) would hold the median at 1.5
    assert cal.quantile(0.5) == pytest.approx(1.1)


def test_prior_shrinks_a_few_episodes():
    cal = Calibration.from_log(
        _log([_ep(NOW - DAY, ratio=1.6), _ep(NOW - 2 * DAY, ratio=1.6)]), NOW
    )
    assert 1.0 <= cal.quantile(0.5) <= 1.1  # 2 episodes vs a prior worth 5
    assert cal.episodes == 2


def test_unusable_ratios_are_ignored():
    log = _log(
        [
            _ep(NOW - DAY, predicted=0.0, actual_min=30.0),
            _ep(NOW - 2 * DAY, predicted=60.0, actual_min=float("nan")),
            _ep(NOW - 3 * DAY, predicted=float("inf"), actual_min=30.0),
            _ep(NOW - 4 * DAY, predicted=60.0, actual_min=-5.0),
        ]
    )
    cal = Calibration.from_log(log, NOW)
    assert cal.episodes == 0
    assert cal.quantile(0.5) == 1.0


# ----- episode log --------------------------------------------------------------------
def test_log_is_unique_by_ts_sorted_and_capped():
    log = EpisodeLog()
    for i in range(MAX_EPISODES + 40):
        log.add(_ep(NOW - i * 3600, ratio=1.0))
    log.add(_ep(NOW, ratio=1.4))  # same ts: replaces
    entries = log.to_list()
    assert len(log) == MAX_EPISODES == 500
    restored = EpisodeLog.from_list(entries)
    ts = [e.ts for e in restored]
    assert ts == sorted(ts) and len(set(ts)) == len(ts)
    assert ts[-1] == NOW and ts[0] == NOW - (MAX_EPISODES - 1) * 3600  # oldest dropped
    assert restored.entries[-1].actual_min == pytest.approx(84.0)


def test_live_episode_beats_a_legacy_one_with_the_same_ts():
    log = EpisodeLog()
    log.add(_ep(NOW, ratio=1.2))
    log.add(_ep(NOW, ratio=1.7, legacy=True))
    assert not log.entries[0].legacy and log.entries[0].actual_min == pytest.approx(72.0)
    log = EpisodeLog()
    log.add(_ep(NOW, ratio=1.7, legacy=True))
    log.merge([_ep(NOW, ratio=1.2)])
    assert not log.entries[0].legacy


def test_round_trip_keeps_every_field_and_skips_broken_rows():
    eps = [
        _ep(NOW - DAY, ratio=1.13, scenario="together", duty=0.75),
        _ep(NOW, legacy=True, t0_c=None, target_c=None, out_c=None, scenario=None, duty=None),
    ]
    data = _log(eps).to_list()
    good = EpisodeLog.from_list([*data, ["x"], None, [1, 2], [NOW + 5, "a", 3, 4, 5, 6, 7, 8, 0]])
    assert len(good) == 2
    a, b = good.entries
    assert a.scenario == "together" and a.duty == pytest.approx(0.75) and not a.legacy
    assert a.actual_min == pytest.approx(60 * 1.13, abs=0.05)
    assert b.legacy and b.t0_c is None and b.scenario is None and b.duty is None
    assert EpisodeLog.from_list(None).to_list() == []
    assert EpisodeLog.from_list("garbage").to_list() == []
