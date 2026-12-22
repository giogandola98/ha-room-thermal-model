"""Heat-up detector of the episode log (spec §3.6) and lossless episode rows."""

from __future__ import annotations

import pytest
from ring_helpers import ring_from

from rtm_core import calibrate, features
from rtm_core import synthetic as syn
from rtm_core.episodes import Episode, EpisodeLog, detect_heatups, heatup_episodes
from rtm_core.evaluate import heatup_targets
from rtm_core.ring import FineRing


def _ring(indoor, effort, setpoint=None) -> FineRing:
    n = len(indoor)
    return FineRing(
        5.0,
        0.0,
        list(indoor),
        [5.0] * n,
        list(effort),
        [False] * n,
        list(setpoint) if setpoint is not None else [None] * n,
    )


def test_the_detector_is_the_evaluation_rule():
    # spec §3.6: off >= 1 h, rise >= 0.8 K, pauses <= 15 min merged; one rule for the
    # log and for the metrics (rtm_core.evaluate.heatup_targets)
    ring = ring_from(syn.generate(syn.radiator_room(seed=2), 10))
    ups = detect_heatups(ring)
    assert ups and ups == heatup_targets(ring)


def test_a_heat_up_needs_an_hour_off_and_merges_short_pauses():
    idle = [18.0] * 12
    climb = [18.0 + 0.2 * i for i in range(1, 9)]  # 0.2 K per row
    eff = [0.0] * 12 + [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0] + [0.0] * 6
    ring = _ring(idle + climb + [19.6] * 6, eff)
    ups = detect_heatups(ring)
    assert len(ups) == 1 and ups[0].k0 == 12  # 3-row pause merged
    assert ups[0].target_c == pytest.approx(19.6 - 0.3)
    short = _ring([18.0] * 11 + climb + [19.6] * 6, [0.0] * 11 + eff[12:])
    assert detect_heatups(short) == []  # 55 min off only


def test_heatup_episodes_use_the_prediction_made_before_and_the_duty():
    idle = [18.0] * 12
    climb = [18.0 + 0.2 * i for i in range(1, 9)]
    eff = [0.0] * 12 + [1.0, 0.5] * 4 + [0.0] * 6
    ring = _ring(idle + climb + [19.6] * 6, eff, setpoint=[21.0] * 26)
    seen = []

    def predict(up):
        seen.append(up.k0)
        return 30.0, "frozen"

    eps = heatup_episodes(ring, predict)
    assert seen == [12] and len(eps) == 1
    ep = eps[0]
    assert ep.ts == 12 * 300 and ep.predicted_min == 30.0 and ep.scenario == "frozen"
    assert ep.actual_min == pytest.approx(heatup_targets(ring)[0].actual_min)
    assert ep.t0_c == 18.2 and ep.out_c == 5.0 and not ep.legacy  # indoor at row k0
    assert ep.duty == pytest.approx(0.75)  # mean effort over the climb
    # heat-ups that started before ``since_ts`` and unpredicted ones are skipped
    assert heatup_episodes(ring, predict, since_ts=12 * 300 + 1) == []
    assert heatup_episodes(ring, lambda up: None) == []


def test_episode_rows_keep_minutes_to_a_hundredth():
    ep = Episode(3600, 12.345, 9.876, 18.123, 21.0, 4.567, "alone", 0.8765)
    back = Episode.from_list(ep.to_list())
    assert abs(back.actual_min - 12.345) <= 0.005
    assert abs(back.predicted_min - 9.876) <= 0.005
    assert back.ratio == pytest.approx(12.345 / 9.876, rel=1e-3)


@pytest.mark.parametrize("flag", ["0", "1", 2, 0.5, None])
def test_a_legacy_flag_that_is_not_a_bool_is_a_broken_row(flag):
    row = [3600, 10.0, 9.0, None, None, None, None, 0.7, flag]
    with pytest.raises(ValueError):
        Episode.from_list(row)
    assert len(EpisodeLog.from_list([row])) == 0


@pytest.mark.parametrize(("flag", "legacy"), [(0, False), (1, True), (True, True), (False, False)])
def test_legacy_flags_parse(flag, legacy):
    row = [3600, 10.0, 9.0, None, None, None, None, 0.7, flag]
    assert Episode.from_list(row).legacy is legacy


def test_calibration_recency_constants_are_the_archive_ones():
    assert calibrate.HALF_LIFE_DAYS is features.ARCHIVE_HALF_LIFE_D
    assert calibrate.MIN_RECENCY_WEIGHT is features.ARCHIVE_WEIGHT_FLOOR
