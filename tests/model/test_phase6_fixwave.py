"""Phase 6 whole-branch review fixes in the core (Task 6.3 fix wave): a sibling that does
not heat, `alone` and the duty floor in `latest_start`, guards and expiry of a node kept
without a signal."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from test_house import TARGET_C, TRAIN_DAYS, _house, _minute_ts, _trained

from rtm_core import ModelConfig, ZoneModel
from rtm_core import model as model_mod
from rtm_core.model import HOUSE_HORIZONS_H, HOUSE_KEEP_MAX_S


def _now():
    h = _house(1)
    return h, _minute_ts(h, TRAIN_DAYS * 1440 + 180)


def _on(m: ZoneModel, rate: float = 1.0) -> None:
    assert m.house is not None
    m.house = m.house._replace(
        enabled=True,
        horizons_ok=HOUSE_HORIZONS_H,
        alone_rate=tuple((hz, rate) for hz in HOUSE_HORIZONS_H) if rate != 1.0 else (),
    )


def _signal(h, now, value: float | None) -> np.ndarray:
    """The sibling's real signal, with its last 14 days replaced by ``value`` (None:
    unchanged)."""
    sig = h.heat_signal([1]).copy()
    sig = sig[sig[:, 0] < now.timestamp()]
    if value is not None:
        sig[sig[:, 0] >= now.timestamp() - 14 * 86400, 1] = value
    return sig


# ----- I1: a sibling that does not heat ------------------------------------------------
def test_a_sibling_off_for_14_days_has_no_duty_and_together_is_floored_at_frozen():
    h, now = _now()
    m = _trained(1)
    _on(m)
    m.set_house_signal(_signal(h, now, 0.0))
    assert m.sibling_duty(now.timestamp()) is None  # not 1.0: nobody heated
    args = (16.0, TARGET_C, float(h.outdoor[TRAIN_DAYS * 1440 + 180]))
    tog = m.preheat(now, *args, quantile=0.8, scenario="together")
    frz = m.preheat(now, *args, quantile=0.8, scenario="frozen")
    assert tog.minutes is not None and frz.minutes is not None
    assert tog.minutes_full_power >= frz.minutes_full_power - 1e-9
    assert tog.minutes >= frz.minutes - 1e-9
    assert tog.minutes_together >= frz.minutes_full_power - 1e-9


def test_an_empty_signal_has_no_duty():
    m = _trained(1)
    m.set_house_signal(np.empty((0, 2)))
    assert m.sibling_duty(_now()[1].timestamp()) is None


def test_a_low_duty_sibling_keeps_its_duty_and_heats_less():
    h, now = _now()
    m = _trained(1)
    _on(m)
    args = (16.0, TARGET_C, float(h.outdoor[TRAIN_DAYS * 1440 + 180]))
    m.set_house_signal(_signal(h, now, 1.0))
    full = m.preheat(now, *args, scenario="together").minutes_full_power
    m.set_house_signal(_signal(h, now, 0.2))
    assert m.sibling_duty(now.timestamp()) == pytest.approx(0.2)
    low = m.preheat(now, *args, scenario="together").minutes_full_power
    assert full is not None and low is not None and low > full


# ----- I2: latest_start ----------------------------------------------------------------
def test_the_latest_start_lead_applies_the_alone_rate():
    """The lead of `latest_start` is the pre-heat minutes at the same quantile under
    `alone` with alone_rate 1.2 (it ignored the rate)."""
    h, now = _now()
    m = _trained(1)
    _on(m, rate=1.2)
    m.set_house_signal(_signal(h, now, None))
    out = float(h.outdoor[TRAIN_DAYS * 1440 + 180])
    est = m.preheat(now, 18.0, TARGET_C, out, quantile=0.8, scenario="alone")
    assert est.minutes is not None and est.minutes < m.config.preheat_cap_minutes
    assert est.minutes > est.minutes_together  # alone, not the cautious floor
    sim = est.minutes_full_power / 1.2
    arrival = now + timedelta(minutes=sim + 1.0)  # the heat-up starts (almost) now
    start = m.latest_start(now, 18.0, TARGET_C, arrival, out, quantile=0.8, scenario="alone")
    assert start is not None
    lead = (arrival - now).total_seconds() / 60.0 - start
    assert lead == pytest.approx(est.minutes, rel=0.02)


def test_the_latest_start_lead_is_floored_at_frozen_without_a_duty():
    h, now = _now()
    m = _trained(1)
    _on(m)
    m.set_house_signal(_signal(h, now, 0.0))  # nobody heated: duty unknown
    out = float(h.outdoor[TRAIN_DAYS * 1440 + 180])
    arrival = now + timedelta(hours=10)
    tog = m.latest_start(now, 16.0, TARGET_C, arrival, out, quantile=0.8, scenario="together")
    frz = m.latest_start(now, 16.0, TARGET_C, arrival, out, quantile=0.8, scenario="frozen")
    assert tog is not None and frz is not None
    assert tog <= frz + 1e-9  # the lead is at least the frozen one


# ----- M4 + N1: a node kept without a signal -----------------------------------------
def _later(days: float = 0.1):
    return _now()[1] + timedelta(days=days)


def test_a_kept_node_is_dropped_when_the_neighbour_term_is_lost(monkeypatch):
    m = _trained(1)
    assert m.house is not None and m._house_signal is None
    real = model_mod.select_model

    def no_neighbour(*args, **kwargs):
        p = real(*args, **kwargs)
        return p._replace(terms=tuple(t for t in p.terms if t != "neighbor"))

    monkeypatch.setattr(model_mod, "select_model", no_neighbour)
    m.fit(_later())
    assert m.zone_params() is not None and "neighbor" not in m.zone_params().terms
    assert m.house is None


def test_a_kept_node_expires_after_seven_days_without_a_signal():
    m = _trained(1)
    node = m.house
    assert node is not None and node.fit_ts is not None
    m.fit(_later(1.0))
    assert m.house == node  # kept: one day without a signal
    end = node.fit_ts + HOUSE_KEEP_MAX_S + 3600.0
    m.fit(_now()[1] + timedelta(seconds=end - _now()[1].timestamp()))
    assert m.house is None  # expired: back to frozen
    est = m.preheat(_later(8.0), 16.0, TARGET_C, 4.0, scenario="together")
    assert est.scenario == "frozen"


def test_the_node_fit_time_is_persisted():
    m = _trained(1)
    assert m.house is not None and m.house.fit_ts is not None
    again = ZoneModel.from_dict(m.to_dict(), ModelConfig())
    assert again.house == m.house
    old = m.to_dict()
    del old["house"]["fit_ts"]
    legacy = ZoneModel.from_dict(old, ModelConfig())
    assert legacy.house is not None and legacy.house.fit_ts is None
    legacy.fit(_later())  # an older node starts its clock at the first kept fit
    assert legacy.house is not None and legacy.house.fit_ts is not None
