"""Shared plain data types of the core (no Home Assistant, no I/O)."""

from __future__ import annotations

from typing import NamedTuple

# HourRow.flags bits
F_THROTTLE = 1  # valve/burner throttling suspected during the hour
F_WINDOW = 2  # window-open episode inside the hour
F_EXCLUDED = 4  # user-excluded period inside the hour
F_GLITCH = 8  # suspected sensor glitch inside the hour (rows kept in the means)
F_BACKFILL = 16  # row rebuilt from recorder history, not observed live
F_LEGACY = 32  # row migrated from a pre-v1 store


class HourRow(NamedTuple):
    """One hour of the permanent archive. Temperatures in °C; ``ts`` = UTC epoch seconds
    at the start of the hour. ``None`` marks a missing value."""

    ts: int
    t_start: float
    t_end: float
    t_mean: float
    out_sensor: float | None
    out_weather: float | None
    nb_mean: float | None
    u_mean: float | None  # mean heating effort 0..1
    q_mean: float | None  # mean emitter state (low-passed effort, 0..1): Iq of the hour
    sun: float | None  # mean solar gain index
    setpoint: float | None
    valid_min: int  # minutes of valid data inside the hour (0..60)
    flags: int
    # emitter lag (minutes) ``q_mean`` was computed with; None = unknown (older rows):
    # archive windows recompute q from ``u_mean`` when the searched lag differs
    q_tau_min: float | None = None
    q_d_min: float | None = None
    # mean cloud coverage of the hour in % (the weather entity's ``cloud_coverage``);
    # None = not reported (rows written before the column existed read as None)
    cloud: float | None = None


class ZoneParams(NamedTuple):
    """Fitted room parameters of the integral heat balance (spec §3.1), per hour.

    ``a`` K/h at full settled output, ``b_o`` / ``k_n`` 1/h losses to outdoors / to the
    neighbours, ``c`` K/h constant gains (clipped to ±0.5), ``s`` solar gain per unit of
    the solar index, ``a1`` cold-gain coefficient (1/h per unit of ``q·(T_ref − T_out)``),
    ``tau_h_min`` / ``d_min`` the emitter lag the windows were built with. ``terms`` are
    the optional terms that were fitted.

    Invariant: a coefficient drives the dynamics only when its term is in ``terms``
    (``k_n`` ↔ ``"neighbor"``, ``s`` ↔ ``"solar"``, ``a1`` ↔ ``"cold_gain"``). The one
    exception is ``k_n`` with ``"neighbor"`` in ``dropped_inputs`` (sensor lost): it is
    the retained conductance of the last good set, used for the plausibility check
    (``b_o + k_n``) and carried to the next refit, never in a prediction (its mean effect
    ``k_n·⟨T − T_nb⟩`` is in ``c``). ``reliable`` gates publication; ``reason`` says why
    not (``"too_few_windows"``, ``"no_heating_contrast"``, ``"implausible"``). The values
    are returned anyway for diagnostics. ``n_windows`` = windows used by the fit.

    Model selection (:func:`rtm_core.estimate.select_terms`) fills two diagnostics:
    ``dropped_inputs`` = optional inputs that were not offered as candidate terms because
    their data is missing (e.g. ``"neighbor"`` after the neighbour sensor died), and
    ``selection`` = ``(term, gain)`` per candidate term, the relative blocked-CV error
    improvement it brought the last time it was tried (kept when ≥ 3 %).
    ``neighbor_ring_short`` tells why ``"neighbor"`` is in ``dropped_inputs`` when the
    sensor works: the fine ring is too short to fit ``k_n`` (not a lost sensor).
    """

    a: float
    b_o: float
    k_n: float
    c: float
    s: float
    a1: float
    tau_h_min: float
    d_min: int
    terms: tuple[str, ...]
    reliable: bool
    reason: str | None
    n_windows: int = 0
    dropped_inputs: tuple[str, ...] = ()
    selection: tuple[tuple[str, float], ...] = ()
    neighbor_ring_short: bool = False


class HouseParams(NamedTuple):
    """Companion node of the rest of the house (spec §3.1), per hour::

        dT_nb/dt = a_h·q_h − b_h·(T_nb − T_out) − k_z·(T_nb − T) + c_h

    ``T_nb`` = the zone's neighbour mean, ``q_h`` = the lagged mean heat signal of the
    heated sibling zones (fitted with the recorded one,
    :meth:`rtm_core.model.ZoneModel.set_house_signal`; simulated as this zone's ``q``
    under the ``together`` scenario, 0 under ``alone``). Fitted on 6-hour windows by
    :func:`rtm_core.estimate.fit_house`; ``enabled`` / ``horizons_ok`` (h) set by
    :func:`rtm_core.estimate.validate_house`: the horizons where its held-out error is
    not above frozen neighbours, enabled when one of them is ≥ 3 % better.
    ``alone_rate``: ``(horizon h, factor ≥ 1)`` pairs, the held-out ratio of simulated
    to true temperature rise on `alone`-like runs (the zone heats, the siblings do not);
    the published `alone` minutes are the simulated ones times this factor, so a node
    that heats too fast there does not publish short heat-ups (Task 6.2 review I1).
    ``duty``: the siblings' duty while heating at the fit
    (:meth:`rtm_core.model.ZoneModel.sibling_duty`), used under ``together`` when no
    house signal is set (after a restart); ``None``: not known (an older state).
    ``fit_ts``: end of the data the node was fitted on with a house signal (a node kept
    by fits without one expires ``HOUSE_KEEP_MAX_S`` after it); ``None``: not known.
    """

    a_h: float
    b_h: float
    k_z: float
    c_h: float
    enabled: bool
    horizons_ok: tuple[int, ...] = ()
    alone_rate: tuple[tuple[int, float], ...] = ()
    duty: float | None = None
    fit_ts: float | None = None


class Plan(NamedTuple):
    """Heating plan of a forward simulation: ``u`` (0..1) from ``start_min`` minutes from
    now on, 0 before. A start inside a 5-minute step heats that step in part."""

    start_min: float
    u: float = 1.0
